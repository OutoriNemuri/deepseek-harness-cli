"""Live speech for the REPL: 边生成边朗读 + 「读出上轮 / 正在输出的内容」.

Why a queue and a worker thread: the model's answer arrives far faster than it
can be spoken, and synthesis itself takes ~0.6 s per sentence. Handing text to a
worker means playback stays smooth while the main thread keeps printing.

Why sentence-level: TTS wants whole sentences (natural prosody) and each request
is billed by characters, so batching by punctuation keeps request count low.

Why the incremental synthesis state machine: `wss:///v1/tools/tts` waits ~1 s of
audio before the first byte; waiting for sentence 1 to finish before sending
sentence 2 doubles latency. So one stream stays open across sentences and the
next one connects while the current one is still flushing.
"""
from __future__ import annotations

import collections
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time

from . import speech as S

BOUNDARY = re.compile(r"[。！？!?；;\n]|\.(?=\s|$)")
_PLAYERS = ("afplay", "ffplay", "mpv", "play", "mpg123", "aplay")


def strip_for_speech(text):
    """把 Markdown / 代码块 / 链接转成适合朗读的纯文本。"""
    if not text:
        return ""
    t = text
    t = re.sub(r"```.*?```", "（代码块）", t, flags=re.S)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"https?://\S+", "（链接）", t)
    t = re.sub(r"^\s{0,3}#{1,6}\s*", "", t, flags=re.M)
    t = re.sub(r"^\s*[-*+]\s+", "", t, flags=re.M)
    t = re.sub(r"^\s*>\s?", "", t, flags=re.M)
    t = re.sub(r"[*_~]{1,3}", "", t)
    t = re.sub(r"\|", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()


def split_sentences(text, min_len=8, max_len=300, keep_tail=False):
    """按完整句子切分（保留标点作为停顿）。

    默认只返回"已经成句"的部分，末尾残句留给调用方——流式生成时这是关键，
    否则每来几个字就会被切一段，既打断韵律又增加计费轮次。
    keep_tail=True 时把残句也带上（回合结束时用）。
    """
    out, start = [], 0
    for m in BOUNDARY.finditer(text):
        piece = text[start:m.end()]
        start = m.end()
        piece = piece.strip()
        if not piece:
            continue
        if out and len(piece) < min_len:
            if BOUNDARY.search(out[-1][-1:]):
                out.append(piece)       # 上一句已带句末标点：独立成句
            else:
                out[-1] += piece        # 太短，并到上一句
            continue
        while len(piece) > max_len:
            out.append(piece[:max_len])
            piece = piece[max_len:]
        if piece:
            out.append(piece)
    tail = text[start:].strip()
    if tail and (keep_tail or len(tail) >= min_len):
        out.append(tail)
    return out


_PCM_ARGS = {
    "ffplay": ["-f", "s16le", "-ar", "24000", "-ch_layout", "mono"],
    "mpv": ["--audio-format=s16le", "--audio-samplerate=24000", "--audio-channels=mono"],
    "play": ["-t", "raw", "-e", "signed", "-b", "16", "-c", "1", "-r", "24000"],
    "aplay": ["-f", "S16_LE", "-r", "24000", "-c", "1"],
}


def make_player():
    """返回能喂裸 PCM 的播放器；一个都没有时返回 None（只打印文本）。"""
    import shutil
    for name in _PLAYERS:
        if not shutil.which(name):
            continue
        if name == "afplay":
            return _FilePlayer(name)          # afplay 不吃 stdin
        if name == "mpg123":
            continue
        base = [name] + _PCM_ARGS.get(name, [])
        if name == "ffplay":
            base = ["ffplay", "-hide_banner", "-loglevel", "quiet", "-nodisp",
                    "-autoexit"] + _PCM_ARGS["ffplay"]
        elif name == "mpv":
            base = ["mpv", "--no-video", "--really-quiet"] + _PCM_ARGS["mpv"]
        return _PipePlayer(base)
    return None


class _PipePlayer:
    """把 24 kHz 16-bit 单声道裸 PCM 从 stdin 喂给播放器，边收边播。"""

    def __init__(self, cmd):
        self.cmd = cmd
        self.proc = None
        self.started = None

    def feed(self, pcm):
        if self.proc is None:
            self.started = time.time()
            self.proc = subprocess.Popen(self.cmd + ["-"], stdin=subprocess.PIPE,
                                         stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
        try:
            self.proc.stdin.write(pcm)
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError):
            pass

    def wait(self, timeout=600):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=timeout)
            except Exception:
                self.stop()
            self.proc = None

    def stop(self):
        if self.proc is not None:
            try:
                self.proc.terminate()
            except Exception:
                pass
            self.proc = None


class _FilePlayer:
    """afplay 只吃文件：先写临时 PCM，收完再播放（会慢半拍）。"""

    def __init__(self, exe):
        self.exe = exe
        self.buf = bytearray()

    def feed(self, pcm):
        self.buf += pcm

    def wait(self, timeout=600):
        if not self.buf:
            return
        fd, path = tempfile.mkstemp(suffix=".pcm")
        with os.fdopen(fd, "wb") as f:
            f.write(bytes(self.buf))
        try:
            subprocess.run([self.exe, path], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=timeout)
        except Exception:
            pass
        finally:
            self.buf = bytearray()
            try:
                os.remove(path)
            except OSError:
                pass

    def stop(self):
        self.buf = bytearray()


class Live:
    """REPL 的朗读中枢：队列 + 后台合成/播放线程。"""

    def __init__(self, api_key, base_url, voice="stella", sink=None):
        self.api_key = api_key
        self.base_url = base_url
        self.voice = voice
        self.q = queue.Queue()
        self.transcript = []          # 本轮已收到的全部文本
        self.utterances = []          # 已朗读过的句子
        self.spoken_len = 0           # 已切出去朗读的字符数（游标）
        self.state = "idle"           # idle / streaming / speaking
        self.lock = threading.Lock()
        self.stop_flag = threading.Event()
        self.chunk_chars = 120          # 单次 WS 会话内每块发送的字符数

        if sink is None:
            sink = make_player()
            self.player = sink
            self.own_player = True
        else:
            self.player = sink
            self.own_player = False
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    # -- feeding -----------------------------------------------------------
    def begin_turn(self):
        self.transcript, self.utterances = [], []
        self.spoken_len = 0
        self.state = "streaming"
        self.stop_flag.clear()

    def feed(self, text):
        """模型流式吐出的增量：累积 + 把已完整的句子交给朗读线程。"""
        self.transcript.append(text)

    def flush_sentences(self, min_len=8):
        """把已收到的文本里完整的句子推进队列（边生成边朗读）。"""
        raw = strip_for_speech("".join(self.transcript))
        rest = raw[self.spoken_len:]
        if not rest:
            return
        pieces = split_sentences(rest, min_len=min_len)
        consumed = sum(len(p) for p in pieces)
        # split_sentences 会吞掉句间空白，用剩余部分反推游标
        if consumed:
            idx = raw.find(pieces[-1], self.spoken_len) + len(pieces[-1])
            self.spoken_len = idx
        for s_ in pieces:
            self.say(s_)
            self.utterances.append(s_)

    def end_turn(self):
        raw = strip_for_speech("".join(self.transcript))
        rest = raw[self.spoken_len:]
        if rest.strip():
            for s_ in split_sentences(rest, min_len=1, keep_tail=True):
                self.say(s_)
                self.utterances.append(s_)
            self.spoken_len = len(raw)
        self.q.put(None)          # 本轮结束哨兵
        self.state = "speaking"

    def say(self, text):
        if text and text.strip():
            self.q.put(text.strip())

    # -- worker ------------------------------------------------------------
    def _work(self):
        """一句一条 WS 会话：句内分块发送，前一块还在合成时就把后一块塞进去。

        每句都 finish_text 并在收到 finish 后关闭；未成句的残句留在队列里等下一批，
        避免把半句话切碎成两次计费请求。
        """
        while True:
            item = self.q.get()
            if item is None:
                if self.player is not None:
                    self.player.wait()
                self.state = "idle"
                continue
            if self.stop_flag.is_set():
                continue
            try:
                self._speak(item)
            except Exception as e:            # 朗读失败绝不影响对话
                print(f"\n\033[33m[朗读失败] {e}\033[0m", file=sys.stderr)
                if self.player is not None:
                    self.player.wait()

    def _speak(self, text):
        """text 可能含多句：拆成 <= CHUNK 字符的块，逐块发送。"""
        chunks = [text[i:i + self.chunk_chars]
                  for i in range(0, len(text), self.chunk_chars)] or [text]
        with S.TTSStream(self.api_key, self.base_url, voice_id=self.voice,
                         format="pcm") as st:
            for i, c in enumerate(chunks):
                st.send_text(c)
                if i == 0:
                    st.finish_text() if len(chunks) == 1 else None
            if len(chunks) > 1:
                st.finish_text()
            for frame in st.frames():
                if self.stop_flag.is_set():
                    return
                if self.player is not None:
                    self.player.feed(frame)

    # -- controls ----------------------------------------------------------
    def stop_speaking(self):
        """打断：清空队列，丢弃剩余句子，杀掉播放器。"""
        self.stop_flag.set()
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        if self.player is not None:
            self.player.stop()
        self.state = "idle"
        self.stop_flag.clear()

    def wait_idle(self, timeout=600):
        t0 = time.time()
        while self.state != "idle" and time.time() - t0 < timeout:
            time.sleep(0.05)

    # -- reads -------------------------------------------------------------
    def current_text(self):
        return "".join(self.transcript).strip()

    def spoken_text(self):
        return "".join(self.utterances).strip()
