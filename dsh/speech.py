"""Speech: 语音识别 (ASR) 与 语音合成 (TTS).

  POST /v1/tools/asr    16-bit PCM WAV / Ogg Opus, ≤ 8 MiB, ≤ 120 s, 整段识别
  POST /v1/tools/tts    JSON in, audio out (streamed), wav / pcm
  wss:///v1/tools/tts   text frames in, binary audio frames out

Standard library only: the WebSocket transport lives in dsh/ws.py.
Unplayable inputs are fixed locally with ffmpeg when it is installed (it is on
iSH / Alpine: `apk add ffmpeg`).
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

from .ws import WSError, WebSocket

VOICES = {"stella": "海星 · 女声（默认）", "tide": "暗潮 · 男声"}

# 计费：TTS ¥3 / 10,000 字符（汉字算 2 字符）；ASR ¥0.78 / 小时音频。限时 5 折。
TTS_YUAN_PER_CHAR = 3.0 / 10000
ASR_YUAN_PER_HOUR = 0.78
DISCOUNT = 0.5

TTS_MAX_CHARS = 10000
TTS_MAX_BODY = 64 * 1024
ASR_MAX_BYTES = 8 * 1024 * 1024
ASR_MAX_SECONDS = 120
WAV_RATES = (8000, 16000, 22050, 24000, 32000, 44100, 48000)

WS_FINISH_CODES = {
    "success": "完成",
    "no_content": "没有可朗读的文本",
    "invalid_input": "输入不合法",
    "content_filter": "文本未通过内容审核",
    "input_timeout": "60 秒内没有收到文字，会话结束",
    "service_error": "服务端错误",
}


# ---------------------------------------------------------------- helpers
def billed_chars(text):
    """汉字算 2 个字符，英文字母、数字、空格等算 1 个。"""
    return sum(2 if ord(ch) > 0x2E7F else 1 for ch in text)


def tts_cost(text, discount=True):
    yuan = billed_chars(text) * TTS_YUAN_PER_CHAR
    return yuan * DISCOUNT if discount else yuan


def asr_cost(seconds, discount=True):
    yuan = max(1, int(seconds)) * ASR_YUAN_PER_HOUR / 3600
    return yuan * DISCOUNT if discount else yuan


def have_ffmpeg():
    return bool(shutil.which("ffmpeg"))


def ffprobe(path):
    """{'format': ..., 'rate': int|None, 'channels': int|None, 'seconds': float|None}"""
    info = {"format": None, "rate": None, "channels": None, "seconds": None}
    if not shutil.which("ffprobe"):
        return info
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", path],
            capture_output=True, text=True, timeout=30).stdout
        meta = json.loads(out or "{}")
    except Exception:
        return info
    info["format"] = (meta.get("format") or {}).get("format_name")
    try:
        info["seconds"] = float((meta.get("format") or {}).get("duration") or 0) or None
    except (TypeError, ValueError):
        pass
    for st in meta.get("streams") or []:
        if st.get("codec_type") == "audio":
            try:
                info["rate"] = int(st.get("sample_rate") or 0) or None
            except ValueError:
                pass
            info["channels"] = st.get("channels")
            break
    return info


def sniff_audio(path):
    """Detect the container by content, not by extension. Returns wav/pcm/ogg/other."""
    with open(path, "rb") as f:
        head = f.read(64)
    if head[:4] == b"OggS":
        return "ogg"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    return "other"


def _wav_shape(path):
    """(ok, reason) for a RIFF/WAVE file judged by fmt chunk alone."""
    try:
        with open(path, "rb") as f:
            data = f.read(4096)
    except OSError as e:
        return False, str(e)
    if len(data) < 36 or data[8:12] != b"WAVE":
        return False, "不是 WAV"
    pos = 12
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        size = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        if cid == b"fmt ":
            if pos + 8 + 16 > len(data):
                return False, "fmt 块不完整"
            fmt, ch, rate = struct.unpack("<HHI", data[pos + 8:pos + 16])
            bits = struct.unpack("<H", data[pos + 22:pos + 24])[0]
            if fmt not in (1, 0xFFFE):
                return False, f"非 PCM 编码（fmt={fmt}）"
            if bits != 16:
                return False, f"{bits} 位，需要 16 位"
            if rate not in WAV_RATES:
                return False, f"{rate} Hz，需为 {', '.join(map(str, WAV_RATES))} 之一"
            if ch not in (1, 2):
                return False, f"{ch} 声道"
            return True, f"{rate} Hz / {ch} 声道 / 16 位"
        pos += 8 + size + (size & 1)
    return False, "找不到 fmt 块"


def transcode(src, dst=None, rate=16000):
    """Normalise any input to 16 kHz mono 16-bit PCM WAV (ASR-friendly)."""
    if not have_ffmpeg():
        raise RuntimeError("需要 ffmpeg 转码：apk add ffmpeg（或用 --fix 前先安装）")
    dst = dst or os.path.join(tempfile.gettempdir(),
                              os.path.splitext(os.path.basename(src))[0] + ".asr.wav")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-i", src, "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", dst]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("转码失败：" + (r.stderr.strip()[:400] or "ffmpeg 退出码 %d" % r.returncode))
    return dst


def fix_for_asr(path):
    """Trim to 120 s and/or transcode; returns (path, notes[])."""
    notes = []
    info = ffprobe(path)
    secs = info.get("seconds") or 0
    kind = sniff_audio(path)
    ok, reason = _wav_shape(path) if kind == "wav" else (kind == "ogg", kind)
    size = os.path.getsize(path)
    if kind == "wav" and ok and size <= ASR_MAX_BYTES and secs <= ASR_MAX_SECONDS:
        return path, notes
    if not have_ffmpeg():
        raise RuntimeError("音频需要预处理（%s），但未安装 ffmpeg：apk add ffmpeg" % reason)
    out = os.path.join(tempfile.gettempdir(),
                       os.path.splitext(os.path.basename(path))[0] + ".asr.wav")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", path,
           "-t", str(ASR_MAX_SECONDS), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("转码失败：" + (r.stderr.strip()[:400] or "ffmpeg 退出码 %d" % r.returncode))
    if kind == "wav":
        notes.append(f"WAV 规格不合规（{reason}）→ 已转 16 kHz 单声道")
    else:
        notes.append(f"非 WAV（{kind}）→ 已转 16 kHz 单声道 WAV")
    if secs > ASR_MAX_SECONDS:
        notes.append(f"时长 {secs:.0f}s 超过 120s → 已截断")
    if size > ASR_MAX_BYTES:
        notes.append(f"大小 {size/1048576:.1f} MiB 超限 → 已重新编码")
    return out, notes


def pcm_to_wav(pcm_path, wav_path, rate=24000, channels=1):
    with open(pcm_path, "rb") as f:
        blob = f.read()
    if have_ffmpeg():
        r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                            "-f", "s16le", "-ar", str(rate), "-ac", str(channels),
                            "-i", pcm_path, wav_path], capture_output=True, text=True)
        if r.returncode == 0:
            return wav_path
    # 纯 Python 兜底：套一个 44 字节的 WAV 头
    data_size = len(blob)
    hdr = (b"RIFF" + struct.pack("<I", 36 + data_size) + b"WAVEfmt "
           + struct.pack("<IHHIIHH", 16, 1, channels, rate, rate * channels * 2,
                         channels * 2, 16)
           + b"data" + struct.pack("<I", data_size))
    with open(wav_path, "wb") as f:
        f.write(hdr + blob)
    return wav_path


_OGG_CRC = []
for _i in range(256):
    _r = _i << 24
    for _ in range(8):
        _r = ((_r << 1) ^ 0x04C11DB7) if (_r & 0x80000000) else (_r << 1)
        _r &= 0xFFFFFFFF
    _OGG_CRC.append(_r)

# Opus TOC 的 config → 每帧采样数（48 kHz 下）：SILK 10/20/40/60ms，hybrid/CELT 2.5~20ms
_OPUS_FRAME_SAMPLES = {
    0: 480, 1: 960, 2: 1920, 3: 2880,          # SILK NB/MB/WB
    4: 480, 5: 960, 6: 1920, 7: 2880,          # hybrid SWB/FB
    8: 120, 9: 240, 10: 480, 11: 960,          # CELT NB
    12: 120, 13: 240, 14: 480, 15: 960,        # CELT WB
    16: 120, 17: 240, 18: 480, 19: 960,        # CELT SWB
    20: 120, 21: 240, 22: 480, 23: 960,        # CELT FB
    24: 120, 25: 240, 26: 480, 27: 960,
    28: 120, 29: 240, 30: 480, 31: 960,
}


def _ogg_page(seq, granule, packets, head_type=0, serial=0x5EED0001):
    """One Ogg page (its own CRC). `packets` are joined into the page body."""
    segs = []
    for p in packets:
        n = len(p)
        while n >= 255:
            segs.append(255)
            n -= 255
        segs.append(n)
    if len(segs) > 255:
        raise RuntimeError("单页段表超过 255，需要拆页")
    body = b"".join(packets)
    head = (b"OggS" + bytes([0, head_type]) + struct.pack("<q", granule)
            + struct.pack("<I", serial) + struct.pack("<I", seq)
            + b"\x00\x00\x00\x00" + bytes([len(segs)]) + bytes(segs))
    crc_at = 22                      # OggS(4)+ver(1)+type(1)+granule(8)+serial(4)+seq(4)
    page = bytearray(head + body)     # head 的 CRC 字段已置 0
    crc = 0
    for b in page:
        crc = ((crc << 8) & 0xFFFFFFFF) ^ _OGG_CRC[((crc >> 24) ^ b) & 0xFF]
    page[crc_at:crc_at + 4] = struct.pack("<I", crc)
    return bytes(page)


def opus_packets(blob):
    """兜底：拿不到帧边界时，按 TOC 的 C 字段与帧长表切分。"""
    out, pos, n = [], 0, len(blob)
    while pos < n:
        start, toc = pos, blob[pos]
        pos += 1
        if pos >= n:
            return None
        c = toc & 0x03
        if c == 0:
            count = 1
        else:
            code = blob[pos]
            pos += 1
            count = code & 0x3F
            if code & 0x40 and pos < n:
                pos += 1
        if count == 0:
            return None
        for i in range(count):
            if pos >= n:
                return None
            b0 = blob[pos]
            pos += 1
            length = b0
            if i < count - 1 and b0 >= 252:
                if pos >= n:
                    return None
                length = b0 + 4 * blob[pos]
                pos += 1
            if pos + length > n:
                return None
            pos += length
        out.append(blob[start:pos])
    return out


def opus_to_ogg(opus_path, ogg_path, channels=1, serial=0x5EED0001, sizes=None):
    """裸 Opus 包（服务端不下发容器）→ Ogg Opus 文件。

    ffmpeg 的 opus demuxer 不接受裸包，所以自己写 Ogg 容器：
    OpusHead + OpusTags + 音频页（每页一个包）。本机 ffmpeg 也没有 opus 编码器，
    无法自校验，但 Ogg 结构是标准写法。

    `sizes` 给出每个 Opus 包的字节数——WebSocket 下发的二进制帧正好是一包一个，
    流式写入时顺手记下即可；给不出时退回逐帧 TOC 切分。
    """
    with open(opus_path, "rb") as f:
        blob = f.read()
    if not blob:
        raise RuntimeError("没有音频数据")
    if sizes:
        packets, pos = [], 0
        for n in sizes:
            packets.append(blob[pos:pos + n])
            pos += n
        if pos != len(blob):
            raise RuntimeError(f"包长与数据不符（{pos} ≠ {len(blob)}）")
    else:
        packets = opus_packets(blob)
    if not packets:
        raise RuntimeError("无法切分 Opus 包（数据可能已被截断）")
    head = (b"OpusHead" + bytes([1, channels]) + struct.pack("<H", 312)
            + struct.pack("<I", 48000) + struct.pack("<h", 0) + b"\x00")
    tag = b"OpusTags" + struct.pack("<I", 8) + b"dsh tts " + struct.pack("<I", 0)
    pages = [_ogg_page(0, 0, [head], head_type=0x02, serial=serial),
             _ogg_page(1, 0, [tag], head_type=0x00, serial=serial)]
    seq, granule = 2, 0
    for pkt in packets:
        frames = _OPUS_FRAME_SAMPLES.get(pkt[0] >> 3, 960)
        c = pkt[0] & 0x03
        granule += frames if c == 0 else frames * ((pkt[1] & 0x3F) if len(pkt) > 1 else 1)
        pages.append(_ogg_page(seq, granule, [pkt], head_type=0x00, serial=serial))
        seq += 1
    pages.append(_ogg_page(seq, granule, [], head_type=0x04, serial=serial))
    with open(ogg_path, "wb") as f:
        f.write(b"".join(pages))
    return ogg_path


# ---------------------------------------------------------------- TTS WS
class TTSStream:
    """WebSocket 流式合成：`send_text` 任意切块，`frames()` 边收边给音频。"""

    def __init__(self, api_key, base_url="https://api.deepseek.com", voice_id="stella",
                 format="pcm", filter_markdown=True, timeout=120):
        root = base_url.rstrip("/")
        for suf in ("/beta", "/anthropic"):
            if root.endswith(suf):
                root = root[: -len(suf)]
        host = root.replace("https://", "wss://").replace("http://", "ws://")
        q = "voice_id=%s&format=%s&filter_markdown=%s" % (
            voice_id, format, "true" if filter_markdown else "false")
        self.url = f"{host}/v1/tools/tts?{q}"
        # 鉴权两种都行：请求头，或不带空格的子协议 bearer.<key>
        self.ws = WebSocket(self.url, headers={"Authorization": "Bearer " + api_key},
                            timeout=timeout)
        self.finish = None
        self.bytes = 0
        self.sizes = []      # 每个二进制帧的字节数 = 每个 Opus 包的包长

    def send_text(self, text):
        self.ws.send_json({"event": "text", "text": text})

    def finish_text(self):
        self.ws.send_json({"event": "finish_text"})

    def frames(self):
        """Yield audio packets; returns after the {"event":"finish"} message.

        Each binary WebSocket frame is exactly one Opus packet (or a PCM chunk).
        """
        while True:
            try:
                kind, data = self.ws.recv()
            except WSError as e:
                raise RuntimeError(str(e)) from None
            if kind == "binary":
                self.bytes += len(data)
                self.sizes.append(len(data))
                yield data
                continue
            try:
                msg = json.loads(data)
            except json.JSONDecodeError:
                continue
            if msg.get("event") == "finish":
                self.finish = msg
                code = msg.get("code")
                if code != "success":
                    raise RuntimeError(f"合成失败 [{code}] "
                                       f"{WS_FINISH_CODES.get(code, '')} {msg.get('message') or ''}".strip())
                return

    def close(self):
        self.ws.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def play_wav(path):
    """本地播放：优先 ffplay，其次系统播放器，最后只提示路径。"""
    if shutil.which("ffplay"):
        subprocess.run(["ffplay", "-hide_banner", "-loglevel", "quiet", "-autoexit", path])
        return True
    if shutil.which("afplay"):
        subprocess.run(["afplay", path])
        return True
    if shutil.which("aplay"):
        subprocess.run(["aplay", "-q", path])
        return True
    return False


def write_audio(chunks, fmt="wav"):
    """Collect TTS chunks into a temp file; returns path."""
    suffix = ".wav" if fmt == "wav" else ".pcm"
    fd, path = tempfile.mkstemp(prefix="dsh-tts-", suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        for ch in chunks:
            f.write(ch)
    return path


def dash(text, n=28):
    return text if len(text) <= n else text[: n - 1] + "…"


def eprint(msg):
    print(msg, file=sys.stderr)
