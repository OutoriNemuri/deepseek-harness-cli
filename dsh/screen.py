"""Bottom-pinned TUI chrome for the REPL.

Idle layout (``view == "input"``)::

    │ 历史输出（整段保留在内存缓冲里，PgUp/PgDn 可回看）
    ├─ 状态行
    └─ 输入框（多行软换行，贴在终端底部）

Working layout (``view == "stream"``)：底部两行变成实时状态条
（转轮 + 当前动作 + 已用时 + ↑↓ token），刚输出的半行画在它上面。

历史不依赖终端自己的 scrollback：所有输出都留在 ``self._lines`` 里，
重新绘制视口即可回看任意早的内容（上限 MAX_LINES 行）。

只在 stdout/stdin 都是 TTY 时启用；否则每次调用都退化成普通 ``print``，
管道与 ``--json`` 输出不受影响。纯标准库（termios / tty / select）。
"""
from __future__ import annotations

import os
import re
import signal
import shutil
import sys
import threading
import time
import unicodedata
from functools import lru_cache

from .render import C, c

HINT = "⏎ 发送 · ⇧⏎ 换行 · ^C 中断 · PgUp/^P 回看"
HINT_SHORT = "PgUp/^P 回看"
# 没有 PgUp/PgDn 的键盘（手机软键盘等）替代键：Ctrl-P/N、Alt/Ctrl+↑↓、Esc 前缀 k/j
SCROLL_UP_KEYS = ("\x1b[5~", "\x10", "\x1b[1;3A", "\x1b[1;5A")
SCROLL_DOWN_KEYS = ("\x1b[6~", "\x0e", "\x1b[1;3B", "\x1b[1;5B")
_SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_PASTE_HOLD = 0.05   # 回车后若紧接着还有输入，判为粘贴内容里的换行
MAX_LINES = 4000     # 历史缓冲上限（逻辑行）


# ------------------------------------------------------------------ width
def cell_width(s):
    n = 0
    for ch in s:
        if unicodedata.combining(ch) or ch in "\u200b\u200c\u200d\ufe0f":
            continue
        n += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return n


_ANSI = re.compile(r"\033\[[0-9;?]*[A-Za-z]")


def _clip(s, width):
    """按显示宽度截断（ANSI 转义不占宽度、不会被切断），溢出不补 …。"""
    if width <= 0:
        return ""
    out, acc, i = [], 0, 0
    while i < len(s):
        m = _ANSI.match(s, i)
        if m:
            out.append(m.group(0))
            i = m.end()
            continue
        ch = s[i]
        cw = cell_width(ch)
        if acc + cw > width:
            break
        out.append(ch)
        acc += cw
        i += 1
    return "".join(out) + "\033[0m"


def _fit(s, width):
    """状态行等纯文本用：先裁宽再补空格。"""
    t = _clip(_ANSI.sub("", s), width)
    return t + " " * max(width - cell_width(t), 0)


def _sgr_update(style, seq):
    """更新「当前生效的 SGR 样式」：用于软换行时把颜色带到续行。"""
    if not (seq.startswith("\033[") and seq.endswith("m")):
        return style
    params = seq[2:-1]
    if params in ("", "0"):
        return ""
    parts = params.split(";")
    if "0" in parts:
        idx = max(k for k, v in enumerate(parts) if v == "0")
        rest = [v for v in parts[idx + 1:] if v != ""]
        return "\033[" + ";".join(rest) + "m" if rest else ""
    return style + seq


def _wrap(line, limit):
    """把一行按显示宽度软换行（ANSI 序列整体带走，不占宽度）。

    续行会补上换行时仍然生效的 SGR 样式（否则只有第一段有颜色）。
    """
    if limit <= 0:
        return [line]
    out, cur, w, i = [], [], 0, 0
    style = ""
    while i < len(line):
        m = _ANSI.match(line, i)
        if m:
            seq = m.group(0)
            cur.append(seq)
            style = _sgr_update(style, seq)
            i = m.end()
            continue
        ch = line[i]
        cw = cell_width(ch)
        if w + cw > limit and w:
            out.append("".join(cur))
            cur = [style] if style else []
            w = 0
        cur.append(ch)
        w += cw
        i += 1
    out.append("".join(cur))
    return out


@lru_cache(maxsize=12000)
def _wrap_line(line, limit):
    """带缓存版本的软换行：历史行+宽度不变时不必每帧重算（历史行带前导空格）。"""
    return tuple(_wrap(" " + line, limit))


def _size():
    cols, rows = shutil.get_terminal_size((80, 24))
    return rows, cols


def _fmt_tokens(n):
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


# ---------------------------------------------------------------- streams
class _Writer:
    """转发到真实 stdout/stderr；有界面时改写进滚动区。"""

    _plain = False

    def __init__(self, stream, screen, name):
        self._stream = stream
        self._screen = screen
        self._name = name

    def write(self, s):
        if not self._screen.active or self._plain:
            return self._stream.write(s)
        self._screen.write(s)
        return len(s)

    def flush(self):
        try:
            self._stream.flush()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self._stream, name)


# ----------------------------------------------------------------- screen
class Screen:
    def __init__(self, status=None, composer=None, keybinds=None):
        off = (os.environ.get("DSH_TUI") or "").strip().lower() in ("0", "off", "false", "no")
        self.tty = bool(sys.stdout.isatty() and sys.stdin.isatty()) and not off
        self.active = False
        self.status = status            # () -> str：状态行右侧信息
        self.composer = composer        # () -> str | None：输入区上方的提示（附件等）
        self.keybinds = keybinds or []  # [(key, callback)]
        self.rows = self.cols = 0
        # 历史缓冲：已提交的逻辑行（ANSI）+ 当前半行
        self._lines = []
        self._partial = ""
        self._scroll = 0                # 向上回看的视觉行数（0 = 贴底）
        self._status_txt = ""
        self._view = "input"
        self._busy = ""
        self._busy_at = 0.0
        self._frame = 0
        self._up = self._down = 0
        self._input_rows = 1
        self._last_input = None         # (prompt, buf, cur)
        self._pending_clear = True
        self._vis_total = 0          # 视觉行数缓存
        self._vis_n = 0              # 已计入缓存的逻辑行数
        self._vis_cw = 0
        self._esc_pending = False        # 收到单独的 Esc：下一步 k/j 翻页
        self._dirty = False              # 有新行待画：由动画线程合并重绘
        self._last_bar = 0.0
        self._lock = threading.RLock()   # 动画线程与主线程的绘制互斥
        self._anim = None                # 后台转轮线程
        self._anim_stop = threading.Event()

    # ---------------------------------------------------------- lifecycle
    def attach(self):
        if not self.tty or self.active:
            return False
        try:
            self._out, self._err = sys.stdout, sys.stderr
            self.rows, self.cols = _size()
            self._out.write("\033[?1049h\033[H\033[2J\033[?25l")
            self._out.flush()
        except Exception:
            return False
        self.active = True
        sys.stdout = _Writer(self._out, self, "out")
        sys.stderr = _Writer(self._err, self, "err")
        for sig in (signal.SIGTERM, signal.SIGHUP):
            try:
                signal.signal(sig, self._die)
            except Exception:
                pass
        try:
            signal.signal(signal.SIGWINCH, self._on_resize)
        except Exception:
            pass
        self._status_txt = self._compute_status()
        self.paint_all()
        self._anim_stop.clear()
        self._anim = threading.Thread(target=self._animate, name="dsh-spinner", daemon=True)
        self._anim.start()
        return True

    def _animate(self):
        """终端不会自己重绘：后台线程每 50ms 干两件事——

        1. 把 write() 攒下的新行合并成一次重绘（流式 Markdown 一行行来时不再整屏重绘 N 次）；
        2. 等待模型时重画底部状态条（转轮 / 已用秒数），否则它只在有输出时才动。
        """
        while not self._anim_stop.wait(0.05):
            if not self.active:
                break
            stream_busy = (self._view == "stream" and (self._busy or self._up or self._down)
                           and time.time() - self._last_bar >= 0.08)
            if not (self._dirty or stream_busy):
                continue
            try:
                with self._lock:
                    if not self.active:
                        break
                    if self._dirty:
                        self._dirty = False
                        self._paint_all()
                    elif stream_busy and self._view == "stream":
                        self._bar()
                        self._last_bar = time.time()
                    self._out.flush()
            except Exception:
                break

    def _die(self, *a):
        self.detach()
        os._exit(143)

    def _on_resize(self, *a):
        self._pending_clear = True
        self._scroll = 0

    def detach(self):
        if not self.active:
            return
        self.active = False
        self._anim_stop.set()
        if self._anim is not None and self._anim is not threading.current_thread():
            self._anim.join(timeout=0.5)
        self._anim = None
        try:
            # 退出备用屏前把历史倒回主屏，终端自己的 scrollback 也能留一份
            tail = self._lines[-MAX_LINES:]
            body = "\n".join(tail)
            if self._partial:
                body += ("\n" if body else "") + self._partial
            if body:
                self._out.write("\033[0m" + body + "\033[0m\n")
            self._out.write("\033[0m\033[?25h\033[?1049l")
            self._out.flush()
        except Exception:
            pass
        sys.stdout, sys.stderr = self._out, self._err

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, *a):
        self.detach()
        return False

    # ----------------------------------------------------------- geometry
    def _sync_size(self):
        rows, cols = _size()
        if (rows, cols) != (self.rows, self.cols):
            self.rows, self.cols = rows, cols
            self._pending_clear = True
            self._scroll = 0
        return self.rows, self.cols

    def _cw(self):
        return max(self.cols - 2, 8)

    # ---------------------------------------------------------- primitives
    def _move(self, row, col=1):
        self._out.write(f"\033[{row};{col}H")

    def _line(self, row, text):
        """在 row 行写一行带 ANSI 的文本并清到行尾。"""
        self._move(row, 1)
        self._out.write("\033[0m")
        self._out.write(_clip(text, self.cols))
        self._out.write("\033[0m\033[K")

    def _blank(self, row):
        self._move(row, 1)
        self._out.write("\033[0m\033[K")

    # ------------------------------------------------------------ history
    def write(self, s):
        s = str(s)
        if not s:
            return
        if not self.active:
            sys.stdout.write(s)
            sys.stdout.flush()
            return
        s = s.replace("\r", "").replace("\x00", "")
        if self._view == "input":
            self._enter_stream()
        if "\n" in s:
            parts = s.split("\n")
            self._partial += parts[0]
            for p in parts[1:]:
                self._lines.append(self._partial)
                self._partial = p
            if len(self._lines) > MAX_LINES:
                del self._lines[: len(self._lines) - MAX_LINES]
            self._dirty = True          # 合并重绘：动画线程 50ms 内统一画，或下个按键立即画
        else:
            self._partial += s
            if self._dirty:
                self.paint_all()        # 有待画的新行：整屏画一次（顺带画半行）
            else:
                self._paint_partial()

    def set_partial(self, text):
        """替换当前未换行的半行（流式渲染用；text 可含 ANSI）。"""
        if not self.active:
            sys.stdout.write(text)
            return
        if self._view == "input":
            self._enter_stream()
        self._partial = str(text)
        self._paint_partial()

    def reset_partial(self):
        if self._partial:
            self._partial = ""
            if self.active and self._view == "stream":
                self._paint_partial()

    # ------------------------------------------------------------ visuals
    def _tail_visuals(self, n):
        """从历史尾部取最后 n 条视觉行（已软换行 + 左缩进）。"""
        cw = self._cw()
        out = []
        for line in reversed(self._lines):
            segs = _wrap_line(line, cw)
            out.extend(reversed(segs))
            if len(out) >= n:
                break
        out.reverse()
        return out[-n:] if n > 0 else []

    def _total_visuals(self):
        """视觉行总数（增量缓存：历史只追加/裁剪，不必每次重算全部）。"""
        cw = self._cw()
        n = len(self._lines)
        if cw != self._vis_cw or n < self._vis_n:
            self._vis_total, self._vis_n, self._vis_cw = 0, 0, cw
        if n > self._vis_n:
            for line in self._lines[self._vis_n:]:
                self._vis_total += len(_wrap_line(line, cw))
            self._vis_n = n
        return self._vis_total

    def _content_rows(self, input_lines):
        if self._view == "input" and self._last_input is not None:
            return max(self.rows - input_lines - 1, 1)   # 状态行 + 输入框
        return max(self.rows - 3, 1)                     # 半行 + 状态行 + 状态条

    # -------------------------------------------------------------- paint
    def paint_all(self):
        if not self.active:
            return
        with self._lock:
            self._dirty = False
            self._paint_all()

    def _paint_all(self):
        if not self.active:
            return
        rows, cols = self._sync_size()
        if self._pending_clear:
            self._pending_clear = False
            self._out.write("\033[0m\033[H\033[2J")

        input_layout = None
        if self._view == "input" and self._last_input is not None:
            prompt, buf, cur = self._last_input
            input_layout = _layout_input(prompt, buf, cur, cols, rows)
        shown = len(input_layout.lines) if input_layout else 0
        avail = self._content_rows(shown)
        self._input_rows = max(shown, 1)

        # 视口：贴着尾巴，或向上偏移 scroll 行
        total = self._total_visuals()
        max_scroll = max(total - avail, 0)
        self._scroll = max(0, min(self._scroll, max_scroll))
        end = total - self._scroll
        start = max(end - avail, 0)
        if end:
            # 取 [start, end) 这段视觉行：先拿「从 start 到末尾」的尾巴，再切出前 end-start 行
            visuals = self._tail_visuals(max(total - start, 0))[: end - start]
        else:
            visuals = []
        top = avail - len(visuals)

        for r in range(1, avail + 1):
            idx = r - top
            self._line(r, visuals[idx] if 0 <= idx < len(visuals) else "")

        if self._view == "input" and input_layout is not None:
            base = rows - shown + 1
            self._status_row(base - 1)
            for i in range(shown):
                row = base + i
                self._line(row, input_layout.lines[i])
            if input_layout.pos is not None:
                crow, ccol = input_layout.pos
                self._move(base + crow, min(ccol + 1, cols))
        else:
            self._line(rows - 2, " " + self._partial)
            self._status_row(rows - 1)
            self._bar()
        self._out.flush()

    def _paint_partial(self):
        """只重画半行（流式 token 走这里，避免整屏重绘）。"""
        if not self.active or self._view != "stream":
            return
        with self._lock:
            if not self.active or self._view != "stream":
                return
            rows, cols = self._sync_size()
            self._line(rows - 2, " " + self._partial)
            self._out.flush()

    def redraw(self):
        self.paint_all()

    def _status_row(self, row):
        extra = None
        if callable(self.composer):
            try:
                extra = self.composer()
            except Exception:
                extra = None
        left = extra or self._status_txt
        if self._esc_pending:
            right = " Esc k 上翻 · j 下翻 · g 顶部 "
            short = " Esc k/j "
        elif self._scroll:
            right = f" ↑ 回看 {self._scroll} 行 · PgDn/^N 返回 "
            short = f" ↑ 回看 {self._scroll} 行 "
        else:
            right = " " + HINT
            short = " " + HINT_SHORT
        # 窄屏：右侧提示先降级为短版，仍放不下就整条省略，保证左侧状态至少 12 列
        room = self.cols - 1 - cell_width(right)
        if room < 12:
            right = short if cell_width(short) else ""
            room = self.cols - 1 - cell_width(right)
        if room < 12:
            right = ""
            room = self.cols - 1
        left = " " + _fit(left, max(room, 1))
        pad = max(self.cols - cell_width(left) - cell_width(right), 0)
        text = c(left, C.YELLOW if extra else C.GRAY) + " " * pad + c(right, C.GRAY)
        self._line(row, text)

    def _bar(self):
        with self._lock:
            self._bar_unlocked()

    def _bar_unlocked(self):
        rows, cols = self.rows, self.cols
        self._status_row(rows - 1)
        self._frame += 1
        label = self._busy
        if label and time.time() - self._busy_at >= 1:
            label += f"  {time.time() - self._busy_at:.0f}s"
        lead = " " + c(_SPIN[self._frame % len(_SPIN)] + " " + label, C.CYAN) if label else " "
        tail = ""
        if self._up or self._down:
            tail = c(f"  ↑{_fmt_tokens(self._up)} ↓{_fmt_tokens(self._down)}", C.GRAY)
        room = max(cols - 2 - cell_width(_ANSI.sub("", tail)), 8)
        self._line(rows, _clip(lead, room) + tail)

    # ------------------------------------------------------- stream hooks
    def _enter_stream(self):
        self._view = "stream"
        self._last_input = None
        if self.active:
            self.paint_all()

    def _leave_stream(self):
        if self._partial:
            self._lines.append(self._partial)
            self._partial = ""
        self._view = "input"
        self._status_txt = self._compute_status()
        if self.active:
            self.paint_all()

    def begin_stream(self, label="思考中…"):
        if not self.active:
            return
        self._busy, self._busy_at = label, time.time()
        self._up = self._down = 0
        self._view = "stream"
        self._last_input = None
        self.paint_all()

    def busy(self, label):
        self._busy = label
        self._busy_at = time.time()
        if self.active and self._view == "stream":
            self._bar()
            self._out.flush()

    def tokens(self, up=None, down=None):
        if up is not None:
            self._up = up
        if down is not None:
            self._down = down

    def clear_busy(self):
        if not self.active:
            return
        self._busy = ""
        self._status_txt = self._compute_status()
        if self._view == "stream":
            self._bar()
            self._out.flush()
        else:
            self.paint_all()

    def refresh_status(self):
        if not self.active:
            return
        self._status_txt = self._compute_status()
        self.paint_all()

    def set_status(self, text):
        self._status_txt = text

    def end_stream(self, status=None):
        if not self.active:
            return
        self._busy = ""
        self._up = self._down = 0
        if status:
            self._status_txt = status
        self._leave_stream()

    def _compute_status(self):
        try:
            return self.status() if callable(self.status) else ""
        except Exception:
            return ""

    # ------------------------------------------------------- scrolling
    def scroll_by(self, delta):
        """向上（+）或向下（-）回看若干视觉行。"""
        if not self.active:
            return
        self._scroll = max(0, self._scroll + delta)
        self.paint_all()

    def scroll_page(self, direction):
        if not self.active:
            return
        page = max(self._content_rows(self._input_rows) - 2, 1)
        self.scroll_by(page * direction)
        self._scroll = max(0, min(self._scroll, max(self._total_visuals() - self._content_rows(self._input_rows), 0)))
        self.paint_all()

    # ------------------------------------------------------------- input
    def input(self, prompt="› ", history=None):
        """底部常驻输入框；返回一行文本。EOF 抛 EOFError，Ctrl-C 抛 KeyboardInterrupt。"""
        if not self.active:
            return input(prompt if sys.stdout.isatty() else "› ")
        buf, cur = [], 0
        hist = history if history is not None else []
        hidx = None
        try:
            import tty
            import termios
            fd = sys.stdin.fileno()
            saved = termios.tcgetattr(fd)
        except Exception:
            saved = None
        try:
            if saved is not None:
                tty.setraw(fd)
            self._out.write("\033[?2004h")     # 括号粘贴
            self._out.flush()
            self._view = "input"
            self._scroll = 0
            self._last_input = (prompt, list(buf), cur)
            need_draw = True
            while True:
                if need_draw:
                    self._last_input = (prompt, list(buf), cur)
                    self.paint_all()
                    need_draw = False
                key = _read_key(0.25)
                if key is None:
                    continue
                if self._esc_pending:
                    # Esc 前缀：单按 Esc 再按 k/j/g（没有 PgUp/PgDn 的键盘用）
                    self._esc_pending = False
                    if key == "\x1b":
                        self._esc_pending = True
                        continue
                    low = key.lower()
                    if low == "k":
                        self.scroll_page(+1)
                        continue
                    if low == "j":
                        self.scroll_page(-1)
                        continue
                    if low == "g":
                        self._scroll = 10 ** 6
                        self.scroll_by(0)
                        continue
                    need_draw = True
                if key == "\x1b":                       # 单独的 Esc：进入前缀状态
                    self._esc_pending = True
                    need_draw = True
                    continue
                if key in SCROLL_UP_KEYS:                # PgUp / ^P / Alt↑ / Ctrl↑
                    self.scroll_page(+1)
                    continue
                if key in SCROLL_DOWN_KEYS:              # PgDn / ^N / Alt↓ / Ctrl↓
                    self.scroll_page(-1)
                    continue
                if len(key) == 2 and key[0] == "\x1b" and key[1].isalpha():
                    # Esc+k/j/g 紧挨着发来的（两键一次读到）
                    low = key[1].lower()
                    if low == "k":
                        self.scroll_page(+1)
                        continue
                    if low == "j":
                        self.scroll_page(-1)
                        continue
                    if low == "g":
                        self._scroll = 10 ** 6
                        self.scroll_by(0)
                        continue
                need_draw = True
                if key == "\x1b[200~":               # 括号粘贴：整块插入，内含换行留作软换行
                    pasted = _read_paste(fd)
                    buf[cur:cur] = list(pasted)
                    cur += len(pasted)
                    continue
                if key in ("\r", "\n"):
                    if buf and _pending(fd, _PASTE_HOLD):
                        buf.insert(cur, "\n")       # 粘贴里的换行，不提交
                        cur += 1
                        continue
                    text = "".join(buf)
                    self._clear_input()
                    if text.strip():
                        hist.append(text)
                    return text
                if key == "\x03":                     # Ctrl-C
                    if buf:
                        buf, cur = [], 0
                        continue
                    self._clear_input()
                    raise KeyboardInterrupt
                if key == "\x04":                     # Ctrl-D
                    if not buf:
                        self._clear_input()
                        raise EOFError
                    if cur < len(buf):
                        del buf[cur]
                elif key in ("\x7f", "\b"):
                    if cur > 0:
                        del buf[cur - 1]
                        cur -= 1
                elif key == "\x15":                   # Ctrl-U
                    del buf[:cur]
                    cur = 0
                elif key == "\x0b":                   # Ctrl-K
                    del buf[cur:]
                elif key == "\x17":                   # Ctrl-W
                    i = cur
                    while i > 0 and buf[i - 1] == " ":
                        i -= 1
                    while i > 0 and buf[i - 1] != " ":
                        i -= 1
                    del buf[i:cur]
                    cur = i
                elif key in ("\x1b[D", "\x02"):
                    cur = max(cur - 1, 0)
                elif key in ("\x1b[C", "\x06"):
                    cur = min(cur + 1, len(buf))
                elif key in ("\x1b[H", "\x01"):
                    cur = 0
                elif key in ("\x1b[F", "\x05"):
                    cur = len(buf)
                elif key == "\x1b[A":                 # ↑ 历史
                    if hist:
                        hidx = len(hist) - 1 if hidx is None else max(hidx - 1, 0)
                        buf, cur = list(hist[hidx]), len(hist[hidx])
                elif key == "\x1b[B":                 # ↓ 历史
                    if hidx is not None:
                        hidx += 1
                        if hidx >= len(hist):
                            hidx, buf, cur = None, [], 0
                        else:
                            buf, cur = list(hist[hidx]), len(hist[hidx])
                elif key == "\x1b[1;2A":              # Shift+↑ 回看
                    self.scroll_page(+1)
                    need_draw = False
                elif key == "\x1b[1;2B":              # Shift+↓
                    self.scroll_page(-1)
                    need_draw = False
                elif key == "\x0c":                   # Ctrl-L
                    self._pending_clear = True
                elif key.startswith("\x1b"):
                    for k, fn in self.keybinds:
                        if key == k:
                            self._clear_input()
                            fn()
                            break
                elif key >= " ":
                    buf.insert(cur, key)
                    cur += 1
        finally:
            try:
                self._out.write("\033[?2004l")
            except Exception:
                pass
            if saved is not None:
                try:
                    termios.tcsetattr(fd, termios.TCSADRAIN, saved)
                except Exception:
                    pass

    def _clear_input(self):
        """提交后收起输入框：清掉旧输入行，回到满屏历史。"""
        self._scroll = 0
        self._esc_pending = False
        self._last_input = None
        self._input_rows = 1
        if self.active:
            self.paint_all()


# --------------------------------------------------------------- input layout
class _InputLayout:
    def __init__(self, lines, pos):
        self.lines = lines
        self.pos = pos          # (row, col) 0-based，屏幕内相对输入区首行


def _layout_input(prompt, buf, cur, cols, rows):
    """把输入框内容按宽度软换行，并算出光标位置。"""
    pw = cell_width(prompt)
    avail = max(cols - pw - 1, 8)
    text = "".join(buf)
    lines, curline, w = [], [], 0
    cpos = None
    for idx, ch in enumerate(text):
        if idx == cur:
            cpos = (len(lines), pw + w)
        cw = cell_width(ch)
        if w + cw > avail:
            lines.append("".join(curline))
            curline, w = [], 0
            if idx == cur:
                cpos = (len(lines), pw)
        curline.append(ch)
        w += cw
    if cur == len(text):
        cpos = (len(lines), pw + w)
    lines.append("".join(curline))
    crow, ccol = cpos or (0, pw)
    shown = min(len(lines), max(rows - 3, 1))
    crow = min(crow, shown - 1)
    out = []
    for i in range(shown):
        if i == 0:
            out.append(c(prompt, C.CYAN, C.BOLD) + lines[i])
        else:
            out.append(c(" " * pw, C.CYAN) + lines[i])
    return _InputLayout(out, (crow, ccol))


# --------------------------------------------------------------- key read
def _read_key(timeout):
    try:
        fd = sys.stdin.fileno()
    except Exception:
        return None
    try:
        r, _, _ = select_wait(fd, timeout)
    except Exception:
        return None
    if not r:
        return None
    b = os.read(fd, 1)
    if not b:
        raise EOFError
    if b == b"\x1b":
        seq = b""
        while True:
            r, _, _ = select_wait(fd, 0.02)
            if not r:
                break
            nb = os.read(fd, 1)
            if not nb:
                break
            seq += nb
            if len(seq) >= 2 and (seq[-1:].isalpha() or seq[-1:] == b"~"):
                break
        return "\x1b" + seq.decode("latin-1")
    if b[0] < 0x80:
        return b.decode("latin-1")
    need = 4 if b[0] >> 3 == 0x1E else 3 if b[0] >> 4 == 0x0E else 2 if b[0] >> 5 == 0x06 else 1
    data = b
    while len(data) < need:
        r, _, _ = select_wait(fd, 0.05)
        if not r:
            break
        data += os.read(fd, 1)
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return ""


def _pending(fd, timeout):
    """timeout 内是否还有待读输入（用于区分回车 vs 粘贴换行）。"""
    try:
        r, _, _ = select_wait(fd, timeout)
        return bool(r)
    except Exception:
        return False


def _read_paste(fd):
    """读到 ESC[201~ 为止，保留换行。"""
    data = b""
    while True:
        r, _, _ = select_wait(fd, 0.3)
        if not r:
            break
        chunk = os.read(fd, 1)
        if not chunk:
            break
        data += chunk
        if data.endswith(b"\x1b[201~"):
            data = data[: -len(b"\x1b[201~")]
            break
    return data.decode("utf-8", "replace")


def select_wait(fd, timeout):
    import select
    return select.select([fd], [], [], timeout)
