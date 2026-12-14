"""Bottom-pinned TUI chrome for the REPL.

Idle layout (``view == "input"``)::

    │ 滚动区：对话 / 工具输出 / 思考过程，只往底部追加
    └─ 状态行 + 输入框（多行软换行，始终贴在终端底部）

Working layout (``view == "stream"``)：底部两行变成实时状态条
（转轮 + 当前动作 + 已用时 + ↑↓ token），输入框让位，输出仍在滚动区。

只在 stdout/stdin 都是 TTY 时启用；否则每次调用都退化成普通 ``print``，
管道与 ``--json`` 输出不受影响。纯标准库（termios / tty / select）。
"""
from __future__ import annotations

import os
import re
import signal
import shutil
import sys
import time
import unicodedata

from .render import C, c

HINT = "⏎ 发送 · ⇧⏎ 换行 · ^C 中断 · ^U 清行 · ↑↓ 历史"
_SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_PASTE_HOLD = 0.05   # 回车后若紧接着还有输入，判为粘贴内容里的换行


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
    # 状态行等纯文本用：先裁宽再补空格
    t = _clip(_ANSI.sub("", s), width)
    return t + " " * max(width - cell_width(t), 0)


def _wrap(line, limit):
    """把一行按显示宽度软换行（ANSI 序列整体带走）。"""
    if limit <= 0:
        return [line]
    out, cur, w, i = [], [], 0, 0
    while i < len(line):
        m = _ANSI.match(line, i)
        if m:
            cur.append(m.group(0))
            i = m.end()
            continue
        ch = line[i]
        cw = cell_width(ch)
        if w + cw > limit and w:
            out.append("".join(cur))
            cur, w = [], 0
        cur.append(ch)
        w += cw
        i += 1
    out.append("".join(cur))
    return out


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
        self.composer = composer        # () -> str | None：输入区上方的一行（提示/审批）
        self.keybinds = keybinds or []  # [(key, callback)]，例如 Ctrl-O
        self.rows = self.cols = 0
        self._split = 0                 # 已提交到屏幕的滚动区行数
        self._chunks = []               # 尚未换行的半行（流式 token）
        self._status_txt = ""
        self._view = "input"
        self._busy = ""
        self._busy_at = 0.0
        self._frame = 0
        self._up = self._down = 0
        self._resize_pending = False
        self._dirty_chrome = False
        self._input_rows = 1
        self._last_input = None      # (prompt, buf, cur)：有值时说明正在等待输入

    # ---------------------------------------------------------- lifecycle
    def attach(self):
        if not self.tty or self.active:
            return False
        try:
            self._out, self._err = sys.stdout, sys.stderr
            rows, cols = _size()
            self.rows, self.cols = rows, cols
            self._out.write("\033[?1049h\033[H\033[2J\033[?25l")
            self._out.flush()
        except Exception:
            return False
        self.active = True
        sys.stdout = _Writer(self._out, self, "out")
        sys.stderr = _Writer(self._err, self, "err")
        for sig, handler in ((signal.SIGTERM, self._die), (signal.SIGHUP, self._die)):
            try:
                signal.signal(sig, handler)
            except Exception:
                pass
        try:
            signal.signal(signal.SIGWINCH, lambda *a: setattr(self, "_resize_pending", True))
        except Exception:
            pass
        self._status_txt = self._compute_status()
        self.redraw()
        return True

    def _die(self, *a):
        self.detach()
        os._exit(143)

    def detach(self):
        if not self.active:
            return
        self.active = False
        try:
            self._out.write("\033[0m\033[H\033[2J\033[?1049l\033[?25h")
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
    def _top(self):
        """滚动区可用的行数（底部两行留给状态行/输入框）。"""
        rows, cols = _size()
        if (rows, cols) != (self.rows, self.cols):
            self._resize_pending = True
        self.rows, self.cols = rows, cols
        return max(rows - 3, 2)      # 底部留两行框架 + 一行未换行的半行

    def _resize(self):
        self._resize_pending = False
        self._status_last = None
        self.rows, self.cols = _size()
        self._drawn_rows = 0
        self._out.write("\033[H\033[2J")
        self.redraw()

    # ------------------------------------------------------------ drawing
    def _move(self, row, col=1):
        self._out.write(f"\033[{row};{col}H")

    def _line(self, row, text, clear=True):
        """在 row 行写一行带 ANSI 的文本；clear 时先清到行尾。"""
        self._move(row, 1)
        self._out.write("\033[0m")
        self._out.write(_clip(text, self.cols))
        if clear:
            self._out.write("\033[0m\033[K")

    def _blank(self, row):
        self._move(row, 1)
        self._out.write("\033[0m\033[K")

    def redraw(self):
        """整屏重绘：从屏幕本身无法恢复历史，只重画底部两行并让光标归位。"""
        if not self.active:
            return
        rows = self.rows
        for r in range(max(rows - 2, 1), rows + 1):
            self._blank(r)
        self._chrome()
        self._out.flush()

    def _chrome(self):
        """画底部（输入态：状态行 + 输入框；流式态：状态行 + 状态条）。"""
        if self._view == "input":
            self._status_row(self.rows - 1)
            self._blank(self.rows)
            if self._last_input is not None:
                prompt, buf, cur = self._last_input
                self._draw_input(prompt, list(buf), cur)
        else:
            self._bar()

    def _status_row(self, row, force=False):
        extra = None
        if callable(self.composer):
            try:
                extra = self.composer()
            except Exception:
                extra = None
        left = extra or self._status_txt
        room = self.cols - 1 - (cell_width(HINT) + 2)
        left = " " + _fit(left, max(room, 10))
        pad = max(self.cols - cell_width(left) - cell_width(" " + HINT), 0)
        text = c(left, C.YELLOW if extra else C.GRAY) + " " * pad + c(" " + HINT, C.GRAY)
        if not force and (row, text) == getattr(self, "_status_last", None):
            return
        self._status_last = (row, text)
        self._line(row, text)

    def _bar(self):
        rows = self.rows
        self._status_row(rows - 1, force=self._status_last is None)
        self._frame += 1
        label = self._busy
        if label and time.time() - self._busy_at >= 1:
            label += f"  {time.time() - self._busy_at:.0f}s"
        lead = " " + c(_SPIN[self._frame % len(_SPIN)] + " " + label, C.CYAN) if label else " "
        tail = ""
        if self._up or self._down:
            tail = c(f"  ↑{_fmt_tokens(self._up)} ↓{_fmt_tokens(self._down)}", C.GRAY)
        room = max(self.cols - 2 - _ansi_width(tail), 8)
        self._line(rows, _clip(lead, max(room, 0)) + tail)

    # -------------------------------------------------------- scroll area
    def write(self, s):
        s = str(s)
        if not s:
            return
        if not self.active:
            sys.stdout.write(s)
            sys.stdout.flush()
            return
        if self._view == "input":
            self._enter_stream()
        parts = s.split("\n")
        for i, part in enumerate(parts):
            if part:
                self._chunks.append(part)
            if i < len(parts) - 1:
                self._commit_line()
        self._paint_partial()

    def _commit_line(self):
        text = "".join(self._chunks)
        self._dirty_chrome = False
        self._chunks = []
        text = text.replace("\r", "").replace("\x00", "")
        line = text
        top = self._top()
        if self._split >= top:
            self._scroll()
        for seg in _wrap(line, max(self.cols - 2, 8)):
            if self._split >= top:
                self._scroll()
            self._split += 1
            self._line(self._split, " " + seg)
        self._chrome()
        self._bottom()

    def set_partial(self, text):
        """替换当前未换行的半行（流式渲染用；text 可含 ANSI）。"""
        if not self.active:
            sys.stdout.write(text)
            return
        if self._view == "input":
            self._enter_stream()
        self._chunks = [str(text)]
        self._paint_partial()

    def reset_partial(self):
        self._chunks = []

    def _paint_partial(self):
        """画出尚未换行的半行（流式 token）；滚过屏时重画底部。"""
        if self._resize_pending:
            self._resize()
        if self._split >= self._top():
            self._scroll()
        self._line(self._split + 1, " " + "".join(self._chunks))
        self._chrome()
        self._bottom()

    def _bottom(self):
        """刷新输出（流式 token 逐块可见）。"""
        try:
            self._out.flush()
        except Exception:
            pass

    def _scroll(self):
        """整屏上滚一行：把光标放到最后一行换行，最通用（不依赖 CSI S）。"""
        top = self._top()
        self._move(self.rows, 1)
        self._out.write("\n")
        self._split = max(self._split - 1, 0)
        self._status_last = None
        # 滚动会把旧的底部框架顶上去，先擦掉再重画
        for r in range(top + 1, self.rows + 1):
            self._blank(r)
        self._dirty_chrome = True

    def _enter_stream(self):
        self._view = "stream"
        self._chrome()
        self._bottom()

    def _leave_stream(self):
        self._view = "input"
        self._status_txt = self._compute_status()
        self._chrome()
        self._bottom()

    # ------------------------------------------------------- stream hooks
    def begin_stream(self, label="思考中…"):
        if not self.active:
            return
        self._busy, self._busy_at = label, time.time()
        self._up = self._down = 0
        self._enter_stream()

    def busy(self, label):
        self._busy = label
        self._busy_at = time.time()

    def tokens(self, up=None, down=None):
        if up is not None:
            self._up = up
        if down is not None:
            self._down = down

    def refresh_status(self):
        if not self.active:
            return
        self._status_txt = self._compute_status()
        if self._view == "input":
            self._chrome()

    def end_stream(self, status=None):
        if not self.active:
            return
        if self._chunks:
            self._commit_line()
        if self._split >= self._top():
            self._scroll()
        self._split += 1     # 回答后留一个空行
        self._blank(self._split)
        self._busy = ""
        self._up = self._down = 0
        if status:
            self._status_txt = status
        else:
            self._status_txt = self._compute_status()
        self._leave_stream()

    def set_status(self, text):
        self._status_txt = text

    def clear_busy(self):
        """Spinner 退出：清空状态条上的动作文字，回到常态。"""
        if not self.active:
            return
        self._busy = ""
        self._status_txt = self._compute_status()
        self._chrome()
        self._bottom()

    def _compute_status(self):
        try:
            return self.status() if callable(self.status) else ""
        except Exception:
            return ""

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
            if self._view != "input":
                self._leave_stream()
            self._last_input = (prompt, list(buf), cur)
            need_draw = True
            while True:
                if self._resize_pending:
                    self._resize()
                    need_draw = True
                if need_draw:
                    self._last_input = (prompt, list(buf), cur)
                    self._draw_input(prompt, buf, cur)
                    need_draw = False
                key = _read_key(0.25)
                if key is None:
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
                    self._clear_input(prompt)
                    if text.strip():
                        hist.append(text)
                    return text
                if key == "\x03":                     # Ctrl-C
                    if buf:
                        buf, cur = [], 0
                        continue
                    self._clear_input(prompt)
                    raise KeyboardInterrupt
                if key == "\x04":                     # Ctrl-D
                    if not buf:
                        self._clear_input(prompt)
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
                elif key in ("\x0c",):                # Ctrl-L
                    self._resize()
                elif key.startswith("\x1b"):
                    for k, fn in self.keybinds:
                        if key == k:
                            self._clear_input(prompt)
                            fn()
                            break
                elif key >= " ":
                    buf.insert(cur, key)
                    cur += 1
        finally:
            self._out.write("\033[?2004l")
            if saved is not None:
                try:
                    termios.tcsetattr(fd, termios.TCSADRAIN, saved)
                except Exception:
                    pass

    def _draw_input(self, prompt, buf, cur):
        rows, cols = self.rows, self.cols
        pw = cell_width(prompt)
        avail = max(cols - pw - 1, 8)
        text = "".join(buf)
        # 软换行 + 光标坐标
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
        shown = min(len(lines), rows)
        crow = min(crow, shown - 1)
        available = rows - 1                    # 顶部留一行状态/提示
        offset = max(crow - available, 0)
        self._input_rows = shown
        base = max(rows - shown + 1, 1)           # 输入框第一行；最后一行正好贴在终端底部
        if base > 1:
            self._status_row(base - 1)
        for r in range(base + shown, rows + 1):
            self._blank(r)
        for i in range(offset, shown):
            row = base + (i - offset)
            txt = lines[i]
            if i == 0:
                self._line(row, c(prompt, C.CYAN, C.BOLD) + txt)
            else:
                self._line(row, c(" " * pw, C.CYAN) + txt)
        self._move(base + (crow - offset), min(ccol + 1, cols))
        sys.stdout.flush()

    def _clear_input(self, prompt):
        self._last_input = None
        rows = self.rows
        first = max(rows - self._input_rows, 1)   # 连同上方的状态行一起清掉
        for r in range(first, rows + 1):
            self._blank(r)
        self._input_rows = 1
        self._last_input = None      # (prompt, buf, cur)：有值时说明正在等待输入
        self._move(rows, 1)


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
        return "\x1b" + seq[1:].decode("latin-1")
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


_ANSI_RE = __import__("re").compile(r"\033\[[0-9;?]*[A-Za-z]")


def _ansi_width(s):
    return cell_width(_ANSI_RE.sub("", s))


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
