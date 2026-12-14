"""Terminal presentation: ANSI styles, light markdown, tables, spinners."""
from __future__ import annotations

import os
import shutil
import sys
import threading
import time

_tty = sys.stdout.isatty()
# NO_COLOR 是通用约定，但 Minis 这类环境会默认注入 NO_COLOR=1。
# DSH_COLOR 优先级更高：1/on 强制上色（盖过 NO_COLOR），0/off 彻底关闭，不设则看 NO_COLOR。
_DSH_COLOR = (os.environ.get("DSH_COLOR") or "").strip().lower()
if _DSH_COLOR in ("0", "off", "false", "no"):
    USE_COLOR = False
elif _DSH_COLOR in ("1", "on", "true", "yes", "force"):
    USE_COLOR = _tty
else:
    USE_COLOR = _tty and os.environ.get("NO_COLOR") is None


class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    ITAL = "\033[3m"
    UNDER = "\033[4m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    GRAY = "\033[90m"


def c(text, *styles):
    if not USE_COLOR or not styles:
        return text
    return "".join(styles) + text + C.RESET


def width():
    try:
        return shutil.get_terminal_size((80, 24)).columns
    except Exception:
        return 80


def rule(char="─"):
    return c(char * width(), C.GRAY)


def banner(version, model, effort, thinking, workspace):
    line1 = c(" DeepSeek Harness CLI ", C.BOLD, C.CYAN) + c(f"v{version}", C.GRAY)
    state = f"{model} · effort={effort}" if thinking else f"{model} · 非思考"
    line2 = c(f" {state} · cwd={workspace}", C.GRAY)
    print()
    print(line1)
    print(line2)
    print(rule())
    print(c(" 输入 /help 查看命令，/exit 退出。Ctrl-C 中断当前输出。", C.GRAY))
    print()


def print_usage_line(usage, model=None):
    if not usage:
        return
    from .usage import fmt_usage
    print(c("  " + fmt_usage(usage, model), C.GRAY))


def print_error(msg):
    print(c("✗ " + msg, C.RED), file=sys.stderr)


def print_ok(msg):
    print(c("✓ " + msg, C.GREEN))


def print_meta(msg):
    print(c(msg, C.GRAY))


# -- markdown-ish rendering ------------------------------------------------
def md(text, indent=""):
    """Markdown → ANSI（标题 / 粗体 / 代码块 / 列表 / 表格 / 引用 …）。"""
    from . import mdterm
    mdterm.set_color(USE_COLOR)
    body = mdterm.render(text or "", width=width())
    if indent:
        body = "\n".join(indent + line for line in body.splitlines())
    return body


def inline(s):
    from . import mdterm
    mdterm.set_color(USE_COLOR)
    return mdterm.inline(s)


def render_md(text):
    body = md(text)
    if _tty:
        print(body)
    else:
        print(text or "")


def table(rows, headers, max_col=None, right_align=()):
    if not rows:
        print(c("（无数据）", C.GRAY))
        return
    cols = len(headers)
    data = [[str(r[i] if i < len(r) else "") for i in range(cols)] for r in rows]
    w = [len(headers[i]) for i in range(cols)]
    for r in data:
        for i in range(cols):
            cell_len = _wlen(r[i])
            if cell_len > (max_col or 60):
                r[i] = _clip(r[i], max_col or 60)
                cell_len = _wlen(r[i])
            w[i] = max(w[i], cell_len)
    head = "  ".join(_pad(headers[i], w[i], i in right_align) for i in range(cols))
    print(c(head, C.BOLD))
    print(c("  ".join("─" * w[i] for i in range(cols)), C.GRAY))
    for r in data:
        print("  ".join(_pad(r[i], w[i], i in right_align) for i in range(cols)))


def _wlen(s):
    n = 0
    for ch in s:
        n += 2 if ord(ch) > 0x2E80 else 1
    return n


def _pad(s, w, right=False):
    pad = " " * max(w - _wlen(s), 0)
    return pad + s if right else s + pad


def _clip(s, n):
    return s if len(s) <= n else s[: n - 1] + "…"


# -- bottom chrome binding -------------------------------------------------
_screen = None


def bind_screen(screen):
    """REPL 启动底部界面后注册 Screen，让状态行/转轮共享同一份界面。"""
    global _screen
    _screen = screen
    return screen


def set_status(text):
    """更新常驻状态行（模型 · effort · 工具 · 工作区）。"""
    if _screen is not None and _screen.active:
        _screen.set_status(text)


class Spinner:
    """Waiting indicator on a TTY; silent otherwise, so pipes stay clean.

    绑定了底部界面时，转轮直接画在常驻状态条里，不再往 stdout 刷 \\r 帧。
    """

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, label="等待响应"):
        self.label = label
        self._stop = threading.Event()
        self._t = None
        self._bar = False

    def __enter__(self):
        if _screen is not None and _screen.active:
            self._bar = True
            _screen.busy(self.label)
            return self
        if not _tty:
            return self
        self._t = threading.Thread(target=self._spin, daemon=True)
        self._t.start()
        return self

    def _spin(self):
        i = 0
        while not self._stop.is_set():
            frame = self.FRAMES[i % len(self.FRAMES)]
            sys.stderr.write(f"\r{c(frame + ' ' + self.label, C.GRAY)}")
            sys.stderr.flush()
            i += 1
            time.sleep(0.08)

    def __exit__(self, *a):
        if self._bar:
            if _screen is not None and _screen.active:
                _screen.clear_busy()
            return False
        self._stop.set()
        if self._t:
            self._t.join(timeout=0.3)
            sys.stderr.write("\r" + " " * (len(self.label) + 4) + "\r")
            sys.stderr.flush()
        return False
