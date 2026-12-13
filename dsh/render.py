"""Terminal presentation: ANSI styles, light markdown, tables, spinners."""
from __future__ import annotations

import os
import shutil
import sys
import threading
import time

_tty = sys.stdout.isatty()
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
    """Minimal markdown -> terminal: headings, bold, code, lists, rules, tables."""
    out = []
    in_code = False
    for raw in (text or "").splitlines():
        line = raw
        if line.strip().startswith("```"):
            if in_code:
                in_code = False
                continue
            in_code = True
            lang = line.strip()[3:].strip()
            if lang:
                out.append(c(f"{indent}┌─ {lang}", C.GRAY))
            continue
        if in_code:
            out.append(c(f"{indent}│ {line}", C.CYAN))
            continue
        stripped = line.lstrip()
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            title = stripped[level:].strip()
            out.append("")
            out.append(c(indent + title, C.BOLD, C.CYAN if level <= 2 else C.BOLD))
            continue
        if stripped.strip() in ("---", "***", "___"):
            out.append(c(indent + "─" * min(width() - 2, 48), C.GRAY))
            continue
        if stripped.startswith(("- ", "* ", "+ ")):
            out.append(f"{indent}  • " + inline(stripped[2:]))
            continue
        if len(stripped) > 2 and stripped[0].isdigit() and stripped[1:3] in (". ", ") "):
            out.append(f"{indent}  " + inline(stripped))
            continue
        if stripped.startswith(">"):
            out.append(c(f"{indent}│ " + stripped[1:].strip(), C.GRAY, C.ITAL))
            continue
        out.append(indent + inline(line))
    return "\n".join(out)


def inline(s):
    if not USE_COLOR:
        return s
    import re
    s = re.sub(r"`([^`]+)`", lambda m: c(m.group(1), C.CYAN), s)
    s = re.sub(r"\*\*([^*]+)\*\*", lambda m: c(m.group(1), C.BOLD), s)
    s = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", lambda m: c(m.group(1), C.ITAL), s)
    s = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)",
               lambda m: c(m.group(1), C.UNDER, C.BLUE) + c(" <" + m.group(2) + ">", C.GRAY), s)
    return s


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
