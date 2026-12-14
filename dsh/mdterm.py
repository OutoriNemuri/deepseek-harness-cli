"""Markdown → 终端 ANSI。纯标准库，可增量（流式）渲染。

不追求 CommonMark 全覆盖，但把模型最常用的写法都映射成颜色/字重：

  # 标题          加粗 + 亮蓝（h1 带下划线、h2 青色）
  **粗体** *斜体*  ~~删除线~~  `行内代码`
  ```lang         代码块（左侧竖线 + 亮青，语言名标题）
  - / 1.          列表（圆点/序号着色，支持 [ ] / [x] 任务项）
  > 引用          灰色斜体，左侧竖线
  | 表格 |       带边框的表格（等宽对齐，支持中文宽字符）
  ---             分隔线
  [文字](url)     下划线蓝色 + 灰色 <url>

流式用法（REPL）：每收到一段文本 ``feed()``，行内增量走 ``on_partial``，
换行时整行渲染走 ``on_line``；一次性渲染用 ``render(text)``。
"""
from __future__ import annotations

import os
import re
import unicodedata

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
ITAL = "\033[3m"
UNDER = "\033[4m"
STRIKE = "\033[9m"

BLUE = "\033[94m"        # 亮蓝：标题、链接
CYAN = "\033[96m"        # 亮青：行内代码、代码块
GREEN = "\033[92m"
YELLOW = "\033[93m"
MAGENTA = "\033[95m"
GRAY = "\033[90m"
WHITE = "\033[97m"

ANSI_RE = re.compile(r"\033\[[0-9;?]*[A-Za-z]")
_NO_COLOR = bool(os.environ.get("NO_COLOR"))


def set_color(enabled=True):
    """由 render.USE_COLOR 统一控制（NO_COLOR=1 / 非 TTY 时关掉）。"""
    global _NO_COLOR
    _NO_COLOR = not enabled


def visible_width(s):
    """含 ANSI 转义时的显示宽度。"""
    return cell_width(ANSI_RE.sub("", s))


def cell_width(s):
    n = 0
    for ch in s:
        if unicodedata.combining(ch) or ch in "\u200b\u200c\u200d\ufe0f":
            continue
        n += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return n


def _paint(text, *codes):
    if _NO_COLOR or not codes or not text:
        return text
    return "".join(codes) + text + RESET


# --------------------------------------------------------------- inline
_INLINE = re.compile(
    r"(?P<code>`+)(?P<code_body>.+?)(?P=code)"
    r"|\*\*(?P<bold>.+?)\*\*"
    r"|__(?P<bold2>.+?)__"
    r"|~~(?P<strike>.+?)~~"
    r"|(?<![\w*])\*(?P<ital>[^*\n]+?)\*(?![\w*])"
    r"|\[(?P<link_text>[^\]\n]*)\]\((?P<link_url>[^)\s]+)\)"
    r"|<(?P<auto>https?://[^>\s]+)>"
)


def inline(s, extra=""):
    """行内 Markdown → ANSI（递归处理嵌套的粗体/斜体）。"""
    if not s:
        return s
    out, pos = [], 0
    for m in _INLINE.finditer(s):
        if m.start() > pos:
            out.append(_paint(s[pos:m.start()], extra) if extra else s[pos:m.start()])
        if m.group("code") is not None:
            out.append(_paint(m.group("code_body").strip(), CYAN, extra))
        elif m.group("bold") is not None:
            out.append(inline(m.group("bold"), extra + BOLD))
        elif m.group("bold2") is not None:
            out.append(inline(m.group("bold2"), extra + BOLD))
        elif m.group("strike") is not None:
            out.append(inline(m.group("strike"), extra + STRIKE))
        elif m.group("ital") is not None:
            out.append(inline(m.group("ital"), extra + ITAL))
        elif m.group("link_text") is not None:
            label = inline(m.group("link_text"), extra + UNDER + BLUE)
            url = m.group("link_url")
            if label == url:
                out.append(_paint(label, extra + UNDER + BLUE))
            else:
                out.append(label + _paint(" <" + url + ">", GRAY))
        elif m.group("auto") is not None:
            out.append(_paint(m.group("auto"), UNDER + BLUE))
        else:  # pragma: no cover - regex 分支穷举
            out.append(m.group(0))
        pos = m.end()
    if pos < len(s):
        tail = s[pos:]
        out.append(_paint(tail, extra) if extra else tail)
    return "".join(out)


# ---------------------------------------------------------------- blocks
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_HR = re.compile(r"^\s{0,3}([-*_])(?:\s*\1){2,}\s*$")
_BULLET = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_NUMBER = re.compile(r"^(\s*)(\d{1,3})([.)])\s+(.*)$")
_QUOTE = re.compile(r"^\s{0,3}>\s?(.*)$")
_FENCE = re.compile(r"^\s*(```+|~~~+)\s*([\w+#.-]*)\s*$")
_TASK = re.compile(r"^\[([ xX])\]\s+(.*)$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _split_row(line):
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


class MdStream:
    """增量 Markdown 渲染器。

    on_line(str)     —— 一行渲染结果（不含换行符）
    on_partial(str)  —— 当前未换行半行的渲染结果（可反复调用，替换上一次）
    """

    def __init__(self, on_line, on_partial=None, width=80):
        self.on_line = on_line
        self.on_partial = on_partial
        self.width = width
        self._buf = ""
        self._fence = None          # (marker, lang)
        self._table = []            # 缓冲中的表格行
        self._table_has_sep = False

    # -- streaming ---------------------------------------------------------
    def feed(self, chunk):
        self._buf += chunk
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._handle_line(line.rstrip("\r"))
        if self.on_partial is not None:
            partial = self._buf
            if self._fence:
                self.on_partial(_paint("│ " + partial, CYAN))
            else:
                self.on_partial(inline(partial))

    def flush(self):
        """文本结束：吐出残留半行与缓冲的表格。"""
        self._flush_table()
        if self._buf:
            rest, self._buf = self._buf, ""
            self._handle_line(rest)
        if self._fence:
            self.on_line(_paint("└" + "─" * 6, GRAY))
            self._fence = None

    # -- internals ---------------------------------------------------------
    def _emit(self, line=""):
        self.on_line(line)

    def _emit_code(self, line):
        self._emit(_paint("│ ", GRAY) + _paint(line, CYAN))

    def _handle_line(self, line):
        if self._fence:
            m = _FENCE.match(line)
            if m and m.group(1)[0] == self._fence[0][0] \
                    and len(m.group(1)) >= len(self._fence[0]):
                self._fence = None
                self._emit(_paint("└" + "─" * 6, GRAY))
            else:
                self._emit_code(line)
            return
        self._emit_block(line)

    def _flush_table(self):
        if not self._table:
            return
        rows, self._table = self._table, []
        self._table_has_sep = False
        for out in render_table(rows):
            self._emit(out)

    def _emit_block(self, line):
        # 表格行进入缓冲（分隔行只有已经在表格里时才认）
        if line.lstrip().startswith("|") or (self._table and _TABLE_SEP.match(line)):
            self._table.append(line)
            return
        self._flush_table()

        m = _FENCE.match(line)
        if m:
            marker, lang = m.group(1), m.group(2)
            self._fence = (marker, lang)
            label = f" {lang} " if lang else " code "
            self._emit(_paint("┌─" + label + "─" * 2, GRAY, BOLD))
            return

        m = _HEADING.match(line)
        if m:
            level = len(m.group(1))
            text = inline(m.group(2))
            if level == 1:
                self._emit("")
                self._emit(_paint("▌ ", CYAN) + _paint(text, BOLD, BLUE, UNDER))
            elif level == 2:
                self._emit(_paint("▌ ", CYAN) + _paint(text, BOLD, BLUE))
            else:
                self._emit(_paint("▌ ", GRAY) + _paint(text, BOLD, CYAN))
            return

        if _HR.match(line):
            self._emit(_paint("─" * min(self.width - 2, 48), GRAY))
            return

        m = _QUOTE.match(line)
        if m:
            self._emit(_paint("│ ", YELLOW) + _paint(inline(m.group(1)), GRAY, ITAL))
            return

        m = _BULLET.match(line)
        if m:
            indent = len(m.group(1).replace("\t", "  "))
            body = m.group(2)
            tm = _TASK.match(body)
            if tm:
                box = _paint("☑ ", GREEN) if tm.group(1).lower() == "x" else _paint("☐ ", YELLOW)
                self._emit(" " * indent + box + inline(tm.group(2)))
            else:
                self._emit(" " * indent + _paint("• ", CYAN) + inline(body))
            return

        m = _NUMBER.match(line)
        if m:
            indent = len(m.group(1).replace("\t", "  "))
            self._emit(" " * indent + _paint(m.group(2) + m.group(3) + " ", CYAN)
                       + inline(m.group(4)))
            return

        # 普通段落
        self._emit(inline(line))


def render_table(rows):
    """把 `| a | b |` 行渲染成带边框的表格。"""
    if not rows:
        return []
    parsed, seps = [], []
    for i, raw in enumerate(rows):
        if _TABLE_SEP.match(raw):
            seps.append(i)
            continue
        parsed.append(_split_row(raw))
    if not parsed:
        return []
    cols = max(len(r) for r in parsed)
    parsed = [r + [""] * (cols - len(r)) for r in parsed]
    header = bool(seps) and seps[0] == 1 and len(parsed) > 1
    cells = [[inline(c) for c in r] for r in parsed]
    widths = [max(cell_width(r[c]) for r in cells) for c in range(cols)]
    widths = [min(w, max(6, 24)) for w in widths]

    def border(l, mid, r):
        return _paint(l + mid.join("─" * (w + 2) for w in widths) + r, GRAY)

    def clip_cell(s, w):
        out, acc, i = [], 0, 0
        while i < len(s):
            m = ANSI_RE.match(s, i)
            if m:
                out.append(m.group(0))
                i = m.end()
                continue
            cw = cell_width(s[i])
            if acc + cw > w:
                break
            out.append(s[i])
            acc += cw
            i += 1
        return "".join(out) + " " * max(w - acc, 0) + RESET

    out = [border("┌", "┬", "┐")]
    for idx, row in enumerate(cells):
        parts = []
        for i, c in enumerate(row):
            body = clip_cell(c, widths[i])
            parts.append(" " + (body if idx or not header else _paint(body, BOLD)) + " ")
        out.append(_paint("│", GRAY) + _paint("│", GRAY).join(parts) + _paint("│", GRAY))
        if header and idx == 0:
            out.append(border("├", "┼", "┤"))
    out.append(border("└", "┴", "┘"))
    return out


def render(text, width=80):
    """一次性把 Markdown 文本渲染成 ANSI 字符串。"""
    lines = []

    def on_line(s):
        lines.append(s)

    def on_partial(s):
        pass

    md = MdStream(on_line, on_partial, width=width)
    md.feed(text or "")
    md.flush()
    return "\n".join(lines)
