"""mdterm 渲染单元测试：结构 + 颜色 + 流式分块。"""
import os
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dsh import mdterm  # noqa: E402

SAMPLE = """# 标题一
## 标题二
### 标题三

普通段落 **粗体** *斜体* ~~删除~~ `code` 和 [链接](https://example.com)。

- 第一项
  - 嵌套 **项**
- [x] 已完成
- [ ] 未完成

1. 有序一
2. 有序二

> 引用一句话

```python
def f(x):
    return x * 2
```

| 名称 | 值 |
|------|----|
| 甲 | 123 |
| 乙 | 456 |

---
"""


def plain(s):
    return mdterm.ANSI_RE.sub("", s)


OK = True


def check(cond, msg):
    global OK
    if not cond:
        print("FAIL:", msg)
        OK = False


os.environ.pop("NO_COLOR", None)

# 1) 无色结构
mdterm.set_color(False)
out = plain(mdterm.render(SAMPLE, width=70))
check("▌ 标题一" in out, "h1")
check("▌ 标题二" in out, "h2")
check("• 第一项" in out, "bullet")
check("  • 嵌套 项" in out, "nested bullet")
check("☑ 已完成" in out and "☐ 未完成" in out, "task list")
check("1. 有序一" in out, "ordered list")
check("│ 引用一句话" in out, "quote")
check("┌─ python ──" in out and "│ def f(x):" in out and "└──────" in out, "code fence")
check("┌" in out and "┬" in out and "│ 名称" in out and "│ 甲" in out, "table box")
check("─" * 10 in out, "hr")
check("**" not in out, "bold markers consumed")
check("code" in out and "粗体" in out and "斜体" in out, "inline text kept")

# 2) 带色
mdterm.set_color(True)
colored = mdterm.render(SAMPLE, width=70)
check("\033[1m" in colored and "\033[94m" in colored, "heading color")
check("\033[96m" in colored, "code color")
check("\033[9m" in colored, "strike")
check("\033[4m" in colored, "link underline")
check("\033[0m" in colored, "reset")
for line in colored.splitlines():
    if "│ " in plain(line) and "名称" in plain(line):
        check(line.endswith("\033[0m"), "table row reset")

# 3) 流式分块与整块结果一致
lines1, parts1 = [], []
md1 = mdterm.MdStream(lines1.append, parts1.append, width=70)
for ch in SAMPLE:                       # 逐字符喂
    md1.feed(ch)
md1.flush()
whole = mdterm.render(SAMPLE, width=70).splitlines()
check(lines1 == whole, "stream char-by-char == render()")

lines2 = []
md2 = mdterm.MdStream(lines2.append, None, width=70)
md2.feed(SAMPLE)
md2.flush()
check(lines2 == whole, "stream single chunk == render()")

# 4) 半行预览
parts = []
md3 = mdterm.MdStream(lambda s: None, parts.append, width=70)
md3.feed("这是 **粗")
check("粗" in plain(parts[-1]), "partial keeps text")
md3.feed("体** 结束\n")
check("**" not in plain(parts[-1]), "partial closed bold consumed")

# 5) 宽字符对齐：表格每行显示宽度一致
mdterm.set_color(False)
tbl = [l for l in plain(mdterm.render("| 中文 | b |\n|---|---|\n| 甲 | 123 |\n")).splitlines() if l]


def w(s):
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in s)


check(len({w(l) for l in tbl}) == 1, "table width aligned: %r" % [w(l) for l in tbl])

print("RESULT:", "PASS" if OK else "FAIL")
sys.exit(0 if OK else 1)
