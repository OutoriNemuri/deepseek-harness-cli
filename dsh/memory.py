"""Memory directory: GLOBAL.md + YYYY-MM-DD.md daily logs (plain Markdown).

Location precedence:
  1. $DSH_MEMORY_DIR
  2. config.json -> memory_dir
  3. ~/.config/dsh/memory

Layout mirrors Minis' /var/minis/memory so the same folder can be shared
(symlink) between both tools:
  GLOBAL.md        长期约定/偏好，每轮都注入 system
  YYYY-MM-DD.md    每日日志，追加写入（memory_write 工具 / 手动编辑）
"""
from __future__ import annotations

import os

from .usage import beijing_now

DEFAULT_DIR = "~/.config/dsh/memory"
DEFAULT_LIMITS = (6000, 4000)      # GLOBAL.md / 今日日志 注入上限（字符）
ON = ("1", "on", "true", "yes")


def memory_dir(cfg=None, override=None):
    if override:
        return os.path.abspath(os.path.expanduser(override))
    env = os.environ.get("DSH_MEMORY_DIR")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    if cfg and cfg.get("memory_dir"):
        return os.path.abspath(os.path.expanduser(cfg["memory_dir"]))
    return os.path.expanduser(DEFAULT_DIR)


def enabled(cfg=None, args=None):
    if args is not None and getattr(args, "no_memory", False):
        return False
    env = (os.environ.get("DSH_MEMORY") or "").strip().lower()
    if env in ("0", "off", "false", "no"):
        return False
    if cfg and cfg.get("memory") is False:
        return False
    return True


def today_str():
    return beijing_now().strftime("%Y-%m-%d")


def _read(path, limit=0):
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read().strip()
    except OSError:
        return ""
    if limit and len(text) > limit:
        text = text[:limit].rstrip() + f"\n…（已截断，全文见 {path}）"
    return text


def build_block(cfg=None, today=True, limits=None, override=None):
    """注入 system 的「记忆」段落；目录为空/不存在时返回空串。"""
    d = memory_dir(cfg, override)
    lim_g, lim_d = limits or DEFAULT_LIMITS
    parts = []
    g = _read(os.path.join(d, "GLOBAL.md"), lim_g)
    if g:
        parts.append("### 长期记忆（GLOBAL.md）\n" + g)
    if today:
        day = today_str()
        t = _read(os.path.join(d, day + ".md"), lim_d)
        if t:
            parts.append(f"### 今日日志（{day}.md）\n" + t)
    if not parts:
        return ""
    return ("## 记忆\n" + "\n\n".join(parts)
            + f"\n\n（记忆目录：{d}；用 memory_write 追加今日日志，memory_get 检索旧记录）")


def write(content, title=None, cfg=None, override=None):
    """把一条记录追加到今日日志，返回 (path, 写入字符数)。"""
    content = (content or "").strip()
    if not content:
        raise ValueError("记忆内容不能为空")
    d = memory_dir(cfg, override)
    os.makedirs(d, exist_ok=True)
    day = today_str()
    path = os.path.join(d, day + ".md")
    now = beijing_now()
    head = (title or content.splitlines()[0][:40] or "记录").strip()
    # 标题去掉换行与 # 前缀噪音
    head = head.replace("\n", " ").lstrip("# ").strip() or "记录"
    entry = (f"\n<!-- {now:%Y-%m-%d %H:%M:%S} -->\n"
             f"## {head}\n\n{content}\n")
    with open(path, "a", encoding="utf-8") as f:
        f.write(entry)
    return path, len(content)


def list_files(cfg=None, override=None):
    d = memory_dir(cfg, override)
    try:
        names = sorted(n for n in os.listdir(d) if n.endswith(".md"))
    except OSError:
        return []
    return names


def search(query, limit=20, cfg=None, override=None):
    """在所有记忆文件里做大小写不敏感的子串检索。

    query 可以是用空白分隔的多个词（AND）。返回 [(file, lineno, line, 上下文)]。
    """
    terms = [t.lower() for t in (query or "").split() if t.strip()]
    if not terms:
        raise ValueError("检索词不能为空")
    d = memory_dir(cfg, override)
    hits = []
    for name in list_files(cfg, override):
        path = os.path.join(d, name)
        try:
            with open(path, encoding="utf-8") as f:
                lines = f.read().splitlines()
        except OSError:
            continue
        for i, line in enumerate(lines):
            low = line.lower()
            if all(t in low for t in terms):
                ctx = lines[max(i - 1, 0): min(i + 2, len(lines))]
                hits.append((name, i + 1, line, "\n".join(ctx)))
                if len(hits) >= limit:
                    return hits
    return hits


def format_hits(hits):
    if not hits:
        return "（没有匹配的记忆）"
    out = []
    for name, lineno, line, ctx in hits:
        out.append(f"{name}:{lineno}: {line.strip()}")
    return f"共 {len(hits)} 条命中：\n" + "\n".join(out)


def status(cfg=None, override=None):
    d = memory_dir(cfg, override)
    files = list_files(cfg, override)
    g = os.path.join(d, "GLOBAL.md")
    g_size = os.path.getsize(g) if os.path.exists(g) else 0
    day = today_str() + ".md"
    day_size = os.path.getsize(os.path.join(d, day)) if day in files else 0
    return {"dir": d, "files": files, "global_size": g_size,
            "today": day, "today_size": day_size}
