"""Skills directory: SKILL.md bundles, compatible with Minis' skill layout.

  ~/.config/dsh/skills/<name>/SKILL.md      （可用 $DSH_SKILLS_DIR 或 config.skills_dir 覆盖）
  <workspace>/.dsh/skills/<name>/SKILL.md   （项目级，默认也扫描，存在才生效）

SKILL.md 开头是 frontmatter（name / description），正文是指令。
启动时只把「名称 + 一句话描述」的索引塞进 system；模型用 load_skill(name)
读取完整正文后再照做，和 Minis 的渐进披露一致。
"""
from __future__ import annotations

import os
import re

DEFAULT_DIR = "~/.config/dsh/skills"
MAX_DESC = 140


def enabled(cfg=None, args=None):
    if args is not None and getattr(args, "no_skills", False):
        return False
    env = (os.environ.get("DSH_SKILLS") or "").strip().lower()
    if env in ("0", "off", "false", "no"):
        return False
    if cfg and cfg.get("skills") is False:
        return False
    return True


def skill_dirs(cfg=None, workspace=None):
    dirs = []
    env = os.environ.get("DSH_SKILLS_DIR")
    if env:
        dirs.append(os.path.abspath(os.path.expanduser(env)))
    elif cfg and cfg.get("skills_dir"):
        dirs.append(os.path.abspath(os.path.expanduser(cfg["skills_dir"])))
    else:
        dirs.append(os.path.expanduser(DEFAULT_DIR))
    if workspace:
        p = os.path.join(workspace, ".dsh", "skills")
        if os.path.isdir(p):
            dirs.append(os.path.abspath(p))
    out = []
    for d in dirs:
        if d not in out and os.path.isdir(d):
            out.append(d)
    return out


def _split_frontmatter(text):
    """返回 (meta_dict, body)。只认简单 `key: value` 行，不依赖 YAML 库。"""
    if not text.startswith("---"):
        return {}, text
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?", text, re.S)
    if not m:
        return {}, text
    meta = {}
    key = None
    for line in m.group(1).splitlines():
        if ":" in line and not line.startswith((" ", "\t")):
            k, v = line.split(":", 1)
            key = k.strip()
            meta[key] = v.strip().strip('"').strip("'")
        elif key and line.strip():
            # 续行（多行 description）
            meta[key] = (meta.get(key, "") + " " + line.strip()).strip()
    return meta, text[m.end():]


def parse_skill(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    meta, body = _split_frontmatter(text)
    name = meta.get("name") or os.path.basename(os.path.dirname(path))
    desc = (meta.get("description") or "").strip().replace("\n", " ")
    if not desc:
        for line in body.splitlines():
            s = line.strip()
            if s and not s.startswith(("#", ">", "```")):
                desc = s
                break
    return {"name": name, "description": desc, "path": path,
            "dir": os.path.dirname(path), "body": body.strip()}


def list_skills(cfg=None, workspace=None):
    """扫描技能目录；同名技能先出现的优先。返回 [{name, description, path, dir}]。"""
    seen = {}
    for d in skill_dirs(cfg, workspace):
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for sub in names:
            sp = os.path.join(d, sub, "SKILL.md")
            if not os.path.isfile(sp):
                continue
            try:
                info = parse_skill(sp)
            except OSError:
                continue
            if info["name"] not in seen:
                info.pop("body", None)
                seen[info["name"]] = info
    return list(seen.values())


def find_skill(name, cfg=None, workspace=None):
    for s in list_skills(cfg, workspace):
        if s["name"] == name:
            return parse_skill(s["path"])
    # 允许用目录名匹配（frontmatter 的 name 与目录名不同时）
    for s in list_skills(cfg, workspace):
        if os.path.basename(s["dir"]) == name:
            return parse_skill(s["path"])
    return None


def load_skill(name, cfg=None, workspace=None):
    info = find_skill(name, cfg, workspace)
    if info is None:
        known = ", ".join(s["name"] for s in list_skills(cfg, workspace)) or "（无）"
        raise ValueError(f"没有名为 {name!r} 的技能。可用技能: {known}")
    return info


def build_index(cfg=None, workspace=None, max_desc=MAX_DESC):
    """注入 system 的技能索引（只有名字和简述）。没有技能时返回空串。"""
    skills = list_skills(cfg, workspace)
    if not skills:
        return ""
    lines = []
    for s in skills:
        desc = s["description"] or ""
        if len(desc) > max_desc:
            desc = desc[: max_desc - 1] + "…"
        lines.append(f"- {s['name']}: {desc}" if desc else f"- {s['name']}")
    return ("## 可用技能（Skills）\n"
            "需要时先用 load_skill(name) 读取该技能的 SKILL.md 全文，再严格按里面的步骤做。\n"
            + "\n".join(lines))
