"""memory / skills 目录的测试（含工具调用与 system 注入）。

python3 tests/memory_skills_test.py
"""
import argparse
import io
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from dsh import memory as MEM, skills as SKL  # noqa: E402
from dsh.tools import ToolRegistry  # noqa: E402


def make_env():
    base = tempfile.mkdtemp(prefix="dsh_ms_")
    mdir = os.path.join(base, "memory")
    sdir = os.path.join(base, "skills")
    ws = os.path.join(base, "ws")
    os.makedirs(mdir)
    os.makedirs(ws)
    os.makedirs(os.path.join(sdir, "demo"))
    write(os.path.join(sdir, "demo", "SKILL.md"), """---
name: demo
description: 演示技能：把文本转成大写
---

# Demo Skill

1. 读取输入
2. 转大写
""")
    os.makedirs(os.path.join(ws, ".dsh", "skills", "proj"))
    write(os.path.join(ws, ".dsh", "skills", "proj", "SKILL.md"), """---
name: proj
description: 项目级技能
description_extra: ignored
---

项目技能正文
""")
    write(os.path.join(mdir, "GLOBAL.md"), "# 全局约定\n- 回答用中文\n")
    return base, mdir, sdir, ws


def write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    ok = True

    def check(cond, label):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + label)
        ok = ok and bool(cond)

    base, mdir, sdir, ws = make_env()
    os.environ["DSH_MEMORY_DIR"] = mdir
    os.environ["DSH_SKILLS_DIR"] = sdir
    os.environ.pop("DSH_MEMORY", None)
    os.environ.pop("DSH_SKILLS", None)

    # --- memory
    path, n = MEM.write("用户偏好简洁的回答", "偏好")
    check(os.path.basename(path) == MEM.today_str() + ".md", "memory_write 写进今日日志")
    check("## 偏好" in open(path, encoding="utf-8").read(), "日志带条目标题")
    blk = MEM.build_block()
    check("## 记忆" in blk and "回答用中文" in blk and "用户偏好简洁的回答" in blk,
          "build_block 含 GLOBAL 与今日日志")
    hits = MEM.search("简洁")
    check(len(hits) == 1 and "用户偏好" in hits[0][2], "memory_get 检索命中")
    check(MEM.search("不存在词xyz") == [], "检索无结果返回空")
    check(MEM.enabled({}, argparse.Namespace(no_memory=True)) is False, "--no-memory 关闭注入")
    check(MEM.enabled({"memory": False}) is False, "配置 memory=false 关闭注入")
    os.environ["DSH_MEMORY"] = "0"
    check(MEM.enabled() is False, "DSH_MEMORY=0 关闭注入")
    os.environ.pop("DSH_MEMORY", None)

    # --- skills
    names = sorted(s["name"] for s in SKL.list_skills(workspace=ws))
    check(names == ["demo", "proj"], f"技能发现（全局 + 工作区 .dsh/skills）: {names}")
    idx = SKL.build_index(workspace=ws)
    check("## 可用技能" in idx and "demo" in idx and "转成大写" in idx and "load_skill" in idx,
          "build_index 含名称/描述/读取提示")
    info = SKL.load_skill("demo", workspace=ws)
    check("Demo Skill" in info["body"] and "description:" not in info["body"], "load_skill 去掉 frontmatter")
    try:
        SKL.load_skill("nope", workspace=ws)
        check(False, "未知技能应报错")
    except ValueError:
        check(True, "未知技能报 ValueError")
    check(SKL.enabled({}, argparse.Namespace(no_skills=True)) is False, "--no-skills 关闭")

    # --- tools
    reg = ToolRegistry(None, workspace=ws)
    tnames = {t["function"]["name"] for t in reg.specs()}
    check({"memory_write", "memory_get", "load_skill"} <= tnames, "specs 含三个新工具")
    out = reg.invoke("memory_write", {"content": "项目用 Python 3.12", "title": "环境"})
    check("已记住" in out, "memory_write 工具返回确认")
    out = reg.invoke("memory_get", {"query": "Python"})
    check("项目用 Python 3.12" in out, "memory_get 工具检索到刚写入的内容")
    out = reg.invoke("load_skill", {"name": "demo"})
    check("# 技能 demo" in out and "转大写" in out, "load_skill 工具返回技能正文")
    out = reg.invoke("load_skill", {"name": "missing"})
    check(out.startswith("ERROR:"), "load_skill 未知技能返回 ERROR 文本")

    # --- system 组装
    from dsh import cli
    args = argparse.Namespace(no_memory=False, no_skills=False, no_reminder=True)
    sys_txt = cli._compose_system(ws, args, base="BASE")
    check("BASE" in sys_txt and "## 记忆" in sys_txt and "## 可用技能" in sys_txt,
          "_compose_system 拼接记忆与技能")
    sys_txt2 = cli._compose_system(ws, argparse.Namespace(no_memory=True, no_skills=True,
                                                          no_reminder=True), base="BASE")
    check(sys_txt2 == "BASE", "两个 --no-* 开关时不注入")

    # --- REPL 命令（无 TTY 路径）
    old_stdin, old_stdout = sys.stdin, sys.stdout
    sys.stdin, sys.stdout = io.StringIO(), io.StringIO()
    try:
        repl = cli.Repl(argparse.Namespace(workspace=ws))
        repl.cmd_memory("")
        out_mem = sys.stdout.getvalue()
        repl.cmd_memory("search 简洁")
        out_search = sys.stdout.getvalue()
        sys.stdout = io.StringIO()
        repl.cmd_skills("skills", "")
        out_sk = sys.stdout.getvalue()
        repl.cmd_skills("skills", "show demo")
        out_show = sys.stdout.getvalue()
    finally:
        sys.stdin, sys.stdout = old_stdin, old_stdout
    check("记忆注入：开" in out_mem, "/memory 显示状态")
    check("用户偏好简洁的回答" in out_search, "/memory search 命中")
    check("demo" in out_sk and "proj" in out_sk, "/skills 列出全局和项目级技能")
    check("Demo Skill" in out_show, "/skills show demo 显示正文")

    shutil.rmtree(base, ignore_errors=True)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
