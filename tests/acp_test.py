"""ACP-lite 测试：账本 / 范围校验 / nudge / 工具 / system 注入。

python3 tests/acp_test.py
"""
import argparse
import contextlib
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from dsh import acp as ACP  # noqa: E402
from dsh.agent import Agent  # noqa: E402
from dsh.params import RequestBuilder  # noqa: E402
from dsh.session import estimate_tokens  # noqa: E402


def sample_messages():
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "问题一 " + "甲" * 200},
        {"role": "assistant", "content": "回答一 " + "乙" * 200},
        {"role": "user", "content": "问题二 " + "丙" * 200},
        {"role": "assistant", "content": "回答二 " + "丁" * 200,
         "tool_calls": [{"id": "call_1", "type": "function",
                         "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "文件内容 " + "戊" * 200},
        {"role": "assistant", "content": "读完了"},
        {"role": "user", "content": "最新问题（当前回合，不能压）"},
    ]


def main():
    ok = True

    def check(cond, label):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + label)
        ok = ok and bool(cond)

    msgs = sample_messages()

    # --- balance_range：把 tool 结果和它的 assistant 工具调用配成一对
    s, e = ACP.balance_range(msgs, 6, 6)      # m6 是 tool → 扩到 m5
    check((s, e) == (5, 6), "balance_range：只选 tool 结果会扩到它的 tool_calls 消息")
    s, e = ACP.balance_range(msgs, 5, 5)      # m5 assistant 带 tool_calls → 扩到 m6
    check((s, e) == (5, 6), "balance_range：只选 tool_calls 会带上 tool 结果")

    led = ACP.Ledger()
    # --- 校验
    try:
        ACP.validate_range(msgs, 1, 2, led)
        check(False, "system 不可压缩")
    except ValueError as err:
        check("system" in str(err), "拒绝压缩 system 消息")
    try:
        ACP.validate_range(msgs, 1, 8, led)
        check(False, "当前用户消息不可压缩")
    except ValueError as err:
        check("system" in str(err) or "最新" in str(err), "拒绝覆盖 system / 最新用户消息")
    check(ACP.validate_range(msgs, 2, 4, led) == (2, 4), "m2–m4 通过校验")
    check(ACP.validate_range(msgs, 2, 5, led) == (2, 6), "m2–m5 自动补齐 m6 的 tool 结果")

    # --- compress + surface
    blk = led.add(2, 4, "摘要：问题一/回答一/问题二")
    surface = led.surface(msgs)
    check(len(surface) == len(msgs) - 2, "surface 用 1 条摘要替换 3 条消息")
    check(any("已压缩块 b1" in str(m.get("content")) for m in surface),
          "摘要节点带块 id 与原始序号")
    check([m.get("role") for m in msgs] == ["system", "user", "assistant", "user", "assistant",
                                            "tool", "assistant", "user"], "原 messages 未被修改")
    try:
        ACP.validate_range(msgs, 3, 5, led)
        check(False, "重叠应被拒绝")
    except ValueError as err:
        check("重叠" in str(err) and "b1" in str(err), "拒绝与已有块重叠的范围")

    # --- decompress / search
    text = ACP.render_block(msgs, blk, offset=0, limit=220)
    check("m2 user" in text and "续页：decompress" in text, "decompress 分页与续页提示")
    check("回答一" in ACP.render_block(msgs, blk, offset=0, limit=20000), "decompress 大页含全文")
    hits = ACP.search_blocks(msgs, led, "回答一")
    check(any(h[0] == "b1" and h[1] == "原文" for h in hits), "search_context 搜到块内原文")
    hits2 = ACP.search_blocks(msgs, led, "摘要 问题二")
    check(any(h[1] == "摘要" for h in hits2), "search_context 多词 AND 搜摘要")
    check("没有匹配" in ACP.format_hits([]), "空命中提示")

    # --- compressible_ranges / status
    rs = ACP.compressible_ranges(msgs, led)
    check(all(e < 8 for _, e in rs) and (5, 7) in rs, "可压缩范围不含最新用户消息、含 m5–m7")
    st = ACP.AcpSession(window=100000)
    st.ledger = led
    txt = st.status_text(msgs)
    check("块账本" in txt and "b1" in txt and "可压缩范围" in txt and "分解" in txt,
          "acp_status 文本完整")

    # --- nudge 阈值
    base = estimate_tokens(ACP.Ledger().surface(msgs))

    def with_window(pct):
        return ACP.AcpSession(window=int(base / pct))

    s = with_window(0.50)
    s.new_turn()
    n = s.nudge(msgs)
    check(n is not None and "首次" in n, "≥min 且从未提醒过 → 首次提示")
    s.new_turn()
    check(s.nudge(msgs) is None, "低于 max 且已提醒过 → 不再提醒")
    s = with_window(0.75)
    s.new_turn()
    n = s.nudge(msgs)
    check(n is not None and "效率" in n, "≥max → 普通 nudge")
    check(s.nudge(msgs) is None, "普通 nudge 每回合最多 1 次")
    s = with_window(0.90)
    s.new_turn()
    ns = [s.nudge(msgs) for _ in range(4)]
    check(sum(1 for x in ns if x and "紧急" in x) == 3, "emergency 每回合最多 3 次")
    s2 = with_window(0.10)
    s2.new_turn()
    check(s2.nudge(msgs) is None, "低于 min 不提醒")

    # --- Agent._request_messages：nudge 只进请求副本
    class FakeClient:
        def __init__(self):
            self.bodies = []

        def chat(self, body, stream=False):
            self.bodies.append(body)
            chunk = {"choices": [{"index": 0, "delta": {"content": "ok"},
                                  "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
            return iter([chunk])

    fc = FakeClient()
    b = RequestBuilder(model="deepseek-flash", stream=True)
    b.tools = None
    history = [{"role": "system", "content": "BASE"}, {"role": "user", "content": "hi"}]
    class DummyReg:
        def specs(self):
            return []
    ag = Agent(fc, b, DummyReg(), messages=history, stream=True,
               nudge=lambda m: "NUDGE-TEXT")
    with contextlib.redirect_stdout(io.StringIO()):
        ag.run(content="再来")
    sent = fc.bodies[0]["messages"]
    check("NUDGE-TEXT" in sent[0]["content"] and "BASE" in sent[0]["content"],
          "nudge 追加到请求的 system 副本")
    check("NUDGE-TEXT" not in json.dumps(ag.messages, ensure_ascii=False), "历史里没有留下 nudge")
    check(sent[0] is not history[0], "请求用的是 messages 的副本，不改原消息")

    # --- Repl 集成（无 TTY）
    tmp = tempfile.mkdtemp(prefix="dsh_acp_")
    cfg_path = os.path.join(tmp, "config.json")
    with open(cfg_path, "w") as f:
        json.dump({"acp": True, "acp_window": 10000}, f)
    os.environ["DSH_CONFIG"] = cfg_path
    os.environ["DSH_MEMORY"] = "0"
    os.environ["DSH_SKILLS"] = "0"
    @contextlib.contextmanager
    def quiet():
        old = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = io.StringIO(), io.StringIO()
        try:
            yield sys.stdout
        finally:
            sys.stdout, sys.stderr = old

    try:
        from dsh import cli
        with quiet():
            repl = cli.Repl(argparse.Namespace(workspace=tmp))
        spec_names = {t["function"]["name"] for t in repl.registry.specs()}
        check({"compress", "decompress", "search_context", "acp_status"} <= spec_names,
              "ACP 开启时 specs 含四个工具")
        check("上下文管理（ACP）" in repl.system, "ACP 开启时 system 含使用说明")
        repl.messages = sample_messages()
        check(repl._acp_tool_compress(2, 4, "问题一与回答一").startswith("已压缩 b1"),
              "Repl compress 工具返回成功")
        check(repl._acp_tool_compress(2, 4, "x").startswith("ERROR:"), "重复压缩被拒绝")
        check(repl._acp_tool_compress(1, 2, "x").startswith("ERROR:"), "含 system 被拒绝")
        check(repl._acp_tool_compress(1, 8, "x").startswith("ERROR:"), "含最新用户消息被拒绝")
        check("b1" in repl._acp_tool_decompress("b1"), "decompress 返回原文")
        check("回答一" in repl._acp_tool_search("回答一"), "search_context 工具可用")
        check("b1" in repl._acp_tool_status(), "acp_status 工具显示账本")
        surface = repl.acp.ledger.surface(repl.messages)
        check(len(surface) == len(repl.messages) - 2, "Repl 账本 surface 生效")
        # 开关
        with quiet() as buf:
            repl.cmd_acp("off")
        out_off = buf.getvalue()
        names_off = {t["function"]["name"] for t in repl.registry.specs()}
        check("ACP 已关闭" in out_off and "compress" not in names_off, "/acp off 移除工具")
        check(repl._acp_tool_compress(2, 4, "y").startswith("ERROR:"), "关闭后工具调用报错")
        with quiet():
            repl.cmd_acp("on")
        names_on = {t["function"]["name"] for t in repl.registry.specs()}
        check("compress" in names_on, "/acp on 恢复工具")
        with quiet():
            repl.cmd_acp("reset")
        check(len(repl.acp.ledger) == 0, "/acp reset 清空账本")
        # /acp prune 命令
        with quiet() as buf:
            repl.cmd_acp("prune 2 4 命令行摘要")
        check("已压缩 b1" in buf.getvalue(), "/acp prune 手动压缩")
        # 持久化侧车
        sp = os.path.join(tmp, "sess.json")
        with quiet():
            repl.command("/save " + sp)
        loaded = cli._load_acp(sp)
        check(len(loaded) == 1 and loaded[0]["id"] == "b1", "/save 写 .acp.json 侧车")
        repl.messages = []
        repl.acp.ledger.clear()
        with quiet():
            repl.command("/load " + sp)
        check(len(repl.acp.ledger) == 1 and len(repl.messages) == 8, "/load 恢复消息与块账本")
    finally:
        try:
            os.unlink(cfg_path)
        except OSError:
            pass

    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
