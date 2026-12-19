"""ACP-lite — model-driven context pruning for the dsh REPL.

Borrowed from billion-context / acp-kernel (MIT) principles, re-implemented for
this pure-stdlib single-process CLI:

  * the append-only message log (``Repl.messages``) is never modified;
  * a *ledger* of compressed blocks (``b1``, ``b2`` …) covers 1-based message
    seq ranges; ``Ledger.surface()`` projects the list actually sent to the API
    by replacing each range with a model-written summary node;
  * model tools: compress / decompress / search_context / acp_status;
  * harness only *nudges* (pressure thresholds), never compresses on its own.

Deliberately out of scope (phase 2): tier-2/3 distillation, automatic overflow
rescue, configurable prompt templates, runtime settings, AGENTS/skill barriers
(the current-turn + system + active-user rules cover the CLI's needs).
"""
from __future__ import annotations

import json
import time

from . import params as P
from .session import estimate_tokens

DEFAULT_PCTS = {"min": 0.45, "max": 0.70, "emergency": 0.85}
SUMMARY_MARK = "【已压缩块"
SUMMARY_FRAME = "[模型自写摘要 — 非用户原话；引用其中义务前请重新核实]"

ACP_SYSTEM_HINT = (
    "## 上下文管理（ACP）\n"
    "上下文吃紧时系统会注入一条效率提示（只提醒，不强制）。你可以用 compress(start, end, summary) "
    "把较早的对话压成**你自己写的**摘要：原文保留在日志里，decompress(id) 可恢复，"
    "search_context(query) 可检索，acp_status 列出块账本与可压缩范围（mN = 消息序号，1 起始，含两端）。\n"
    "规则：不要压缩 system、最新一条用户消息和当前回合；摘要保留文件路径、关键结论、待办与报错原文；"
    "不必要时不用为了提示而行动。"
)


# ------------------------------------------------------------------ ledger
class Ledger:
    """压缩块账本。块坐标是 1-based 的 messages 序号（含两端）。"""

    def __init__(self, blocks=None):
        self.blocks = [dict(b) for b in (blocks or [])]

    def __len__(self):
        return len(self.blocks)

    def to_list(self):
        return [dict(b) for b in self.blocks]

    def next_id(self):
        top = 0
        for b in self.blocks:
            try:
                top = max(top, int(str(b.get("id", "b0")).lstrip("b")))
            except ValueError:
                pass
        return f"b{top + 1}"

    def find(self, block_id):
        key = str(block_id or "").strip()
        if not key:
            return None
        for b in self.blocks:
            if b.get("id") == key:
                return b
        alt = "b" + key.lstrip("b")
        for b in self.blocks:
            if b.get("id") == alt:
                return b
        return None

    def overlapping(self, start, end):
        return [b for b in self.blocks if not (b["end"] < start or b["start"] > end)]

    def add(self, start, end, summary, tokens_saved=0):
        blk = {"id": self.next_id(), "start": int(start), "end": int(end),
               "summary": summary.strip(), "tier": 1,
               "created": time.strftime("%Y-%m-%d %H:%M:%S"),
               "tokens_saved": int(tokens_saved)}
        self.blocks.append(blk)
        self.blocks.sort(key=lambda b: b["start"])
        return blk

    def remove(self, block_id):
        blk = self.find(block_id)
        if blk:
            self.blocks.remove(blk)
        return blk

    def clear(self):
        self.blocks = []

    # -- projection --------------------------------------------------------
    def surface(self, messages):
        """把 messages 投影成实际发给模型的列表：块区间 → 一条摘要消息。

        摘要消息的 role 取「与前一条不重复」的那个（前一条是 assistant 就用
        user，否则 assistant），避免出现连续两条同角色消息；内容带来源标注。
        """
        out = []
        pos = 1
        for b in sorted(self.blocks, key=lambda x: x["start"]):
            s, e = b["start"], b["end"]
            if s < pos or s < 1 or e > len(messages):
                continue                      # 越界/重叠：跳过该块
            out.extend(messages[pos - 1:s - 1])
            prev_role = out[-1].get("role") if out else None
            role = "user" if prev_role == "assistant" else "assistant"
            out.append({
                "role": role,
                "content": (f"{SUMMARY_MARK} {b['id']}（原 m{s}–m{e}）】\n"
                            f"{SUMMARY_FRAME}\n{b['summary']}\n"
                            f"（原文已保留：decompress({b['id']}) 恢复，search_context 检索）"),
            })
            pos = e + 1
        out.extend(messages[pos - 1:])
        return out


# --------------------------------------------------------------- validation
def balance_range(messages, start, end):
    """把范围向外扩到 tool_calls / tool 结果成对（1-based，含两端）。"""
    n = len(messages)
    start = max(1, min(int(start), n))
    end = max(1, min(int(end), n))
    if end < start:
        start, end = end, start
    while True:
        grew = False
        for j in range(start, end + 1):
            m = messages[j - 1]
            if m.get("role") == "tool":
                # 找到拥有它的 assistant（往前找最近的 assistant 工具调用）
                for k in range(j - 1, 0, -1):
                    mk = messages[k - 1]
                    if mk.get("role") == "assistant" and mk.get("tool_calls"):
                        if k < start:
                            start = k
                            grew = True
                        break
                    if mk.get("role") == "assistant":
                        break
            if m.get("role") == "assistant" and m.get("tool_calls"):
                tids = {tc.get("id") for tc in m["tool_calls"]}
                k = j + 1
                while k <= n and messages[k - 1].get("role") == "tool":
                    if messages[k - 1].get("tool_call_id") in tids and k > end:
                        end = k
                        grew = True
                    k += 1
        if not grew:
            break
    return start, end


def last_user_seq(messages):
    for j in range(len(messages), 0, -1):
        if messages[j - 1].get("role") == "user":
            return j
    return 0


def validate_range(messages, start, end, ledger):
    """校验压缩范围；返回（平衡后的）(start, end)，失败抛 ValueError。"""
    n = len(messages)
    try:
        start, end = int(start), int(end)
    except (TypeError, ValueError):
        raise ValueError("start / end 要是消息序号（整数，1 起始）")
    if not (1 <= start <= n and 1 <= end <= n):
        raise ValueError(f"序号超出范围：当前共 {n} 条消息（m1–m{n}）")
    if start > end:
        start, end = end, start
    start, end = balance_range(messages, start, end)
    for j in range(start, end + 1):
        if messages[j - 1].get("role") == "system":
            raise ValueError(f"m{j} 是 system 消息，不能压缩")
    lu = last_user_seq(messages)
    if lu and end >= lu:
        raise ValueError(
            f"不能压缩最新一条用户消息（m{lu}）及其之后的内容：当前回合还在进行；"
            f"先压缩 m{lu} 之前的旧消息")
    ov = ledger.overlapping(start, end)
    if ov:
        ids = ", ".join(b["id"] for b in ov)
        raise ValueError(f"范围 m{start}–m{end} 与已压缩块 {ids} 重叠；"
                         "已压过的内容不需要再压（decompress / acp_status 可查看）")
    return start, end


# ------------------------------------------------------------------- text
def _msg_text(m):
    body = m.get("content")
    if isinstance(body, list):
        body = "\n".join(b.get("text", "") for b in body
                         if isinstance(b, dict) and b.get("type") == "text")
    text = str(body or "")
    if m.get("role") == "assistant" and m.get("tool_calls"):
        try:
            text += "\n[tool_calls] " + json.dumps(m["tool_calls"], ensure_ascii=False)
        except (TypeError, ValueError):
            pass
    if m.get("role") == "tool":
        text = f"(tool_call_id={m.get('tool_call_id')})\n" + text
    return text


def block_original_text(messages, block):
    parts = []
    for j in range(block["start"], block["end"] + 1):
        m = messages[j - 1]
        parts.append(f"--- m{j} {m.get('role')} ---\n{_msg_text(m)}")
    return "\n\n".join(parts)


def render_block(messages, block, offset=0, limit=7000):
    """decompress：按字符预算分页返回原文。"""
    offset = max(0, int(offset or 0))
    limit = max(200, min(int(limit or 7000), 20000))
    body = block_original_text(messages, block)
    total = len(body)
    page = body[offset:offset + limit]
    head = (f"{block['id']} · m{block['start']}–m{block['end']} 原文"
            f"（共 {total:,} 字符，本页 {offset:,}–{min(offset + limit, total):,}）\n")
    tail = ""
    if offset + limit < total:
        tail = f"\n… 续页：decompress(\"{block['id']}\", offset={offset + limit})"
    return head + page + tail


def search_blocks(messages, ledger, query, limit=10):
    """在块摘要与原文里做大小写不敏感子串检索（空白分隔多词 = AND）。"""
    terms = [t.lower() for t in (query or "").split() if t.strip()]
    if not terms:
        raise ValueError("检索词不能为空")
    hits = []
    for b in ledger.blocks:
        sources = [("摘要", b.get("summary", ""))]
        if len(hits) < limit:
            sources.append(("原文", block_original_text(messages, b)))
        for kind, text in sources:
            for i, line in enumerate(text.splitlines()):
                low = line.lower()
                if all(t in low for t in terms):
                    hits.append((b["id"], kind, i + 1, line.strip()))
                    if len(hits) >= limit:
                        return hits
    return hits


def format_hits(hits):
    if not hits:
        return "（没有匹配的压缩块内容）"
    lines = [f"共 {len(hits)} 条命中："]
    for bid, kind, lineno, line in hits:
        lines.append(f"{bid}[{kind}] L{lineno}: {line[:200]}")
    return "\n".join(lines)


def breakdown(messages, ledger):
    """占用分解：text / tool / summary 各自 token（按表面投影估算）。"""
    surface = ledger.surface(messages)
    by = {"text": 0, "tool": 0, "summary": 0}
    for m in surface:
        t = estimate_tokens([m])
        c = str(m.get("content") or "")
        if c.startswith(SUMMARY_MARK):
            by["summary"] += t
        elif m.get("role") == "tool":
            by["tool"] += t
        else:
            by["text"] += t
    return surface, estimate_tokens(surface), by


def compressible_ranges(messages, ledger):
    """在「最新用户消息之前」列出未被块覆盖的连续可压缩范围。"""
    n = len(messages)
    lu = last_user_seq(messages) or (n + 1)
    covered = set()
    for b in ledger.blocks:
        covered.update(range(b["start"], b["end"] + 1))
    ranges = []
    j = 1
    while j < lu and j <= n:
        m = messages[j - 1]
        if m.get("role") == "system" or j in covered:
            j += 1
            continue
        s = j
        e = j
        while (e + 1 < lu and e + 1 <= n and (e + 1) not in covered
               and messages[e].get("role") != "system"):
            e += 1
        bs, be = balance_range(messages, s, e)
        if bs >= 1 and be < lu:
            ranges.append((bs, be))
            j = be + 1
        else:
            j = e + 1
    return ranges


# ---------------------------------------------------------------- acp state
class AcpSession:
    """一个 REPL 会话的 ACP 状态：账本 + 阈值 + 本回合的 nudge 计数。"""

    def __init__(self, window=0, pcts=None):
        self.ledger = Ledger()
        self.window = int(window or 0)
        self.pcts = {**DEFAULT_PCTS, **(pcts or {})}
        self.turn_normal = 0
        self.turn_emergency = 0
        self.ever_nudged = False

    def set_window(self, window):
        self.window = int(window or 0)

    def new_turn(self):
        self.turn_normal = 0
        self.turn_emergency = 0

    def usage(self, messages):
        surface, total, by = breakdown(messages, self.ledger)
        pct = (total / self.window) if self.window else 0.0
        return pct, total, by

    def nudge(self, messages):
        """按压力阈值返回一条 nudge 文本（或 None）。只提醒，不自动压缩。"""
        if not self.window:
            return None
        pct, total, _ = self.usage(messages)
        if pct >= self.pcts["emergency"] and self.turn_emergency < 3:
            self.turn_emergency += 1
            self.ever_nudged = True
            return format_nudge(pct, total, self.window, emergency=True)
        if pct >= self.pcts["max"] and self.turn_normal < 1 and self.turn_emergency == 0:
            self.turn_normal += 1
            self.ever_nudged = True
            return format_nudge(pct, total, self.window)
        if not self.ever_nudged and pct >= self.pcts["min"]:
            self.ever_nudged = True
            return format_nudge(pct, total, self.window, first_sight=True)
        return None

    def status_text(self, messages, model=None):
        pct, total, by = self.usage(messages)
        win = self.window
        lines = []
        lines.append(f"上下文：≈{total:,} tokens" + (f" / {win:,}（{pct * 100:.1f}%）" if win else "")
                     + "  [表面投影后]")
        lines.append(f"  分解：text {by['text']:,} · tool {by['tool']:,} · summary {by['summary']:,}")
        if win:
            lines.append(f"  阈值(pct)：min {self.pcts['min']:.2f} · max {self.pcts['max']:.2f} · "
                         f"emergency {self.pcts['emergency']:.2f} · "
                         f"本回合 nudge {self.turn_normal + self.turn_emergency} 次")
        if self.ledger.blocks:
            lines.append("块账本：")
            for b in self.ledger.blocks:
                one = (b.get("summary") or "").splitlines()[0][:60]
                lines.append(f"  {b['id']}  m{b['start']}–m{b['end']}  "
                             f"tier{b.get('tier', 1)}  省≈{b.get('tokens_saved', 0):,} tokens  {one}")
        else:
            lines.append("块账本：（空）")
        rs = compressible_ranges(messages, self.ledger)
        if rs:
            lines.append("可压缩范围（旧→新，mN 为消息序号）：")
            for s, e in rs:
                n_tok = estimate_tokens(messages[s - 1:e])
                tool_tok = estimate_tokens([m for m in messages[s - 1:e]
                                            if m.get("role") == "tool"])
                share = f"[tool {tool_tok / n_tok * 100:.0f}%]" if n_tok else ""
                lines.append(f"  m{s}–m{e}  ≈{n_tok:,} tokens {share}")
        else:
            lines.append("可压缩范围：（暂无——最新用户消息之前的旧消息已压完或还没有）")
        lines.append("用法：compress(start, end, summary) · decompress(id[, offset]) · "
                     "search_context(query) · acp_status")
        return "\n".join(lines)


def format_nudge(pct, tokens, window, emergency=False, first_sight=False):
    if emergency:
        tag = "【ACP 紧急提示】"
    elif first_sight:
        tag = "【ACP 首次提示】"
    else:
        tag = "[ACP 效率提示]"
    return (
        f"{tag} 上下文已用 {pct * 100:.0f}%（≈{tokens:,} / {window:,} tokens）。"
        "这是效率建议，不是命令：\n"
        "- 想回收上下文时，先用 acp_status 看可压缩范围，再调 compress(start, end, summary) "
        "把较早的对话压成你自己写的摘要（原文保留，可 decompress / search_context 找回）；\n"
        "- 摘要里保留文件路径、关键结论、待办、报错原文；不要压缩 system、最新用户消息和当前回合；\n"
        "- 不需要压缩就继续做事，不必为了提示而行动。"
    )


# -------------------------------------------------------------------- tools
ACP_SCHEMAS = [
    {"type": "function", "function": {
        "name": "compress",
        "description": ("把较早的消息范围 m{start}..m{end}（含两端，1 起始序号，见 acp_status）"
                        "压缩成**你自己写的**紧凑摘要。原文保留在会话日志里，可用 decompress 恢复、"
                        "search_context 检索。不要压缩 system、最新用户消息、当前回合，也不要与已有块重叠。"),
        "parameters": {"type": "object", "properties": {
            "start": {"type": "integer", "description": "起始消息序号（1 起始）"},
            "end": {"type": "integer", "description": "结束消息序号（含）"},
            "summary": {"type": "string",
                        "description": "摘要：保留文件路径、关键结论、待办、报错原文；不要写义务性指令"},
        }, "required": ["start", "end", "summary"]}}},
    {"type": "function", "function": {
        "name": "decompress",
        "description": "只读恢复某个已压缩块（acp_status 里的 bN）的原文；大块按字符分页。",
        "parameters": {"type": "object", "properties": {
            "id": {"type": "string", "description": "块 id，如 b1"},
            "offset": {"type": "integer", "description": "起始字符偏移，默认 0"},
            "limit": {"type": "integer", "description": "本页最多字符数，默认 7000，最大 20000"},
        }, "required": ["id"]}}},
    {"type": "function", "function": {
        "name": "search_context",
        "description": "在已压缩块的摘要与原文里按关键词搜索（空格分隔多词 = 同时包含）。",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "检索词"},
            "limit": {"type": "integer", "description": "最多命中条数，默认 10"},
        }, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "acp_status",
        "description": "查看上下文占用分解、压缩块账本、nudge 阈值状态，以及当前可压缩的消息范围（mN）。",
        "parameters": {"type": "object", "properties": {}}}},
]


def window_for(model):
    spec = P.MODELS.get(model) or {}
    return int(spec.get("context_window") or 0)
