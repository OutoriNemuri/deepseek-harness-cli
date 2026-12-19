"""Session helpers: context compaction, /undo checkpoints, per-model cost report.

零第三方依赖；只被 cli.py 的 REPL 与 `dsh cost` 使用。
"""
from __future__ import annotations

import json
import os
import time

from . import params as P


# -- 上下文长度估算（没有本地 tokenizer，中文按 1 字 ≈ 0.6 token 粗估）----------
def estimate_tokens(messages):
    """粗略估算 messages 的 token 数：CJK 字符 ~0.6 token，其它 ~0.3 token/字符。"""
    total = 0
    for m in messages or []:
        body = m.get("content")
        if isinstance(body, list):
            body = json.dumps(body, ensure_ascii=False)
        text = str(body or "")
        if m.get("reasoning_content"):
            text += str(m["reasoning_content"])
        if m.get("tool_calls"):
            text += json.dumps(m["tool_calls"], ensure_ascii=False)
        cjk = sum(1 for ch in text if ord(ch) > 0x2E80)
        other = len(text) - cjk
        total += int(cjk * 0.6 + other * 0.3) + 4
    return total


def fmt_ctx(tokens, window):
    """如 `12.3k / 1048k (1.2%)`。"""
    pct = (tokens / window * 100) if window else 0.0
    return f"{tokens / 1000:.1f}k / {window // 1000}k ({pct:.1f}%)"


# -- /undo 检查点 ------------------------------------------------------------
MAX_CHECKPOINTS = 50
UNDO_PATH = os.environ.get("DSH_UNDO",
                           os.path.expanduser("~/.config/dsh/undo.json"))


def push_checkpoint(messages, text="", limit=MAX_CHECKPOINTS, meta=None):
    """保存一份 messages 深拷贝，供 /undo 回滚。返回当前检查点数量。

    meta：随检查点一起保存的附加状态（如 ACP 压缩块账本）。
    """
    data = load_checkpoints()
    item = {"at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "text": str(text)[:200],
            "messages": json.loads(json.dumps(messages, ensure_ascii=False))}
    if meta:
        item["meta"] = json.loads(json.dumps(meta, ensure_ascii=False))
    data.append(item)
    if len(data) > limit:
        data = data[-limit:]
    save_checkpoints(data)
    return len(data)


def load_checkpoints():
    try:
        with open(UNDO_PATH, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_checkpoints(data):
    try:
        os.makedirs(os.path.dirname(UNDO_PATH), exist_ok=True)
        with open(UNDO_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    except OSError:
        pass


def pop_checkpoint():
    """弹出最后一个检查点，返回 (messages, text) 或 None。"""
    data = load_checkpoints()
    if not data:
        return None
    item = data.pop()
    save_checkpoints(data)
    return item


def clear_checkpoints():
    save_checkpoints([])


# -- /cost 分模型费用报告 ----------------------------------------------------
def cost_report(ledger):
    """把 UsageLedger 整理成按模型汇总的行（给 table() 用）。"""
    s = ledger.summary()
    rows = []
    for model, v in sorted(s["by_model"].items(), key=lambda kv: -kv[1]["cost"]):
        rows.append([model, str(v["requests"]), f"{v['total']:,}", f"¥{v['cost']:.6f}"])
    t = s["tokens"]
    rows.append(["合计", str(s["requests"]), f"{t['total']:,}", f"¥{s['cost']:.6f}"])
    return rows


# -- /compact 压缩上下文 -----------------------------------------------------
COMPACT_PROMPT = (
    "请把上面的对话压缩成一份简洁的中文摘要，供后续对话继续使用。要求：\n"
    "1. 保留用户的目标、已确认的结论与关键事实（数字、路径、命令、URL 原样保留）；\n"
    "2. 保留尚未完成的事项和用户的偏好/约束；\n"
    "3. 去掉寒暄、重复和已经过时的尝试；\n"
    "4. 用 Markdown 分点输出，控制在 600 字以内。"
)


def compact_messages(messages, keep_tail=2):
    """把 messages 分成 (system 消息, 要摘要的旧消息, 保留的尾部消息)。

    尾部必须是**从一条 user 消息开始的连续末尾片段**（否则摘要后的
    assistant/tool 顺序会错位，API 也可能拒收）；里面含 keep_tail 条 user。
    """
    system = [m for m in messages if m.get("role") == "system"]
    body = [m for m in messages if m.get("role") != "system"]
    user_idx = [i for i, m in enumerate(body) if m.get("role") == "user"]
    if len(user_idx) < keep_tail:
        cut = 0
    else:
        cut = user_idx[-keep_tail]
    return system, body[:cut], body[cut:]


def transcript_for_summary(head):
    """把要压缩的消息拼成一段纯文本。"""
    parts = []
    for m in head:
        role = m.get("role")
        body = P.text_of(m.get("content"))
        if role == "user":
            parts.append("用户: " + body)
        elif role == "assistant":
            parts.append("助手: " + body)
        elif role == "tool":
            parts.append("工具结果: " + body[:600])
    return "\n\n".join(parts)


def rebuild_after_compact(system, summary, tail):
    """system + 摘要（assistant 消息）+ 保留的尾部消息。"""
    out = list(system)
    out.append({"role": "assistant",
                "content": "【早期对话摘要】\n" + (summary or "").strip()})
    out.extend(tail)
    return out
