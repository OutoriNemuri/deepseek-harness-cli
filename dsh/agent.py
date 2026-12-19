"""The harness: an agent loop that is faithful to the docs' tool-calling rules.

Non-negotiable rule (guides/thinking_mode → 工具调用):
    "携带了 tools 参数的请求，在后续所有请求中，必须完整回传 reasoning_content
     给 API——即使该轮模型未实际进行工具调用。未正确回传会返回 400。"
So when `tools` is present we keep reasoning_content on every assistant message,
including final-answer turns, for the whole conversation.
"""
from __future__ import annotations

import json
import sys
import time

from . import chatbot as CB
from . import params as P
from .client import APIError, Client
from .tools import ToolRegistry, approval_prompt


class TurnResult:
    def __init__(self):
        self.content = ""
        self.reasoning = ""
        self.tool_calls = []
        self.finish_reason = None
        self.usage = None
        self.error = None
        self.title = None
        self.refusal = None


class Agent:
    def __init__(self, client: Client, builder: P.RequestBuilder, registry: ToolRegistry,
                 messages=None, stream=True, max_rounds=25, verbose=False,
                 approve=None, system=None, auto_approve=False,
                 speech=None, reminder=None, display=None, nudge=None):
        self.client = client
        self.b = builder
        self.registry = registry
        self.messages = messages if messages is not None else []
        self.stream = stream
        self.max_rounds = max_rounds
        self.verbose = verbose
        self.approve = approve or approval_prompt
        self.auto_approve = auto_approve
        self.system = system
        self.speech = speech          # REPL 的朗读回调（说出一句就立刻合成）
        self.reminder = reminder      # {"location","platform","language"} 或 None
        # REPL 的底部界面：{"write": fn, "phase": fn, "tokens": fn}；缺省直写 stdout
        self.display = display or {}
        # ACP：每轮请求前的 nudge 钩子（callable(messages) -> str | None）。
        # 返回的文本只追加到本次请求的 system 副本，不写进历史。
        self.nudge = nudge
        if system and not any(m.get("role") == "system" for m in self.messages):
            self.messages.insert(0, {"role": "system", "content": system})

    # -- display hooks -----------------------------------------------------
    def _emit(self, text):
        fn = self.display.get("write")
        if fn is not None:
            fn(text)
        else:
            sys.stdout.write(text)
            sys.stdout.flush()

    def _phase(self, label):
        fn = self.display.get("phase")
        if fn is not None:
            fn(label)

    def _tokens(self, **kw):
        fn = self.display.get("tokens")
        if fn is not None:
            fn(**kw)

    def _request_messages(self):
        """发给模型的 messages：有 ACP nudge 时给 system 加一段（不改历史）。"""
        nudge = None
        if callable(self.nudge):
            try:
                nudge = self.nudge(self.messages)
            except Exception:
                nudge = None
        if not nudge:
            return self.messages
        msgs = [dict(m) for m in self.messages]
        if msgs and msgs[0].get("role") == "system":
            msgs[0]["content"] = str(msgs[0].get("content") or "") + "\n\n" + nudge
        else:
            msgs.insert(0, {"role": "system", "content": nudge})
        return msgs

    # -- one API round -----------------------------------------------------
    def _round(self):
        res = TurnResult()
        tools = self.registry.specs()
        body = self.b.chat(self._request_messages(), stream=self.stream)
        if self.stream:
            reason_parts, content_parts = [], []
            tool_acc = {}
            in_reasoning = False
            first = True
            for chunk in self.client.chat(body, stream=True):
                usage = chunk.get("usage")
                if usage:
                    res.usage = usage
                t = CB.chunk_title(chunk)
                if t:
                    res.title = t
                note = CB.chunk_refusal(chunk)
                if note:
                    res.refusal = note
                for ch in chunk.get("choices") or []:
                    delta = ch.get("delta") or {}
                    if ch.get("finish_reason"):
                        res.finish_reason = ch["finish_reason"]
                    rc = delta.get("reasoning_content")
                    if rc:
                        reason_parts.append(rc)
                        rfn = self.display.get("reason") if self.stream else None
                        if rfn is not None:
                            if not in_reasoning:
                                in_reasoning = True
                                self._phase("思考中…")
                            rfn(rc)
                        elif self.stream and (sys.stdout.isatty() or self.display):
                            if not in_reasoning:
                                self._emit("\033[2m")
                                in_reasoning = True
                                self._phase("思考中…")
                            self._emit(rc)
                    c = delta.get("content")
                    if c:
                        if first and not content_parts:
                            first = False
                            if self.stream:
                                bfn = self.display.get("content_begin")
                                if bfn is not None:
                                    bfn(in_reasoning)
                                else:
                                    self._emit("\n\033[0m" if in_reasoning else "\n")
                                self._phase("输出中…")
                        content_parts.append(c)
                        if self.stream:
                            cfn = self.display.get("content")
                            if cfn is not None:
                                cfn(c)
                            else:
                                self._emit(c)
                            self._tokens(down=len("".join(content_parts)))
                        if self.speech is not None:
                            self.speech(c)
                    for tc in delta.get("tool_calls") or []:
                        idx = tc.get("index", 0)
                        slot = tool_acc.setdefault(idx, {"id": None, "type": "function",
                                                         "function": {"name": "", "arguments": ""}})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]
            res.content = "".join(content_parts)
            res.reasoning = "".join(reason_parts)
            if tool_acc:
                res.tool_calls = [tool_acc[i] for i in sorted(tool_acc)]
        else:
            resp = self.client.chat(body, stream=False)
            res.usage = resp.get("usage")
            ch = (resp.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            res.content = msg.get("content") or ""
            res.reasoning = msg.get("reasoning_content") or ""
            res.tool_calls = [_clean_tool_call(t) for t in (msg.get("tool_calls") or [])]
            res.finish_reason = ch.get("finish_reason")
            res.title = CB.title_of(resp)
            refused, note = CB.refusal_of(resp)
            res.refusal = note if refused else None
            if self.speech is not None and res.content:
                self.speech(res.content)
        return res

    # -- assistant message construction -----------------------------------
    def _assistant_msg(self, res):
        msg = {"role": "assistant", "content": res.content or ""}
        with_tools = bool(self.registry.specs())
        # docs: 带 tools 时必须回传 reasoning_content（含无工具调用的一轮）
        if with_tools and res.reasoning:
            msg["reasoning_content"] = res.reasoning
        if res.tool_calls:
            msg["tool_calls"] = res.tool_calls
        return msg

    # -- full turn ---------------------------------------------------------
    def run(self, user_text=None, content=None):
        if content is None:
            content = user_text or ""
        # 用户元信息标记：紧挨在所属 user 消息之前，每轮一条，随历史一起回传
        if self.reminder is not None and content:
            self.messages.append(CB.reminder(location=self.reminder.get("location"),
                                             platform=self.reminder.get("platform") or "Web",
                                             language=self.reminder.get("language")))
        self.messages.append({"role": "user", "content": content})
        ledger_usage = []
        total = None
        rounds = 0
        title = None
        refusal = None
        try:
            while rounds < self.max_rounds:
                rounds += 1
                self._phase("请求模型中…" if rounds == 1 else f"第 {rounds} 轮…")
                res = self._round()
                if res.usage:
                    from .usage import normalize_usage
                    u = normalize_usage(res.usage, "chat")
                    ledger_usage.append(u)
                    total = merge_usage(total, u)
                if res.finish_reason == "insufficient_system_resource":
                    notice("系统推理资源不足，生成被打断。可稍后重试。")
                if res.title:
                    title = res.title
                if res.refusal:
                    refusal = res.refusal
                self.messages.append(self._assistant_msg(res))
                if not res.tool_calls:
                    if res.content and not self.stream:
                        bfn = self.display.get("block")
                        if bfn is not None:
                            bfn(res.content)
                        else:
                            self._emit(res.content)
                    if self.stream:
                        efn = self.display.get("stream_end")
                        if efn is not None:
                            efn()
                        else:
                            print()
                    if refusal:
                        notice(CB.REFUSAL_HINT)
                        if res.content:
                            notice("↑ 上面这段是被拒答的文本，前端应删除并以你自己的拒答文案替换。")
                    st = CB.safety_tokens(res.usage)
                    if st:
                        notice(f"其中安全审核消耗 {st} 输出 Token（照常计费）。")
                    return {"content": res.content, "reasoning": res.reasoning,
                            "usage": total, "rounds": rounds, "title": title,
                            "refusal": refusal,
                            "finish_reason": res.finish_reason}
                self._execute_tool_calls(res.tool_calls)
            notice(f"达到最大工具轮数 {self.max_rounds}，已停止。")
            return {"content": "", "usage": total, "rounds": rounds,
                    "finish_reason": "max_rounds"}
        except APIError as e:
            notice(f"API 错误: {e}")
            return {"content": "", "usage": total, "rounds": rounds, "error": str(e)}
        except KeyboardInterrupt:
            notice("已中断。")
            return {"content": "", "usage": total, "rounds": rounds, "error": "interrupt"}

    def _execute_tool_calls(self, tool_calls):
        for tc in tool_calls:
            name = (tc.get("function") or {}).get("name", "")
            raw_args = (tc.get("function") or {}).get("arguments") or "{}"
            call_id = tc.get("id") or f"call_{int(time.time()*1000)}"
            if self.stream:
                self._emit(f"\033[36m⚙ {name}({clip(raw_args, 160)})\033[0m\n")
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
                if not isinstance(args, dict):
                    raise ValueError("arguments 必须是 JSON 对象")
            except json.JSONDecodeError as e:
                out = f"ERROR: 模型给出的 arguments 不是合法 JSON ({e})。请重新生成，只输出 JSON。"
                self.messages.append({"role": "tool", "tool_call_id": call_id, "content": out})
                continue
            self._phase(f"工具 {name}…")
            out = self.registry.invoke(name, args, approve=self.approve,
                                       auto_approve=self.auto_approve)
            if self.stream:
                if isinstance(out, list):
                    # 内容块列表（如 read_image）：只显示文字部分，不把 base64 糊到屏幕上
                    text = " ".join(b.get("text", "") for b in out
                                    if isinstance(b, dict) and b.get("type") == "text")
                    n_img = sum(1 for b in out if isinstance(b, dict) and b.get("type") != "text")
                    shown = text or f"[{n_img} 个内容块]"
                    self._emit(f"\033[2m   → {clip(shown, 200)}\033[0m\n")
                else:
                    self._emit(f"\033[2m   → {clip(out, 200)}\033[0m\n")
            # Docs: tool message content may be str or content blocks (images allowed).
            self.messages.append({"role": "tool", "tool_call_id": call_id, "content": out})


def _clean_tool_call(t):
    """Non-streaming responses carry an `index` field; echo back only the spec."""
    out = {"id": t.get("id"), "type": t.get("type") or "function",
           "function": {"name": (t.get("function") or {}).get("name", ""),
                        "arguments": (t.get("function") or {}).get("arguments", "")}}
    return out


def merge_usage(a, b):
    if a is None:
        return dict(b) if b else None
    if not b:
        return a
    out = dict(a)
    for k in ("prompt", "hit", "miss", "completion", "reasoning", "total"):
        out[k] = out.get(k, 0) + b.get(k, 0)
    return out


def clip(s, n):
    s = str(s).replace("\n", " ⏎ ")
    return s if len(s) <= n else s[: n - 1] + "…"


def notice(msg):
    print(f"\033[33m{msg}\033[0m", file=sys.stderr)
