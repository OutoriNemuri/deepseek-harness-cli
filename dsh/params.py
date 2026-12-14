"""Parameter normalisation for the three API dialects.

Sources (api-docs.deepseek.com/zh-cn):
  guides/thinking_mode        thinking / reasoning_effort / output_config.effort
  guides/tool_calls           strict mode needs /beta, ChatCompletion insertion limits
  api/create-chat-completion  full request surface
  guides/safety               safety_check {"level": "high"}
  guides/conversation_title   title {"enabled": true}
  guides/latest_reminder      {"role": "latest_reminder", content: "<date>,<wd>,<loc>,<platform>,<lang>"}

思考强度（2026-12 实测，OpenAI / Anthropic / Responses 三种格式都接受）:
  reasoning_effort / output_config.effort / reasoning.effort 取值:
    none, minimal, low, medium, high, xhigh, ultra, max
  none 表示关闭思考模式；取其它非法值 API 返回 422 并列出这个枚举。
  官方文档的「映射表」把 minimal→low、medium/xhigh→high、ultra→max 折叠成 3 档，
  但接口本身按传入值区分（实测同一题的 reasoning_tokens 随档位变化），所以这里原样透传。
"""
from __future__ import annotations

EFFORT_LEVELS = ["minimal", "low", "medium", "high", "xhigh", "max", "ultra"]
DEFAULT_EFFORT = "high"

MODELS = {
    "deepseek-flash": {
        "name": "DeepSeek-V4.1-Flash",
        "context_window": 1048576,
        "max_output_tokens": 393216,
        "vision": True,
        "effort_levels": EFFORT_LEVELS,
        "default_effort": DEFAULT_EFFORT,
    },
    "deepseek-v4-pro": {
        "name": "DeepSeek-V4-Pro",
        "context_window": 1048576,
        "max_output_tokens": 393216,
        "vision": False,
        "effort_levels": EFFORT_LEVELS,
        "default_effort": DEFAULT_EFFORT,
    },
}

ALIASES = {
    "deepseek-v4-flash": "deepseek-flash",
    "deepseek-v4-flash-vision-exp": "deepseek-flash",
    "flash": "deepseek-flash",
    "v4-pro": "deepseek-v4-pro",
    "pro": "deepseek-v4-pro",
    "v4": "deepseek-v4-pro",
}

EFFORT_MAP = {lv: lv for lv in EFFORT_LEVELS}
EFFORT_MAP.update({"none": "none", "off": "none", "disabled": "none",
                   "min": "minimal", "xh": "xhigh"})

DEFAULT_MAX_TOKENS_THINKING = 64 * 1024
DEFAULT_MAX_TOKENS_NOTHINKING = 8 * 1024
DEFAULT_MAX_TOKENS_THINKING_MAX = 128 * 1024
MAX_OUTPUT = 393216


def canonical_model(name: str) -> str:
    n = (name or "deepseek-flash").strip().lower()
    return ALIASES.get(n, n)


def map_effort(value) -> str:
    """规范化思考强度；非法值抛 ValueError（比等 API 返回 422 更早、更清楚）。"""
    if value is None:
        return DEFAULT_EFFORT
    raw = str(value).strip().lower()
    if raw in EFFORT_MAP:
        return EFFORT_MAP[raw]
    raise ValueError("思考强度需为 " + "/".join(["none"] + EFFORT_LEVELS) + f"，收到 {value!r}")


def resolve_thinking(effort=None, thinking=None):
    """Return (enabled: bool, effort: str|None)."""
    if thinking is not None:
        thinking = str(thinking).lower()
        if thinking in ("disabled", "off", "false", "0", "none"):
            return False, None
        if thinking in ("enabled", "on", "true", "1"):
            if effort is None or str(effort).lower() == "none":
                return True, None  # server default (high)
            return True, map_effort(effort)
        raise ValueError(f"thinking 取值需为 enabled/disabled，收到 {thinking!r}")
    if effort is not None:
        e = str(effort).lower()
        if e == "none":
            return False, None
        return True, map_effort(e)
    return True, None  # docs: 思考模式默认打开，effort 默认 high


def default_max_tokens(enabled: bool, effort: str | None) -> int:
    if not enabled:
        return DEFAULT_MAX_TOKENS_NOTHINKING
    if effort in ("max", "ultra"):
        return DEFAULT_MAX_TOKENS_THINKING_MAX
    return DEFAULT_MAX_TOKENS_THINKING


def normalize_finish(reason):
    return reason or "stop"


class RequestBuilder:
    """Turns CLI-ish options into the exact JSON body for a dialect."""

    def __init__(self, model="deepseek-flash", stream=True, effort=None,
                 thinking=None, max_tokens=None, temperature=None, top_p=None,
                 stop=None, tools=None, tool_choice=None, response_format=None,
                 user_id=None, logprobs=None, top_logprobs=None,
                 stream_include_usage=False, strict=False,
                 safety_check=None, title_enabled=False):
        self.model = canonical_model(model)
        self.stream = stream
        self.thinking_enabled, self.effort = resolve_thinking(effort, thinking)
        self.max_tokens = max_tokens or default_max_tokens(self.thinking_enabled, self.effort)
        self.temperature = temperature
        self.top_p = top_p
        self.stop = stop
        self.tools = tools
        self.tool_choice = tool_choice
        self.response_format = response_format
        self.user_id = user_id
        self.logprobs = logprobs
        self.top_logprobs = top_logprobs
        self.stream_include_usage = stream_include_usage
        self.strict = strict
        self.safety_check = safety_check      # None / "high"
        self.title_enabled = bool(title_enabled)

    # -- model facts -------------------------------------------------------
    @property
    def spec(self):
        return MODELS.get(self.model, {})

    @property
    def vision(self):
        return bool(self.spec.get("vision"))

    def validate(self):
        errs = []
        if self.spec and not 1 <= int(self.max_tokens) <= MAX_OUTPUT:
            errs.append(f"max_tokens 需在 1～{MAX_OUTPUT} 之间")
        if self.temperature is not None:
            if not 0 <= float(self.temperature) <= 2:
                errs.append("temperature 需在 [0, 2] 之间")
        if self.top_p is not None:
            if not 0 < float(self.top_p) <= 1:
                errs.append("top_p 需在 (0, 1] 之间")
        if self.top_logprobs is not None:
            if not 0 <= int(self.top_logprobs) <= 20:
                errs.append("top_logprobs 需在 [0, 20] 之间")
            elif not self.logprobs:
                errs.append("指定 top_logprobs 时 logprobs 必须为 true")
        if isinstance(self.stop, list) and len(self.stop) > 16:
            errs.append("stop 列表最多 16 个字符串")
        if self.tools and self.thinking_enabled:
            tc = self.tool_choice
            forced = tc == "required" or (isinstance(tc, dict))
            if forced:
                errs.append("思考模式下不支持 tool_choice=required 或指定具体 tool（请先关闭思考模式）")
        if self.strict and not self.tools:
            errs.append("strict 模式需同时提供 tools")
        if self.safety_check not in (None, "high"):
            errs.append("safety_check 只能是 low 或 high")
        if self.safety_check and self.tool_choice in ("required",) or (
                self.safety_check and isinstance(self.tool_choice, dict)):
            errs.append("单独使用 safety_check 时 tool_choice 只能是 auto 或 none")
        if self.title_enabled and not self.stream_include_usage:
            pass  # 标题在最后一个 chunk 的 delta 里，非流式在 message.title；
        return errs

    def _common(self):
        b = {"model": self.model, "max_tokens": int(self.max_tokens)}
        if self.temperature is not None:
            b["temperature"] = float(self.temperature)
        if self.top_p is not None:
            b["top_p"] = float(self.top_p)
        if self.stop:
            b["stop"] = self.stop
        if self.logprobs:
            b["logprobs"] = True
            if self.top_logprobs is not None:
                b["top_logprobs"] = int(self.top_logprobs)
        return b

    def _tools_chat(self):
        if not self.tools:
            return None
        out = []
        for t in self.tools:
            if t.get("type") != "function":
                out.append(t)
                continue
            fn = dict(t.get("function") or {})
            if self.strict:
                fn["strict"] = True
                fn["parameters"] = to_strict_schema(fn.get("parameters") or
                                                   {"type": "object", "properties": {}})
            out.append({"type": "function", "function": fn})
        return out

    # -- Chat Completions --------------------------------------------------
    def chat(self, messages, stream=None, extra_body=None):
        b = self._common()
        b["messages"] = messages
        if self.stream if stream is None else stream:
            b["stream"] = True
        # thinking switch: {"thinking": {"type": ...}} + reasoning_effort
        b["thinking"] = {"type": "enabled" if self.thinking_enabled else "disabled"}
        if self.thinking_enabled and self.effort:
            b["reasoning_effort"] = self.effort
        tools = self._tools_chat()
        if tools:
            b["tools"] = tools
            if self.tool_choice:
                b["tool_choice"] = self.tool_choice
        if self.response_format:
            b["response_format"] = self.response_format
        if self.user_id:
            b["user_id"] = self.user_id
        if b.get("stream") and self.stream_include_usage:
            b["stream_options"] = {"include_usage": True}
        if self.safety_check:
            b["safety_check"] = {"level": self.safety_check}
        if self.title_enabled:
            b["title"] = {"enabled": True}
        if extra_body:
            b.update(extra_body)
        return b

    def chat_needs_beta(self):
        return bool(self.strict)

    # -- Anthropic ---------------------------------------------------------
    def anthropic(self, messages, system=None, stream=None, extra_body=None):
        b = {"model": self.model, "max_tokens": int(self.max_tokens), "messages": messages}
        if system:
            b["system"] = system
        if self.stream if stream is None else stream:
            b["stream"] = True
        if self.temperature is not None:
            b["temperature"] = float(self.temperature)
        if self.top_p is not None:
            b["top_p"] = float(self.top_p)
        if self.stop:
            b["stop_sequences"] = self.stop if isinstance(self.stop, list) else [self.stop]
        # {"reasoning": {"effort": ...}} / {"output_config": {"effort": ...}}
        if self.thinking_enabled:
            b["reasoning"] = {"effort": self.effort or "high"}
            b["output_config"] = {"effort": self.effort or "high"}
        else:
            b["reasoning"] = {"effort": "none"}
        if self.tools:
            b["tools"] = [dict(name=t["function"]["name"],
                               description=t["function"].get("description", ""),
                               input_schema=t["function"].get("parameters") or {"type": "object", "properties": {}})
                          for t in self.tools]
            if self.tool_choice:
                tc = self.tool_choice
                if isinstance(tc, dict):
                    b["tool_choice"] = {"type": "tool",
                                        "name": tc.get("function", {}).get("name") or tc.get("name")}
                else:
                    b["tool_choice"] = {"type": {"none": "none", "auto": "auto",
                                                 "required": "any"}.get(tc, "auto")}
        if self.user_id:
            b["metadata"] = {"user_id": self.user_id}
        if self.safety_check:
            b["safety_check"] = {"level": self.safety_check}
        if self.title_enabled:
            b["title"] = {"enabled": True}
        if extra_body:
            b.update(extra_body)
        return b

    # -- Responses ---------------------------------------------------------
    def responses(self, input_, instructions=None, stream=None, extra_body=None):
        b = {"model": self.model, "input": input_}
        if instructions:
            b["instructions"] = instructions
        if self.stream if stream is None else stream:
            b["stream"] = True
        b["max_output_tokens"] = int(self.max_tokens)
        if self.temperature is not None:
            b["temperature"] = float(self.temperature)
        if self.top_p is not None:
            b["top_p"] = float(self.top_p)
        b["reasoning"] = ({"effort": self.effort or "high"} if self.thinking_enabled
                          else {"effort": "none"})
        if self.tools:
            b["tools"] = self._tools_chat()
            if self.tool_choice:
                tc = self.tool_choice
                if isinstance(tc, dict):
                    b["tool_choice"] = {"type": "function",
                                        "name": tc.get("function", {}).get("name")}
                else:
                    b["tool_choice"] = tc
        if self.user_id:
            b["user"] = self.user_id
        if self.safety_check:
            b["safety_check"] = {"level": self.safety_check}
        if self.title_enabled:
            b["title"] = {"enabled": True}
        if extra_body:
            b.update(extra_body)
        return b


def text_of(content):
    """Flatten OpenAI content (str | list of blocks) to displayable text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for block in content:
            if isinstance(block, str):
                out.append(block)
            elif isinstance(block, dict):
                if block.get("type") in ("text", "input_text", "output_text"):
                    out.append(block.get("text") or "")
                elif block.get("type") == "image_url":
                    out.append(f"[image {str(block.get('image_url'))[:80]}]")
                elif block.get("type") == "file":
                    out.append(f"[file {block.get('file_id') or 'inline'}]")
            elif isinstance(block, dict) and hasattr(block, "text"):
                out.append(getattr(block, "text") or "")
            else:
                out.append(str(block))
        return "".join(out)
    return str(content)


# -- strict mode helpers ---------------------------------------------------
# Docs: "每个 object 的所有属性均需设置为 required，且 additionalProperties 必须为 false"
def to_strict_schema(schema, defs_key="$def"):
    """Recursively make a JSON Schema satisfy DeepSeek strict requirements."""
    if not isinstance(schema, dict):
        return schema
    out = {}
    for k, v in schema.items():
        if k in ("properties",) and isinstance(v, dict):
            out[k] = {pk: to_strict_schema(pv, defs_key) for pk, pv in v.items()}
        elif k in ("items", "anyOf", "oneOf", "allOf", defs_key, "$defs") and isinstance(v, (dict, list)):
            if isinstance(v, list):
                out[k] = [to_strict_schema(i, defs_key) for i in v]
            else:
                out[k] = {ik: to_strict_schema(iv, defs_key) for ik, iv in v.items()} \
                    if k in (defs_key, "$defs") else to_strict_schema(v, defs_key)
        else:
            out[k] = v
    if out.get("type") == "object" or "properties" in out:
        if "properties" in out:
            out["required"] = list(out["properties"].keys())
        out["additionalProperties"] = False
    return out
