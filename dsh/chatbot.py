"""Chatbot-layer request features: 用户元信息标记, 拒答处理, 安全审查计费.

  guides/latest_reminder  {"role": "latest_reminder", "content": "<date>,<weekday>,<location>,<platform>,<language>"}
  guides/safety           safety_check {"level": "high"} → 拒答 (Chat: stop_reason="refusal" / refusal 字段)
  guides/conversation_title  title {"enabled": true} → delta.title / message.title

只有 Chat Completions 与 Messages 支持 latest_reminder；Responses API 不支持。
"""
from __future__ import annotations

import os
import sys

from .usage import beijing_now

WEEKDAYS_ZH = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
WEEKDAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# 语言名用该语言自身书写（文档要求），按前缀匹配系统 locale
LANG_NAMES = {
    "zh-hans": "中文", "zh-hant": "简体中文", "zh": "中文",
    "en": "English", "ja": "日本語", "ko": "한국어", "ar": "العربية",
    "yue-hant": "粵語", "yue": "粵語", "fr": "Français", "de": "Deutsch",
    "es": "Español", "pt": "Português", "ru": "Русский", "it": "Italiano",
    "th": "ไทย", "vi": "Tiếng Việt", "id": "Bahasa Indonesia", "ms": "Bahasa Melayu",
}

REFUSAL_HINT = ("响应被内容安全策略拒绝（refusal）。开启 safety_check=high 时，"
                "服务端会在输出结束后再做一次审核，已下发的文本无法撤回——"
                "请删除已展示的内容并换成自己的拒答文案。")


def language_name(tag=None):
    """把 zh-Hans-CN / en-CN 这类 locale 归一成文档要求的语言自称。"""
    tag = (tag or os.environ.get("DSH_LANG") or
           os.environ.get("LANG") or "").lower().replace("_", "-")
    if not tag:
        return "中文"
    parts = tag.split("-")
    for n in (3, 2, 1):
        key = "-".join(parts[:n])
        if key in LANG_NAMES:
            return LANG_NAMES[key]
    return "中文"


def is_cjk_lang(name):
    return name in ("中文", "粵語", "日本語", "한국어")


def reminder(now=None, location=None, platform="Web", language=None):
    """2026-11-15,星期日,上海,Web,中文"""
    now = now or beijing_now()
    lang = language or language_name()
    wd = WEEKDAYS_ZH[now.weekday()] if is_cjk_lang(lang) else WEEKDAYS_EN[now.weekday()]
    loc = "" if location is None else location
    content = f"{now:%Y-%m-%d},{wd},{loc},{platform},{lang}"
    return {"role": "latest_reminder", "content": content}


def normalize_location(location):
    """配置文件里的值：空串 / None / auto 都视为"不提供"。"""
    if location is None:
        return None
    loc = str(location).strip()
    if loc.lower() in ("", "auto", "none", "unknown"):
        return None
    return loc


def check_reminder_message(msg, nxt=None):
    """返回错误说明或 None（客户端预检，避免一次必然 400 的请求）。"""
    content = msg.get("content")
    if not isinstance(content, str):
        return "latest_reminder 的 content 必须是字符串（否则 422）"
    fields = content.split(",")
    if len(fields) < 5:
        return ("latest_reminder 需 5 个逗号分隔字段：<date>,<weekday>,<location>,"
                "<platform>,<language>，形如 2026-11-15,星期日,上海,Web,中文")
    date = fields[0].strip()
    if len(date) != 10 or date[4] != "-" or date[7] != "-" or not date.replace("-", "").isdigit():
        return f"latest_reminder 的日期 {date!r} 需为 YYYY-MM-DD"
    if nxt is not None and nxt.get("role") != "user":
        return "latest_reminder 后面必须紧跟一条 user 消息"
    return None


def validate_messages(messages):
    """整表预检：role 合法 + reminder 位置。返回错误列表。"""
    errs = []
    for i, m in enumerate(messages or []):
        if m.get("role") != "latest_reminder":
            continue
        nxt = messages[i + 1] if i + 1 < len(messages) else None
        e = check_reminder_message(m, nxt)
        if e:
            errs.append(f"messages[{i}]：{e}")
            break
    return errs


def refusal_of(resp):
    """非流式：返回 (是否拒答, 说明)。"""
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    stop = ch.get("finish_reason")
    note = msg.get("refusal")
    if stop == "refusal" or note:
        return True, note or REFUSAL_HINT
    return False, None


def title_of(resp):
    ch = (resp.get("choices") or [{}])[0]
    return ((ch.get("message") or {}).get("title")
            or (resp.get("title")) or None)


def chunk_title(chunk):
    """流式：最后一个 chunk 的 delta.title。"""
    for ch in chunk.get("choices") or []:
        t = (ch.get("delta") or {}).get("title")
        if t:
            return t
    return chunk.get("title")


def chunk_refusal(chunk):
    for ch in chunk.get("choices") or []:
        d = ch.get("delta") or {}
        if d.get("refusal"):
            return d["refusal"]
        if ch.get("finish_reason") == "refusal":
            return REFUSAL_HINT
    return None


def safety_tokens(usage):
    """审核 Token 计在输出里，单独列在 completion_tokens_details.safety_tokens。"""
    details = (usage or {}).get("completion_tokens_details") or {}
    return details.get("safety_tokens") or 0


def inject_into_system(system, location=None, platform="Web", language=None):
    """Chatbot 前端会在 system 里告诉模型"今天几号、你在哪"。

    latest_reminder 是 API 的官方做法，但模型不一定据此推断日期；
    所以同时把日期写进 system（与网页端一致），两者不冲突。
    """
    from .usage import beijing_now
    now = beijing_now()
    lang = language or language_name()
    wd = WEEKDAYS_ZH[now.weekday()] if is_cjk_lang(lang) else WEEKDAYS_EN[now.weekday()]
    loc = f"，用户所在地：{location}" if location else ""
    # 不加句号，让追加后与原有 system 的句读自然衔接（模型会把这行复述出来）
    line = f"当前日期为 {now:%Y-%m-%d}，{wd}，北京时间{loc}"
    base = (system or "").rstrip()
    return (base + "\n" if base else "") + line


def warn(msg):
    print(msg, file=sys.stderr)
