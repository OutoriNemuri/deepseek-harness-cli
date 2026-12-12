"""Token usage + cost accounting.

Prices from  api-docs.deepseek.com/zh-cn/quick_start/pricing  (元 / 1M tokens).
  deepseek-flash     hit 0.02/0.04   miss 1/2     out 4/8      (空闲/高峰)
  deepseek-v4-pro    hit 0.15/0.30   miss 4.5/9   out 13.5/27
高峰: 北京时间 周一至周五 (不含法定节假日) 9:00-12:00, 14:00-18:00；其余为空闲。
Search / Fetch: 5 元 / 1000 次成功请求 (Search 需 results 非空, Fetch 需返回正文).
"""
from __future__ import annotations

import datetime as _dt

PRICES = {
    "deepseek-flash": {"hit": (0.02, 0.04), "miss": (1.0, 2.0), "out": (4.0, 8.0)},
    "deepseek-v4-pro": {"hit": (0.15, 0.30), "miss": (4.5, 9.0), "out": (13.5, 27.0)},
}

CN_HOLIDAYS = {
    # 2026 (approximate; holiday calendar subject to official announcements)
    "2026-01-01", "2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20",
    "2026-04-04", "2026-04-05", "2026-04-06",
    "2026-05-01", "2026-05-02", "2026-05-03", "2026-05-04", "2026-05-05",
    "2026-06-19",
    "2026-09-25",
    "2026-10-01", "2026-10-02", "2026-10-03", "2026-10-04", "2026-10-05",
    "2026-10-06", "2026-10-07",
}
SEARCH_PRICE_PER_1K = 5.0
FETCH_PRICE_PER_1K = 5.0
# Speech (元): TTS 每 10,000 计费字符（汉字算 2）；ASR 每小时音频。刊例价 / 限时 5 折。
TTS_PRICE_PER_1K_BILLED = 0.30          # 3 元 / 10,000 字符
ASR_PRICE_PER_HOUR = 0.78


def beijing_now():
    return _dt.datetime.now(_dt.timezone(_dt.timedelta(hours=8)))


def is_peak(now=None):
    now = now or beijing_now()
    if now.weekday() >= 5:
        return False
    if now.strftime("%Y-%m-%d") in CN_HOLIDAYS:
        return False
    h = now.hour + now.minute / 60.0
    return (9 <= h < 12) or (14 <= h < 18)


def period_name(now=None):
    return "高峰" if is_peak(now) else "空闲"


def normalize_usage(usage, kind="chat"):
    """Accept chat / responses usage shapes -> uniform dict."""
    if not usage:
        return None
    u = dict(usage)
    if kind == "responses":
        inp = u.get("input_tokens") or 0
        cached = (u.get("input_tokens_details") or {}).get("cached_tokens") or 0
        out = u.get("output_tokens") or 0
        reasoning = (u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0
        return {"prompt": inp, "hit": cached, "miss": inp - cached,
                "completion": out, "reasoning": reasoning,
                "total": u.get("total_tokens") or inp + out}
    prompt = u.get("prompt_tokens") or 0
    completion = u.get("completion_tokens") or 0
    hit = u.get("prompt_cache_hit_tokens")
    if hit is None:
        hit = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    miss = u.get("prompt_cache_miss_tokens")
    if miss is None:
        miss = max(prompt - hit, 0)
    reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    return {"prompt": prompt, "hit": hit, "miss": miss, "completion": completion,
            "reasoning": reasoning, "total": u.get("total_tokens") or prompt + completion}


def cost(model, u, now=None, peak=None):
    """Return dict with hit/miss/out costs and total in 元."""
    if not u:
        return {"total": 0.0, "hit": 0.0, "miss": 0.0, "out": 0.0}
    p = PRICES.get(model) or PRICES["deepseek-flash"]
    idx = 1 if (is_peak(now) if peak is None else peak) else 0
    hit = u.get("hit", 0) / 1e6 * p["hit"][idx]
    miss = u.get("miss", 0) / 1e6 * p["miss"][idx]
    out = u.get("completion", 0) / 1e6 * p["out"][idx]
    return {"hit": hit, "miss": miss, "out": out, "total": hit + miss + out,
            "period": "高峰" if idx else "空闲", "model": model}


def fmt_int(n):
    return f"{n:,}"


def fmt_usage(u, model=None, now=None):
    if not u:
        return ""
    parts = [f"in {fmt_int(u['prompt'])} (hit {fmt_int(u['hit'])} / miss {fmt_int(u['miss'])})",
             f"out {fmt_int(u['completion'])}"]
    if u.get("reasoning"):
        parts.append(f"reasoning {fmt_int(u['reasoning'])}")
    parts.append(f"total {fmt_int(u['total'])}")
    line = " · ".join(parts)
    if model:
        c = cost(model, u, now)
        line += f"  ≈ ¥{c['total']:.6f} [{c['period']}]"
    return line


class UsageLedger:
    """Accumulates usage across one session / one agent run."""

    def __init__(self):
        self.requests = 0
        self.entries = []

    def add(self, model, u, label="chat"):
        if not u:
            return
        self.requests += 1
        self.entries.append({"model": model, "usage": u, "label": label})

    def summary(self):
        agg = {"prompt": 0, "hit": 0, "miss": 0, "completion": 0, "reasoning": 0, "total": 0}
        yuan = 0.0
        by_model = {}
        for e in self.entries:
            for k in agg:
                agg[k] += e["usage"].get(k, 0) or 0
            c = cost(e["model"], e["usage"])
            yuan += c["total"]
            bm = by_model.setdefault(e["model"], {"requests": 0, "total": 0, "cost": 0.0})
            bm["requests"] += 1
            bm["total"] += e["usage"].get("total", 0) or 0
            bm["cost"] += c["total"]
        return {"requests": self.requests, "tokens": agg, "cost": yuan,
                "by_model": by_model}
