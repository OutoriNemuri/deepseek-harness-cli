#!/usr/bin/env python3
"""判断当前是否处于 DeepSeek API 高峰时段（北京时间）。

用法:
    python3 peak.py            # 判定当前时刻
    python3 peak.py --json     # 机器可读输出
    python3 peak.py --at "2026-10-26 09:30"   # 判定指定时刻

退出码: 0 = 空闲, 3 = 高峰
"""
import argparse
import datetime as dt
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dsh.usage import CN_HOLIDAYS, beijing_now, is_peak  # noqa: E402

PEAK_WINDOWS = [(9, 12), (14, 18)]


def label(now):
    return "PEAK" if is_peak(now) else "IDLE"


def next_change(now):
    """返回下一个状态切换时刻（北京时间）。"""
    for step in range(0, 60 * 24 * 8, 15):  # 每 15 分钟探测一次，最多 8 天
        t = now + dt.timedelta(minutes=step)
        if is_peak(t) != is_peak(now):
            return t
    return None


def describe(now):
    peak = is_peak(now)
    weekday = "一二三四五六日"[now.weekday()]
    return {
        "beijing_time": now.strftime("%Y-%m-%d %H:%M:%S"),
        "weekday": f"周{weekday}",
        "is_peak": peak,
        "period": "高峰" if peak else "空闲",
        "price_multiplier": 1.0 if peak else 0.5,
        "peak_windows": "周一至周五 09:00-12:00, 14:00-18:00（不含法定节假日）",
        "holiday": now.strftime("%Y-%m-%d") in CN_HOLIDAYS,
        "next_change": (next_change(now).strftime("%Y-%m-%d %H:%M") if next_change(now) else None),
    }


def main():
    ap = argparse.ArgumentParser(description="DeepSeek 高峰/空闲时段判定（北京时间）")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--at", help='指定时刻，如 "2026-10-26 09:30"')
    a = ap.parse_args()

    if a.at:
        try:
            now = dt.datetime.strptime(a.at, "%Y-%m-%d %H:%M").replace(
                tzinfo=dt.timezone(dt.timedelta(hours=8)))
        except ValueError:
            print('时间格式错误，应为 "YYYY-MM-DD HH:MM"', file=sys.stderr)
            return 2
    else:
        now = beijing_now()

    info = describe(now)
    if a.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        print(f"{label(now)}  {info['beijing_time']} {info['weekday']}  (北京时间)")
        if info["next_change"]:
            nxt = "空闲" if info["is_peak"] else "高峰"
            print(f"      → {info['next_change']} 转为{nxt}")
        print(f"      单价系数 {info['price_multiplier']}x")
    return 3 if info["is_peak"] else 0


if __name__ == "__main__":
    sys.exit(main())
