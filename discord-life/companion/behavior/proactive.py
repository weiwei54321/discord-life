"""主動訊息用的純函式（decide.py 會用到）。"""
from __future__ import annotations

import math

KINDS = ("good_morning", "good_night", "follow_up", "share_life", "miss_you", "special_day")

KIND_HINTS = {
    "good_morning": "你想主動跟對方說早安，隨口一句就好，不要長篇大論。",
    "good_night": "你想主動跟對方道晚安，簡短自然。",
    "follow_up": "你想起對方之前提過的一件事，順口關心一下後續（用自己的話問，像剛好想到）。",
    "share_life": "你想主動分享今天自己遇到的一件小事，像隨手傳訊息一樣。",
    "miss_you": "你有點想對方，主動傳一句，不要太肉麻，也不要責怪對方沒找你。",
    "special_day": "今天是個特別的日子，你想主動跟對方說一聲祝福或打個招呼，用自己的口氣，簡短自然。",
}


def _to_minutes(hhmm: str) -> int:
    h, m = str(hhmm).split(":")
    return int(h) * 60 + int(m)


def in_quiet_hours(minutes_of_day: float, start: str, end: str) -> bool:
    """start/end 為 HH:MM，可跨午夜。start==end 視為沒有安靜時段。"""
    s, e = _to_minutes(start), _to_minutes(end)
    m = minutes_of_day % 1440
    if s == e:
        return False
    if s < e:
        return s <= m < e
    return m >= s or m < e


def hazard_probability(score: float, lambda_per_hour: float, dt_minutes: float, gain: float = 3.0) -> float:
    """p = 1 - exp(-λ·dt)，λ = lambda_per_hour × score × gain。"""
    lam = max(0.0, lambda_per_hour) * max(0.0, score) * gain
    return 1.0 - math.exp(-lam * dt_minutes / 60.0)
