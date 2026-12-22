"""情緒/精力狀態 → 取樣參數。同步純函式。"""
from __future__ import annotations


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _raw(o) -> dict:
    if o is None:
        return {}
    return o.raw() if hasattr(o, "raw") else dict(o)


def _over(state, key: str, threshold: float) -> float:
    """state.key 超過門檻的部分，正規化到 0..1（沒有這個屬性 = 0）。"""
    try:
        v = float(getattr(state, key))
    except (AttributeError, TypeError, ValueError):
        return 0.0
    return _clamp((v - threshold) / (1.0 - threshold), 0.0, 1.0)


def derive_params(cfg, char, state, plan: str, recent_catchphrase_rate: float = 0.0,
                  stop_names: list[str] = ()) -> dict:
    if plan in ("none", "react"):
        return {}
    s = _raw(cfg.get("sampling"))
    style = _raw(char.get("speech_style")) if char is not None else {}
    base = float(style.get("base_temperature") or s.get("base_temperature", 0.9))
    tmin, tmax = float(s.get("temp_min", 0.55)), float(s.get("temp_max", 1.25))
    mood = _clamp(float(state.mood), -1.0, 1.0)
    energy = _clamp(float(state.energy), 0.0, 1.0)
    social = _clamp(float(state.social), 0.0, 1.0)
    fatigue = 1.0 - energy
    arousal = energy * (0.4 + 0.6 * abs(mood))
    sadness = max(0.0, -mood)

    # v7 細部狀態（預設值時全部為 0 → 與舊行為完全相同）
    irrit = _over(state, "irritability", 0.5)
    stress = _over(state, "stress", 0.6)
    excite = _over(state, "excitement", 0.4)
    sleepy = _over(state, "sleepiness", 0.5)
    sick = _over(state, "sickness", 0.3)
    focus = _over(state, "focus", 0.6)
    playful = _over(state, "playful", 0.5)
    shy = _over(state, "shy", 0.5)
    relaxed = _over(state, "relaxed", 0.65)

    temperature = _clamp(base + 0.20 * arousal + 0.10 * mood - 0.25 * fatigue
                         + 0.15 * excite - 0.10 * irrit - 0.08 * stress - 0.05 * sleepy
                         + 0.10 * playful - 0.05 * relaxed, tmin, tmax)
    top_p = _clamp(0.95 - 0.10 * fatigue, 0.5, 1.0)
    presence = _clamp(0.1 + 0.3 * social * energy - 0.2 * sadness, 0.0, 0.5)
    freq = _clamp(0.3 + 0.2 * _clamp(recent_catchphrase_rate, 0.0, 1.0), 0.0, 2.0)

    mt = _raw(s.get("max_tokens")) or {"short": 40, "normal": 100, "deep": 250, "hard_cap": 350}
    cap = int(mt.get("hard_cap", 350))
    fallback = cap if plan == "letter" else mt.get("normal", 100)
    max_tokens = min(int(mt.get(plan, fallback)), cap)
    # 睏、不舒服、煩躁、壓力大、正在專心 → 話變少（最多砍 40%）
    shrink = _clamp(0.45 * sleepy + 0.4 * sick + 0.25 * irrit + 0.15 * stress + 0.2 * focus + 0.2 * shy, 0.0, 0.4)
    if shrink > 0 and plan != "letter":
        max_tokens = max(1, int(round(max_tokens * (1.0 - shrink))))

    stops: list[str] = []
    for n in stop_names:
        if n:
            stops += [f"\n{n}:", f"\n{n}："]
    stops.append("\n使用者")
    # 多數供應商 stop 上限 4 個；保留最前面的
    out = {
        "temperature": round(temperature, 3),
        "top_p": round(top_p, 3),
        "presence_penalty": round(presence, 3),
        "frequency_penalty": round(freq, 3),
        "max_tokens": max_tokens,
        "stop": stops[:4],
    }
    out.update(_raw(s.get("extra")))
    return out


def reasoning_for(cfg, purpose_kind: str) -> dict:
    r = _raw(cfg.get("reasoning"))
    v = r.get(purpose_kind)
    if v is None:
        return {"enabled": False}
    return dict(v)
