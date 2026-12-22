"""回不回、何時回、插不插話、要不要主動找人。"""
from __future__ import annotations

import math

from companion.behavior.proactive import KINDS, in_quiet_hours, hazard_probability  # noqa: F401
from companion.types import Activity, Appraisal, CharacterState, Obj, Relationship, Timing


def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _bcfg(cfg, key, default):
    b = cfg.get("behavior") if cfg is not None else None
    return b.get(key, default) if b is not None else default


def _over(state, key: str, threshold: float) -> float:
    """v7 細部狀態超過門檻的部分（0..1 正規化）；沒有該屬性（舊物件/假物件）= 0。預設值都低於門檻 → 行為不變。"""
    try:
        v = float(getattr(state, key))
    except (AttributeError, TypeError, ValueError):
        return 0.0
    return _clamp((v - threshold) / (1.0 - threshold))


def _lognormal(rng, median: float, sigma: float) -> float:
    return median * math.exp(rng.gauss(0.0, sigma))


def reply_delay(activity: Activity, state: CharacterState, rel: Relationship, appraisal: Appraisal, rng, cfg) -> float | None:
    """回傳秒數；None = 睡覺中，需延後到 activity.wake_at。"""
    if appraisal.distress_level >= 0.7:
        return rng.uniform(1.0, 5.0)
    if activity.name == "sleep":
        return None
    aff = _clamp(rel.affection / 100.0)
    scale = float(_bcfg(cfg, "reply_delay_scale", 1.0))
    energy = _clamp(state.energy)
    if activity.name == "free":
        d = _lognormal(rng, 7.0, 0.6)
        d = _clamp(d, 1.0, 60.0)
    else:
        median = 90.0 + 1500.0 * (1.0 - _clamp(activity.availability))
        d = _clamp(_lognormal(rng, median, 0.7), 30.0, 3600.0)
        d *= 1.0 + 0.8 * _over(state, "focus", 0.5)   # 正專心做事 → 更晚才看手機
    d *= (1.0 - 0.4 * aff) * (1.0 + 0.3 * (1.0 - energy)) * scale
    if appraisal.reply_need == "short":
        d *= 0.8
    return max(1.0, d)


# ---------------------------------------------------------------------------
# 回覆時機（now / soon / late / very_late）
# ---------------------------------------------------------------------------
TIERS = ("now", "soon", "late", "very_late")
_EMOTION_KW = ("sad", "anx", "depress", "難過", "傷心", "悲", "焦慮", "焦躁", "不安", "緊張", "害怕", "恐慌",
               "崩潰", "沮喪", "憂鬱", "哭", "絕望", "孤單", "委屈", "壓力", "低落")
_STRONG_FORCED = ("crisis", "distress", "emotion", "owner_cmd", "deep")   # 排程中又來這類訊息 → 立刻接手回覆

TIMING_DEFAULTS = {"late_enabled": True, "max_late_per_day": 6, "late_hours_max": 3,
                   "min_gap_between_late_min": 45, "stale_drop_hours": 6,
                   "continuous_window_min": 10}


def timing_cfg(cfg):
    """behavior.timing 區塊；沒有這個區塊 = 舊行為（pipeline 用 reply_delay，永不延後）。"""
    b = cfg.get("behavior") if cfg is not None else None
    return b.get("timing") if b is not None else None


def _tc(cfg, key, default=None):
    t = timing_cfg(cfg)
    d = TIMING_DEFAULTS.get(key) if default is None else default
    return t.get(key, d) if t is not None else d


def reply_style(char) -> dict:
    """角色的 reply_style（promptness / late_rate / ack_when_late / ack_phrases / ack_emojis）；缺的用 temperament 推。"""
    raw = char.get("reply_style") if char is not None else None
    rs = dict(raw.raw() if isinstance(raw, Obj) else (raw or {}))
    if "promptness" not in rs:
        t = char.get("temperament") if char is not None else None
        soc = t.get("sociability", 0.5) if t is not None else 0.5
        rs["promptness"] = 0.35 + 0.4 * float(soc)
    rs.setdefault("late_rate", 0.12)
    rs.setdefault("ack_when_late", 0.5)
    return rs


def is_continuous(cfg, ctx: dict) -> bool:
    """硬規則：角色在這個對話串的最後一則訊息（含上一次晚回、主動訊息）在 continuous_window_min 內 → 連續對話，不准晚回。"""
    if ctx.get("continuous"):
        return True
    gap = ctx.get("heat_gap_s")
    return gap is not None and gap <= float(_tc(cfg, "continuous_window_min", 10)) * 60.0


def _is_question(text: str) -> bool:
    return ("?" in text or "？" in text) and len(text.strip()) >= 4


def timing_probs(activity: Activity, state: CharacterState, rel: Relationship, appraisal: Appraisal, cfg,
                 context: dict | None = None) -> tuple[dict, str, list[str], float]:
    """純函式：回傳（各 tier 機率, forced 原因, 理由清單, 變異倍率）。forced 非空時只會落在 now/soon（機率已設好）。"""
    ctx = context or {}
    char = ctx.get("char")
    rs = reply_style(char)
    reasons: list[str] = []
    text = str(ctx.get("batch_text") or "")
    emo = (appraisal.user_emotion or "").lower()

    # ---- 強制 now / soon
    forced, p_now = "", 1.0
    if ctx.get("force"):
        forced, p_now = str(ctx["force"]), 1.0
    elif appraisal.distress_level >= 0.5:
        forced, p_now = "distress", 0.85
    elif any(k in emo for k in _EMOTION_KW):
        forced, p_now = "emotion", 0.85
    elif appraisal.reply_need == "deep" and appraisal.intensity >= 0.5:
        forced, p_now = "deep", 0.6
    elif appraisal.needs_tool and ctx.get("tool_enabled", True):
        forced, p_now = "tool", 0.9
    elif rel.longing >= 0.6 and (ctx.get("silence_s") is None or ctx.get("silence_s", 0) > 3600):
        forced, p_now = "waiting", 1.0
    elif _is_question(text):
        forced, p_now = "question", 0.7
    if forced:
        reasons.append(f"forced:{forced}")
        return ({"now": p_now, "soon": 1.0 - p_now, "late": 0.0, "very_late": 0.0}, forced, reasons, 1.0)

    # ---- 一般機率
    prompt = _clamp(float(rs["promptness"]))
    late_rate = _clamp(float(rs["late_rate"]))
    m = (1.0 - prompt) / 0.4
    m *= _clamp(1.0 + 1.5 * (0.6 - state.energy), 0.35, 2.5)
    m *= _clamp(1.0 + 1.2 * (0.5 - state.social), 0.4, 2.0)
    m *= 1.0 + 0.5 * max(0.0, -state.mood) - 0.2 * max(0.0, state.mood)
    m *= 1.0 - 0.6 * _clamp((rel.affection - 20.0) / 80.0)
    m *= 1.0 - 0.7 * _clamp(rel.longing)
    if rel.longing >= 0.7:
        m *= 0.3
        reasons.append("longing")
    # v7：無聊/寂寞 → 回得快；專注 → 回得慢
    bored_lonely = max(_over(state, "boredom", 0.4), _over(state, "loneliness", 0.4))
    if bored_lonely > 0:
        m *= 1.0 - 0.5 * bored_lonely
        reasons.append("bored_or_lonely")
    focus = _over(state, "focus", 0.5)
    if focus > 0:
        m *= 1.0 + 1.0 * focus
        reasons.append("focused")
    hour = ctx.get("local_hour")
    night = hour is not None and (hour >= 23 or hour < 6)
    sleepy = _over(state, "sleepiness", 0.5)
    if hour is not None:
        if night:
            m *= 1.8 * (1.0 + 1.5 * sleepy)   # 深夜又很睏 → 更容易晚回（睡著了）
            reasons.append("night")
            if sleepy > 0:
                reasons.append("sleepy")
        elif hour >= 22:
            m *= 1.3 * (1.0 + 0.8 * sleepy)
    heat = ctx.get("heat_gap_s")
    hot = heat is not None and heat <= 180.0
    sigma_mult = 1.0
    if hot:
        m *= 0.1
        reasons.append("hot")
    elif ctx.get("silence_s") is None or ctx.get("silence_s", 0) > 3 * 3600:
        m *= 1.2
        sigma_mult = 1.3
        reasons.append("after_silence")
    if ctx.get("last_assistant_question"):
        m *= 0.3
        reasons.append("answering_question")
    m *= 1.0 - 0.8 * _clamp(appraisal.intensity)
    temp = char.get("temperament") if char is not None else None
    if temp is not None and temp.get("attachment", "") == "anxious":
        m *= 0.8
    tension = _clamp(float(ctx.get("tension") or 0.0))   # 吵架張力（pipeline 已套用 distress 安全規則；forced 路徑不會走到這裡）
    if tension > 0:
        m *= 1.0 + 1.0 * tension
        reasons.append("tension")

    late_ok = bool(_tc(cfg, "late_enabled", True))
    if is_continuous(cfg, ctx):
        late_ok = False
        reasons.append("continuous")
    if late_ok and ctx.get("late_today", 0) >= int(_tc(cfg, "max_late_per_day", 6)):
        late_ok = False
        reasons.append("late_cap")
    gap = ctx.get("since_last_late_s")
    if late_ok and gap is not None and gap < float(_tc(cfg, "min_gap_between_late_min", 45)) * 60.0:
        late_ok = False
        reasons.append("late_gap")
    late_total = _clamp(late_rate * m, 0.0, 0.85) if late_ok else 0.0
    vl_share = 0.3 if (night and (state.energy < 0.4 or sleepy > 0.4)) else 0.2
    if float(_tc(cfg, "late_hours_max", 3)) < 1.0:
        vl_share = 0.0
    vl = late_total * vl_share
    late = late_total - vl
    sfac = _clamp(1.0 + 1.0 * (0.6 - state.energy), 0.5, 1.8) * (1.0 - 0.5 * _clamp(rel.longing))
    sfac *= _clamp((1.0 - prompt) / 0.4, 0.15, 2.5)
    if hot:
        sfac *= 0.6
    soon_share = _clamp(0.28 * sfac, 0.02, 0.7)
    rest = 1.0 - late_total
    soon = rest * soon_share
    return ({"now": rest - soon, "soon": soon, "late": late, "very_late": vl}, "", reasons, sigma_mult)


def _tier_delay(tier: str, rng, cfg, sigma_mult: float = 1.0, short: bool = False) -> float:
    if tier == "now":
        d = _clamp(_lognormal(rng, 9.0, 0.6 * sigma_mult), 3.0, 40.0)
        d *= 0.8 if short else 1.0
    elif tier == "soon":
        d = _clamp(_lognormal(rng, 150.0, 0.5 * sigma_mult), 60.0, 300.0)
    elif tier == "late":
        d = _clamp(_lognormal(rng, 1200.0, 0.5 * sigma_mult), 480.0, 2700.0)
    else:
        hi = min(10800.0, float(_tc(cfg, "late_hours_max", 3)) * 3600.0)
        lo = min(3600.0, hi)
        d = _clamp(_lognormal(rng, 5400.0, 0.35 * sigma_mult), lo, hi)
    if tier in ("now", "soon"):
        d *= float(_bcfg(cfg, "reply_delay_scale", 1.0))
    return max(1.0, d)


def plan_reply_timing(activity: Activity, state: CharacterState, rel: Relationship, appraisal: Appraisal, rng, cfg,
                      context: dict | None = None) -> Timing:
    """決定這則訊息「什麼時候」回。只用傳入的 rng。

    context（皆選用）：char, local_hour, heat_gap_s（距上一則角色訊息的秒數，None=沒有）, silence_s（距上一則任何訊息）,
    last_assistant_question, batch_text, late_today, since_last_late_s, force（原因字串）, tool_enabled。
    """
    ctx = context or {}
    if appraisal.distress_level >= 0.7:
        return Timing("now", rng.uniform(1.0, 5.0), forced="crisis", reasons=["crisis"])
    if activity.name != "free":
        d = reply_delay(activity, state, rel, appraisal, rng, cfg)
        if d is None:
            return Timing("sleep", None, reasons=["sleeping"])
        return Timing("now" if d <= 40.0 else "soon", d, reasons=[f"busy:{activity.name}"])
    probs, forced, reasons, sigma = timing_probs(activity, state, rel, appraisal, cfg, ctx)
    u = rng.random()
    acc, tier = 0.0, "now"
    for t in TIERS:
        acc += probs[t]
        if u < acc:
            tier = t
            break
    else:
        tier = next((t for t in reversed(TIERS) if probs[t] > 0), "now")
    d = _tier_delay(tier, rng, cfg, sigma, short=appraisal.reply_need == "short")
    out = Timing(tier, d, forced=forced, reasons=reasons, probs={k: round(v, 4) for k, v in probs.items()})
    if tier in ("late", "very_late"):
        rs = reply_style(ctx.get("char"))
        if rng.random() < float(rs["ack_when_late"]):
            phrases = rs.get("ack_phrases") or []
            out.ack = "short_ack" if (phrases and rng.random() < 0.25) else "react"
            out.seen_marker = True
    return out


def wake_exception(rel: Relationship, appraisal: Appraisal, rng) -> bool:
    """好感高且事情有點重，可能被吵醒。"""
    if rel.affection < 60 or appraisal.intensity < 0.6:
        return False
    return rng.random() < (rel.affection - 60.0) / 100.0


def chime_in_probability(char: Obj, state: CharacterState, rel: Relationship, text: str,
                         minutes_since_last: float, cfg) -> float:
    base = float(_bcfg(cfg, "chime_in_base", 0.05))
    cooldown = float(_bcfg(cfg, "chime_in_cooldown_min", 20))
    interests = char.get("interests", []) or []
    if isinstance(interests, Obj):
        interests = list(interests.raw().keys())
    hits = sum(1 for k in interests if isinstance(k, str) and k and k in text)
    interest = 0.5 if hits == 0 else 1.5 + 0.5 * min(hits, 3)
    cool = _clamp(minutes_since_last / cooldown) if cooldown > 0 else 1.0
    p = base * _clamp(state.social) * _clamp(state.energy) * interest * cool
    # v7：無聊/寂寞 → 更想插話；正在專心 → 不太插話
    p *= (1.0 + 1.5 * _over(state, "boredom", 0.3) + 1.0 * _over(state, "loneliness", 0.3)) \
        * (1.0 - 0.7 * _over(state, "focus", 0.4)) \
        * (1.0 + 0.8 * _over(state, "curious", 0.5) + 0.6 * _over(state, "playful", 0.5)) \
        * (1.0 - 0.5 * _over(state, "shy", 0.5))
    return _clamp(p, 0.0, 0.6)


def proactive_score(state: CharacterState, rel: Relationship, activity: Activity, local_hour: float,
                    quiet: tuple[str, str], cfg) -> float:
    if activity.name == "sleep":
        return 0.0
    if in_quiet_hours(local_hour * 60.0, quiet[0], quiet[1]):
        return 0.0
    base = _clamp(rel.longing) * _clamp(state.social) * _clamp(state.energy) * _clamp(activity.availability)
    # v7：無聊/寂寞 → 更想找人；正在專心 → 較少主動
    bored, lonely = _over(state, "boredom", 0.3), _over(state, "loneliness", 0.3)
    mult = (1.0 + 1.0 * bored + 1.5 * lonely) * (1.0 - 0.6 * _over(state, "focus", 0.5))
    # 寂寞到一定程度，就算不特別想念這個人也可能找熟一點的人聊（陌生人不會）
    extra = 0.25 * _over(state, "loneliness", 0.5) * _clamp((rel.affection - 30.0) / 50.0) \
        * _clamp(state.energy) * _clamp(activity.availability)
    return _clamp(base * mult + extra)


def pick_proactive_kind(char: Obj, rel: Relationship, activity: Activity, rng, has_followup: bool,
                        has_event: bool, local_hour: float | None = None, has_special_day: bool = False,
                        tension: float = 0.0, state: CharacterState | None = None) -> str:
    w = {
        "follow_up": 4.0 if has_followup else 0.0,
        "share_life": 2.0 if has_event else 0.6,
        "miss_you": (1.0 + 4.0 * _clamp(rel.longing)) * (0.2 if rel.stage == "stranger" else 1.0),
        "good_morning": 0.0,
        "good_night": 0.0,
    }
    if state is not None:   # v7：寂寞 → 想你；無聊/興奮 → 分享生活
        w["miss_you"] *= 1.0 + 1.5 * _over(state, "loneliness", 0.4)
        w["share_life"] *= 1.0 + 1.5 * max(_over(state, "boredom", 0.4), _over(state, "excitement", 0.5),
                                                _over(state, "proud", 0.4))
    if has_special_day:
        w["special_day"] = 100.0
    if local_hour is not None:
        if 6 <= local_hour < 11:
            w["good_morning"] = 2.5
        if local_hour >= 22 or local_hour < 1:
            w["good_night"] = 2.5
    if tension >= 0.35:       # 還在氣頭上：絕不「想你」，也不撒嬌式問候
        w["miss_you"] = 0.0
        w["good_morning"] = w["good_night"] = 0.0
    elif tension > 0:
        w["miss_you"] *= max(0.0, 1.0 - 2.0 * tension)
    kinds = list(w)
    total = sum(w.values())
    r = rng.random() * total
    acc = 0.0
    for k in kinds:
        acc += w[k]
        if r < acc and w[k] > 0:
            return k
    return "share_life" if tension >= 0.35 and w.get("share_life", 0) > 0 else "miss_you"
