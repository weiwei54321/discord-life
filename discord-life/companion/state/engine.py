"""角色全域狀態：Ornstein-Uhlenbeck 精確解 + 事件衝擊 + 自然語言描述（module B）。

除了 mood/energy/social 之外還有 20 個 0..1 的細部狀態（存在 character_state.extra_json）：
身體 hunger/sleepiness/sickness、情緒 stress/anxiety/irritability/excitement/loneliness、其他 boredom/focus，
以及 soreness/chilly/sweaty、relaxed/playful/shy/touched/proud/curious/insecure。
每個都朝隨時間變化的基準線 mu(t) 做 OU 均值回歸（上升/下降速度可不同），mu(t) 由 temperament、
晝夜/作息（吃飯、睡覺、上班上課）、距離上次有人聊天的時間、生活事件（Scheduler.event_effects）決定。
"""
from __future__ import annotations

import inspect
import json
import math
from datetime import datetime, timedelta
from typing import Any

from companion.types import CharacterState, Relationship

from .schedule import _raw, _tz

SIGMA_CAP = 0.4          # mood 擾動上限，避免角色無緣無故變冷淡
IMPACT_K = 0.5           # mood += valence * intensity * K
MAX_DT_H = 24 * 30       # 超過一個月視同完全鬆弛，避免數值問題
SUBSTEP_H = 0.5          # 細部狀態的基準線每半小時重算一次
SUBSTEP_SPAN_H = 24.0    # 只細算最近 24 小時（更早的用一步鬆弛）
DEFAULT_MEALS = ("08:00", "12:30", "19:00")

EXTRA_DIMS = ("hunger", "sleepiness", "sickness", "stress", "anxiety", "irritability",
              "excitement", "loneliness", "boredom", "focus",
              "soreness", "chilly", "sweaty", "relaxed", "playful", "shy", "touched", "proud", "curious", "insecure")
ALL_DIMS = ("mood", "energy", "social") + EXTRA_DIMS

# (theta_up, theta_down) 每小時；上升/下降速度不同（例如生病來得快、好得慢；吃飯後餓感很快消失）
RATES: dict[str, tuple[float, float]] = {
    "hunger": (1.5, 2.5),
    "sleepiness": (1.5, 1.2),
    "sickness": (0.5, 1.0 / 20.0),
    "stress": (0.3, 0.2),
    "anxiety": (0.25, 0.25),
    "irritability": (0.5, 0.4),
    "excitement": (0.7, 0.7),
    "loneliness": (0.3, 0.3),
    "boredom": (0.5, 1.0),
    "focus": (1.5, 1.5),
    "soreness": (0.6, 1.0 / 14.0),
    "chilly": (1.0, 1.0),
    "sweaty": (1.0, 1.0),
    "relaxed": (0.4, 0.8),
    "playful": (0.6, 0.6),
    "shy": (1.0, 1.0),
    "touched": (0.8, 0.35),
    "proud": (0.8, 0.3),
    "curious": (0.5, 0.5),
    "insecure": (0.3, 0.25),
}
# 台北各月大致氣溫：沒開真實天氣、或暫時抓不到時，用來估「覺得冷／熱」
MONTH_TEMP = (16, 17, 19, 22, 25, 28, 30, 30, 28, 25, 22, 18)
# 小擾動（會再乘上 temperament 波動倍率，且不超過 0.1）
SIGMAS: dict[str, float] = {
    "hunger": 0.03, "sleepiness": 0.03, "sickness": 0.0, "stress": 0.04, "anxiety": 0.05,
    "irritability": 0.05, "excitement": 0.05, "loneliness": 0.03, "boredom": 0.05, "focus": 0.04,
    "soreness": 0.0, "chilly": 0.04, "sweaty": 0.04, "relaxed": 0.05, "playful": 0.07, "shy": 0.04,
    "touched": 0.02, "proud": 0.03, "curious": 0.06, "insecure": 0.04,
}


def _hm(s: str) -> int:
    h, m = str(s).split(":")[:2]
    return int(h) * 60 + int(m)


def _local_ts(d, minutes: float, tz) -> float:
    base = datetime(d.year, d.month, d.day, tzinfo=tz)
    return (base + timedelta(minutes=minutes)).timestamp()


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def _c01(x: float) -> float:
    return _clamp(float(x), 0.0, 1.0)


def _f(d: dict, key: str, default: float) -> float:
    try:
        v = d.get(key, default)
        return default if v is None else float(v)
    except (TypeError, ValueError):
        return default


def extra_of(st: Any) -> dict[str, float]:
    """從 CharacterState（或任何物件）取出 20 個細部狀態；缺的用 CharacterState 預設值。"""
    dflt = CharacterState("")
    return {k: float(getattr(st, k, getattr(dflt, k))) for k in EXTRA_DIMS}


def relax(x0: float, mu: float, dim: str, dt_hours: float) -> float:
    """細部狀態的確定性鬆弛（無擾動），依方向用 theta_up / theta_down。debug 報告的預估也用這個。"""
    up, down = RATES.get(dim, (0.5, 0.5))
    th = up if mu > x0 else down
    return mu + (x0 - mu) * math.exp(-th * max(0.0, min(dt_hours, MAX_DT_H)))


class StateEngine:
    def __init__(self, db, clock, rng, sched):
        self.db = db
        self.clock = clock
        self.rng = rng
        self.sched = sched
        self._has_extra = True   # 舊 schema（沒有 extra_json）時自動退回只存三個值

    @staticmethod
    def ou_step(x0: float, mu: float, theta: float, sigma: float, dt_hours: float, rng) -> float:
        """OU 精確解：x_t = mu + (x0-mu)e^{-θdt} + σ√((1-e^{-2θdt})/(2θ))·N(0,1)。"""
        dt = max(0.0, min(dt_hours, MAX_DT_H))
        if dt <= 0:
            return x0
        if theta <= 1e-9:  # 退化為布朗運動
            return x0 + sigma * math.sqrt(dt) * rng.gauss(0, 1)
        decay = math.exp(-theta * dt)
        var = (1.0 - math.exp(-2.0 * theta * dt)) / (2.0 * theta)
        return mu + (x0 - mu) * decay + sigma * math.sqrt(var) * rng.gauss(0, 1)

    @staticmethod
    def _params(char) -> tuple[float, float]:
        t = _raw(_raw(char).get("temperament"))
        rec = max(0.25, float(t.get("mood_recovery_hours", 6.0)))
        vol = _clamp(float(t.get("mood_volatility", 0.15)), 0.0, SIGMA_CAP)
        return 1.0 / rec, vol

    # ------------------------------------------------------------------ 基準線
    def _activity_name(self, char, at: float) -> str:
        resolve = getattr(self.sched, "_resolve", None)
        if resolve is None:
            return "free"
        try:
            cached = getattr(self.sched, "_cached_plans", None)
            plans = cached(char, at) if cached else {}
            return resolve(char, at, plans).name
        except Exception:
            return "free"

    def _sleep_intervals(self, char, at: float) -> list[tuple[float, float]]:
        """at 前後幾天的睡眠區間（相鄰/重疊的合併；跨午夜拆兩段的也會接起來）。"""
        ivf = getattr(self.sched, "_intervals", None)
        if ivf is None:
            return []
        try:
            cached = getattr(self.sched, "_cached_plans", None)
            plans = cached(char, at) if cached else {}
            today = datetime.fromtimestamp(at, _tz(char)).date()
            ivs = []
            for off in (-2, -1, 0, 1):
                d = today + timedelta(days=off)
                for st, en, _i, b in ivf(char, d, plans.get(d.isoformat())):
                    if (b.get("activity") or b.get("name")) == "sleep":
                        ivs.append((st, en))
        except Exception:
            return []
        ivs.sort()
        merged: list[list[float]] = []
        for st, en in ivs:
            if merged and st <= merged[-1][1] + 90 * 60:
                merged[-1][1] = max(merged[-1][1], en)
            else:
                merged.append([st, en])
        return [(a, b) for a, b in merged]

    def _meals(self, char, at: float, sleeps: list[tuple[float, float]]) -> float | None:
        """最近一次吃飯的時間（<= at）。落在睡眠中的那餐改成起床後半小時。"""
        sch = _raw(_raw(char).get("schedule"))
        meals = sch.get("meals") or DEFAULT_MEALS
        tz = _tz(char)
        today = datetime.fromtimestamp(at, tz).date()
        last = None
        for off in (-1, 0):
            d = today + timedelta(days=off)
            for m in meals:
                try:
                    t = _local_ts(d, _hm(m), tz)
                except Exception:
                    continue
                for st, en in sleeps:
                    if st <= t < en:
                        t = en + 1800
                        break
                if t <= at and (last is None or t > last):
                    last = t
        return last

    def _event_effects(self, char, at: float) -> dict[str, float]:
        fn = getattr(self.sched, "event_effects", None)
        if fn is None:
            return {}
        try:
            out = fn(char, at)
            if inspect.isawaitable(out):   # 只接受同步版本
                close = getattr(out, "close", None)
                if close:
                    close()
                return {}
            return {str(k): float(v) for k, v in dict(out or {}).items()}
        except Exception:
            return {}

    def extra_baseline(self, char, at: float, last_interaction_at: float | None = None) -> dict[str, float]:
        """20 個細部狀態在時間 at 的基準線（同步、確定性）。"""
        c = _raw(char)
        t = _raw(c.get("temperament"))
        tz = _tz(char)
        local = datetime.fromtimestamp(at, tz)
        h = local.hour + local.minute / 60.0
        act = self._activity_name(char, at)
        asleep = act == "sleep"
        busy = act in ("work", "class")
        weekend = local.weekday() >= 5
        sleeps = self._sleep_intervals(char, at)
        ev = self._event_effects(char, at)

        # 餓：醒著時隨距離上一餐的時間上升（飽和曲線），吃完很快下降；睡覺時不太餓
        appetite = _clamp(_f(t, "appetite", 1.0), 0.3, 2.0)
        last_meal = self._meals(char, at, sleeps)
        h_meal = (at - last_meal) / 3600.0 if last_meal is not None else 4.0
        if asleep:
            hunger = 0.15
        else:
            hunger = 0.1 + 0.8 * appetite * (1.0 - math.exp(-max(0.0, h_meal) / 6.0))

        # 睏：睡覺中快速歸零；醒著時隨醒著的時數與「快到睡覺時間」上升
        if asleep:
            sleepy = 0.05
        else:
            wakes = [en for st, en in sleeps if en <= at]
            beds = [st for st, en in sleeps if st > at]
            h_awake = (at - max(wakes)) / 3600.0 if wakes else 8.0
            sleepy = 0.05 + 0.025 * max(0.0, h_awake)
            if beds:
                to_bed = (min(beds) - at) / 3600.0
                sleepy += 0.45 * _c01(1.0 - to_bed / 2.5)
            elif 0 <= h < 6:
                sleepy += 0.35
            sleepy *= _clamp(_f(t, "sleep_need", 1.0), 0.5, 1.5)

        # 生病：平常 0，只有事件會提高
        sick = 0.0

        # 壓力：上班上課時上升，假日下降
        stress = _f(t, "stress_baseline", 0.25)
        if busy:
            stress += 0.25
        elif asleep:
            stress -= 0.1
        elif weekend:
            stress -= 0.1

        # 焦慮：個人基準 + 壓力外溢 + 深夜胡思亂想
        anxiety = _f(t, "anxiety_baseline", 0.25 if t.get("attachment") == "anxious" else 0.15)
        anxiety += 0.3 * max(0.0, stress - 0.3)
        if not asleep and 0 <= h < 5:
            anxiety += 0.05

        # 煩躁：餓、睏、壓力、不舒服都會讓人煩
        irrit = _f(t, "irritability_baseline", 0.1)

        # 興奮：平常很低，事件帶來、消退得快
        excite = _f(t, "excitability", 0.15)

        # 寂寞：距離上次有人跟自己聊天越久越寂寞；越愛社交越明顯
        soc = _c01(_f(t, "sociability", 0.5))
        h_int = (at - last_interaction_at) / 3600.0 if last_interaction_at else 12.0
        lonely = _f(t, "loneliness_baseline", 0.1) + (0.25 + 0.35 * soc) * (1.0 - math.exp(-max(0.0, h_int) / 18.0))
        if asleep:
            lonely *= 0.5

        # 無聊：有空又沒人聊時上升，有事做時很低
        prone = _clamp(_f(t, "boredom_proneness", 1.0), 0.3, 2.0)
        if asleep:
            bored = 0.05
        elif busy:
            bored = 0.15
        else:
            bored = 0.15 + 0.45 * prone * (1.0 - math.exp(-max(0.0, h_int) / 5.0))

        # 專注：上班上課時高，有空時低，睡覺 0；睏/不舒服會分心
        if asleep:
            focus = 0.0
        elif busy:
            focus = _f(t, "focus", 0.75)
        else:
            focus = 0.2

        # 冷／熱：依月份與一天中的時間估；在被窩裡（睡覺）比較不明顯
        wx = getattr(self.sched, "weather", None)
        temp = wx.temp_at(at) if wx is not None else None       # 有真實天氣就用真的氣溫
        if temp is None:
            temp = MONTH_TEMP[local.month - 1] + 3.0 * math.cos(2 * math.pi * (h - 14.0) / 24.0)
        chilly = _clamp(_f(t, "cold_sensitivity", 1.0), 0.3, 2.0) * _c01((20.0 - temp) / 13.0)
        sweaty = _clamp(_f(t, "heat_sensitivity", 1.0), 0.3, 2.0) * _c01((temp - 26.0) / 13.0)
        if asleep:
            chilly, sweaty = 0.4 * chilly, 0.4 * sweaty

        # 放鬆：有空、假日、壓力小時高
        relaxed = 0.15 if busy else 0.6 if asleep else 0.45 + (0.1 if weekend else 0.0)
        relaxed -= 0.5 * max(0.0, stress - 0.3)
        # 個性類：平常值由 temperament 決定，主要靠事件與對話推動
        playful = 0.05 if asleep else _f(t, "playfulness", 0.3) - (0.1 if busy else 0.0)
        shy = _f(t, "shyness", 0.15)
        curious = 0.05 if asleep else 0.6 * _f(t, "curiosity", 0.5)
        insecure = _f(t, "insecurity", 0.25 if t.get("attachment") == "anxious" else 0.15)

        mu = {"hunger": hunger, "sleepiness": sleepy, "sickness": sick, "stress": stress, "anxiety": anxiety,
              "irritability": irrit, "excitement": excite, "loneliness": lonely, "boredom": bored, "focus": focus,
              "soreness": 0.0, "chilly": chilly, "sweaty": sweaty, "relaxed": relaxed, "playful": playful,
              "shy": shy, "touched": 0.05, "proud": 0.1, "curious": curious, "insecure": insecure}
        for k in EXTRA_DIMS:   # 生活事件（mood/energy/social 已在 Scheduler.baseline 處理，不重複算）
            if k in ev:
                mu[k] += ev[k]
        for k in mu:
            mu[k] = _c01(mu[k])
        # 衍生：煩躁與專注依其他狀態調整（事件後再算，讓「失眠」也會讓人煩）
        mu["irritability"] = _c01(mu["irritability"] + 0.4 * max(0.0, mu["hunger"] - 0.6)
                                  + 0.4 * max(0.0, mu["sleepiness"] - 0.5) + 0.3 * max(0.0, mu["stress"] - 0.4)
                                  + 0.3 * mu["sickness"])
        mu["playful"] = _c01(mu["playful"] * (1.0 - 0.6 * mu["sickness"])
                             * (1.0 - 0.5 * max(0.0, mu["stress"] - 0.4)))
        mu["focus"] = _c01(mu["focus"] * (1.0 - 0.4 * mu["sleepiness"]) * (1.0 - 0.5 * mu["sickness"]))
        return mu

    def baseline_all(self, char, at: float, last_interaction_at: float | None = None) -> dict[str, float]:
        """全部 23 個狀態的基準線（mood/energy/social 來自 Scheduler.baseline）。"""
        m, e, s = self.sched.baseline(char, at)
        return {"mood": m, "energy": e, "social": s, **self.extra_baseline(char, at, last_interaction_at)}

    async def last_interaction(self, cid: str) -> float | None:
        """任何使用者最後一次跟角色互動的時間（寂寞/無聊用）。"""
        try:
            r = await self.db.fetchone(
                "SELECT MAX(last_interaction_at) AS t FROM relationships WHERE character_id=?", (cid,))
            v = (r or {}).get("t")
            return float(v) if v else None
        except Exception:
            return None

    def _advance_extra(self, char, x: dict[str, float], t0: float, t1: float,
                       last_int: float | None) -> dict[str, float]:
        """從 t0 推進到 t1：最近 24h 每半小時重算基準線做確定性鬆弛，最後加一次 OU 擾動。"""
        dt = (t1 - t0) / 3600.0
        if dt <= 0:
            return x
        x = dict(x)
        start = t0
        if dt > SUBSTEP_SPAN_H:   # 太久以前的部分：一步鬆弛到當時的基準線
            start = t1 - SUBSTEP_SPAN_H * 3600.0
            mu = self.extra_baseline(char, start, last_int)
            for k in EXTRA_DIMS:
                x[k] = relax(x[k], mu[k], k, dt - SUBSTEP_SPAN_H)
        span = (t1 - start) / 3600.0
        n = max(1, math.ceil(span / SUBSTEP_H - 1e-9))
        step = span / n
        for i in range(n):
            mid = start + (i + 0.5) * step * 3600.0
            mu = self.extra_baseline(char, mid, last_int)
            for k in EXTRA_DIMS:
                x[k] = relax(x[k], mu[k], k, step)
        vol = _clamp(self._params(char)[1] / 0.15, 0.5, 1.5)
        for k in EXTRA_DIMS:
            sig = min(0.1, SIGMAS.get(k, 0.03) * vol)
            if sig > 0:
                th = RATES[k][1]
                var = (1.0 - math.exp(-2.0 * th * min(dt, MAX_DT_H))) / (2.0 * th)
                x[k] += sig * math.sqrt(var) * self.rng.gauss(0, 1)
            x[k] = _c01(x[k])
        return x

    # ------------------------------------------------------------------ 讀寫
    async def _save(self, st: CharacterState) -> None:
        if self._has_extra:
            extra = json.dumps({k: round(float(getattr(st, k)), 4) for k in EXTRA_DIMS})
            try:
                await self.db.execute(
                    "INSERT OR REPLACE INTO character_state(character_id, mood, energy, social, last_tick_at, activity,"
                    " extra_json) VALUES (?,?,?,?,?,?,?)",
                    (st.character_id, st.mood, st.energy, st.social, st.last_tick_at, st.activity, extra))
                return
            except Exception as e:   # 舊 schema 沒有 extra_json 欄位
                if "extra_json" not in str(e):
                    raise
                self._has_extra = False
        await self.db.execute(
            "INSERT OR REPLACE INTO character_state(character_id, mood, energy, social, last_tick_at, activity)"
            " VALUES (?,?,?,?,?,?)",
            (st.character_id, st.mood, st.energy, st.social, st.last_tick_at, st.activity))

    @staticmethod
    def _load_extra(row: dict) -> dict[str, float]:
        raw = row.get("extra_json") if row else None
        if not raw:
            return {}
        try:
            d = json.loads(raw)
            return {k: _c01(float(d[k])) for k in EXTRA_DIMS if k in d and d[k] is not None}
        except Exception:
            return {}

    async def get(self, char) -> CharacterState:
        cid = _raw(char)["id"]
        now = self.clock.now()
        act = await self.sched.current_activity(char, now)
        row = await self.db.fetchone("SELECT * FROM character_state WHERE character_id=?", (cid,))
        mu = self.sched.baseline(char, now)
        last_int = await self.last_interaction(cid)
        if not row:
            st = CharacterState(cid, mu[0], mu[1], mu[2], now, act.name)
            for k, v in self.extra_baseline(char, now, last_int).items():
                setattr(st, k, v)
            await self._save(st)
            return st
        st = CharacterState(cid, row["mood"], row["energy"], row["social"],
                            row["last_tick_at"] or now, row["activity"] or act.name)
        saved = self._load_extra(row)
        missing = [k for k in EXTRA_DIMS if k not in saved]
        if missing:   # 舊資料（extra_json 為 NULL）：缺的從基準線開始
            base = self.extra_baseline(char, st.last_tick_at, last_int)
            for k in missing:
                saved[k] = base[k]
        for k, v in saved.items():
            setattr(st, k, v)
        dt = (now - st.last_tick_at) / 3600.0
        if dt <= 0:
            if missing:
                await self._save(st)
            return st
        theta, sigma = self._params(char)
        e_theta = theta * (4.0 if act.name == "sleep" else 1.0)  # 睡覺時精力快速恢復
        st.mood = _clamp(self.ou_step(st.mood, mu[0], theta, sigma, dt, self.rng), -1.0, 1.0)
        st.energy = _clamp(self.ou_step(st.energy, mu[1], e_theta, sigma * 0.5, dt, self.rng), 0.0, 1.0)
        st.social = _clamp(self.ou_step(st.social, mu[2], theta, sigma * 0.5, dt, self.rng), 0.0, 1.0)
        x = self._advance_extra(char, saved, st.last_tick_at, now, last_int)
        for k, v in x.items():
            setattr(st, k, v)
        st.last_tick_at = now
        st.activity = act.name
        await self._save(st)
        return st

    async def apply_impact(self, char, valence: float, intensity: float,
                           energy_cost: float = 0.0) -> CharacterState:
        st = await self.get(char)
        v = _clamp(float(valence), -1.0, 1.0)
        i = _clamp(float(intensity), 0.0, 1.0)
        st.mood = _clamp(st.mood + v * i * IMPACT_K, -1.0, 1.0)
        st.energy = _clamp(st.energy - float(energy_cost), 0.0, 1.0)
        await self._save(st)
        return st

    async def apply_interaction(self, char, appraisal=None) -> CharacterState:
        """有人跟角色聊天後對細部狀態的推動（appraisal 可為 None = 只算「有人聊」）。"""
        st = await self.get(char)
        for k, dv in interaction_deltas(appraisal).items():
            setattr(st, k, _c01(getattr(st, k) + dv))
        await self._save(st)
        return st

    async def tick(self, char) -> CharacterState:
        return await self.get(char)


def interaction_deltas(appraisal=None) -> dict[str, float]:
    """一次對話對細部狀態的增量（純函式，方便測試）。"""
    d = {"loneliness": -0.08, "boredom": -0.12}
    if appraisal is None:
        return d
    val = _clamp(float(getattr(appraisal, "valence_impact", 0.0) or 0.0), -1.0, 1.0)
    inten = _c01(getattr(appraisal, "intensity", 0.0) or 0.0)
    host = _c01(getattr(appraisal, "directed_hostility", 0.0) or 0.0)
    distress = _c01(getattr(appraisal, "distress_level", 0.0) or 0.0)
    if val > 0:
        d["excitement"] = 0.3 * val * max(inten, 0.3)
        d["loneliness"] -= 0.1 * val
        d["touched"] = 0.5 * val * inten if inten >= 0.4 else 0.0
        d["proud"] = 0.15 * val * inten
        d["playful"] = 0.12 * val
        d["insecure"] = -0.08 * val
        aff = _clamp(float(getattr(appraisal, "affection_delta", 0.0) or 0.0), 0.0, 2.0)
        d["shy"] = 0.3 * max(0.0, aff - 0.5) * val      # 被直接稱讚或示好才會害羞
        d["stress"] = -0.05 * val * inten
    elif val < 0:
        d["stress"] = 0.06 * (-val) * inten
        d["insecure"] = 0.12 * (-val) * inten
        d["playful"] = 0.1 * val
    if host > 0:
        d["irritability"] = 0.35 * host
        d["stress"] = d.get("stress", 0.0) + 0.1 * host
        d["excitement"] = d.get("excitement", 0.0) - 0.1 * host
        d["insecure"] = d.get("insecure", 0.0) + 0.2 * host
        d["playful"] = d.get("playful", 0.0) - 0.3 * host
        d["relaxed"] = -0.2 * host
    if distress > 0:
        d["anxiety"] = 0.15 * distress
        d["playful"] = d.get("playful", 0.0) - 0.5 * distress     # 對方難過時不鬧
        d["proud"] = d.get("proud", 0.0) - 0.2 * distress
    if getattr(appraisal, "apology", False):
        d["irritability"] = d.get("irritability", 0.0) - 0.15
        d["insecure"] = d.get("insecure", 0.0) - 0.1
    return {k: round(v, 4) for k, v in d.items() if v}


# ---------------------------------------------------------------------------- 自然語言
# (維度, 門檻, 文字)：由高到低，第一個超過門檻的就用
_NOTABLE: dict[str, list[tuple[float, str]]] = {
    "sleepiness": [(0.75, "很睏，眼睛快閉上了"), (0.6, "有點想睡")],
    "sickness": [(0.6, "身體很不舒服"), (0.35, "身體不太舒服")],
    "hunger": [(0.75, "肚子好餓，一直在想要吃什麼"), (0.6, "肚子有點餓")],
    "stress": [(0.75, "最近壓力很大"), (0.6, "有點壓力")],
    "anxiety": [(0.7, "心裡很焦慮、靜不下來"), (0.55, "有點焦慮")],
    "irritability": [(0.7, "很煩躁，耐心不太夠"), (0.55, "有點煩躁")],
    "excitement": [(0.75, "超興奮"), (0.6, "有點興奮")],
    "loneliness": [(0.7, "覺得很寂寞，想有人陪"), (0.55, "有點寂寞")],
    "boredom": [(0.7, "好無聊，很想找點事做"), (0.55, "有點無聊")],
    "focus": [(0.75, "正專心在做手上的事")],
    "soreness": [(0.6, "全身痠痛"), (0.3, "身體有點痠")],
    "chilly": [(0.75, "冷到手都冰的"), (0.6, "覺得有點冷")],
    "sweaty": [(0.75, "熱到快融化"), (0.6, "覺得有點熱")],
    "relaxed": [(0.75, "整個人很放鬆")],
    "playful": [(0.65, "有點想鬧人")],
    "shy": [(0.6, "有點害羞")],
    "touched": [(0.5, "心裡暖暖的，有點感動"), (0.35, "心裡有點暖")],
    "proud": [(0.5, "有點得意")],
    "curious": [(0.65, "對什麼都很好奇")],
    "insecure": [(0.6, "有點沒安全感")],
}
_STYLE: dict[str, str] = {
    "sleepiness": "回很短、偶爾打錯字",
    "sickness": "回很短、沒什麼力氣",
    "irritability": "語氣比較衝但不罵人",
    "stress": "語氣有點緊繃",
    "excitement": "多一點驚嘆",
    "focus": "心思還在手上的事，回得簡短",
    "boredom": "很樂意多聊",
    "loneliness": "很樂意多聊",
    "relaxed": "步調慢慢的、語氣輕鬆",
    "playful": "可以小小調侃或開個玩笑",
    "shy": "不好意思直說，會有點扭捏或轉移話題",
    "touched": "語氣比平常軟一點",
    "proud": "可以小小炫耀一下",
    "curious": "會想多問一點",
    "insecure": "會有點在意對方的反應，但不要討拍、不要讓對方有壓力",
}
# 沒有事件狀態時，可以公開顯示在 Discord 狀態列的身體狀態（門檻, 文字）。
# 只放身體與無聊；情緒類不公開，免得有人以為是在說自己。
_PUBLIC_STATUS: dict[str, tuple[float, str]] = {
    "sickness": (0.4, "🤒 身體不太舒服"), "hunger": (0.65, "🍜 肚子餓了"), "sleepiness": (0.65, "🥱 好睏"),
    "soreness": (0.4, "🫠 全身痠痛"), "chilly": (0.6, "🥶 好冷"), "sweaty": (0.65, "🥵 好熱"),
    "boredom": (0.6, "😶 好無聊"),
}


def presence_status(state: Any, prev: str = "") -> str:
    """由狀態決定的 Discord 狀態文字；沒有明顯的就回空字串。prev 給一點遲滯，避免在門檻附近一直換。"""
    best, text = 0.0, ""
    for dim, (th, label) in _PUBLIC_STATUS.items():
        th = th - 0.1 if label == prev else th
        v = float(getattr(state, dim, 0.0) or 0.0)
        if v >= th and (v - th) / (1.0 - th) + 0.01 > best:
            best, text = (v - th) / (1.0 - th) + 0.01, label
    return text


MAX_NOTABLE = 3
_SHORT_DIMS = ("sleepiness", "sickness", "focus")      # 沒力氣/沒空：回得短，優先
_CHATTY_DIMS = ("boredom", "loneliness")                # 想聊：跟上面衝突時改成折衷提示
_CHATTY_BUT_SHORT = "其實想有人陪、想繼續聊，但沒什麼力氣，就回得短短的、慢慢接話"


_SLEEPY_NO_TYPO = "回很短、有點迷糊"


def _typo_on() -> bool:
    """behavior.typo_enabled（runtime.configure_behavior 啟動時設定到 typing 模組的旗標）。"""
    from companion.behavior.typing import typo_enabled
    return typo_enabled()


def _style_hints(notable_dims: list[str], social_high: bool = False) -> list[str]:
    """把各狀態的說話方式合併成不互相矛盾的提示：短回優先，想聊的改成折衷說法。"""
    short = any(d in _SHORT_DIMS for d in notable_dims)
    chatty = social_high or any(d in _CHATTY_DIMS for d in notable_dims)
    styles: list[str] = []
    for d in notable_dims:
        st = _STYLE.get(d)
        if d == "sleepiness" and not _typo_on():
            st = _SLEEPY_NO_TYPO      # 關閉刻意錯字（behavior.typo_enabled）時，不叫模型打錯字
        if not st:
            continue
        if short and (d in _CHATTY_DIMS or d == "curious"):
            continue
        if st not in styles:
            styles.append(st)
    if short and chatty:
        styles.append(_CHATTY_BUT_SHORT)
    return styles


def notable_states(state: Any, limit: int = MAX_NOTABLE) -> list[tuple[str, str]]:
    """值得一提的細部狀態 [(維度, 文字)]，依顯著程度排序，最多 limit 個。"""
    found = []
    for dim, levels in _NOTABLE.items():
        v = float(getattr(state, dim, 0.0) or 0.0)
        low = levels[-1][0]
        for th, text in levels:
            if v > th:
                found.append(((v - low) / max(1e-6, 1.0 - low), dim, text))
                break
    found.sort(key=lambda x: -x[0])
    return [(d, t) for _s, d, t in found[:limit]]


def describe_state(state: CharacterState, rel: Relationship) -> str:
    """自然語言狀態描述，不含數字。"""
    parts: list[str] = []
    e = state.energy
    if e < 0.2:
        parts.append("你累到不行，很想休息")
    elif e < 0.4:
        parts.append("你有點累")
    elif e > 0.8:
        parts.append("你精神很好")
    m = state.mood
    if m < -0.5:
        parts.append("心情很低落")
    elif m < -0.2:
        parts.append("心情有點悶")
    elif m > 0.5:
        parts.append("心情很好")
    elif m > 0.2:
        parts.append("心情不錯")
    else:
        parts.append("心情平平的")
    s = state.social
    if s < 0.25:
        parts.append("不太想社交，想一個人待著")
    elif s > 0.75:
        parts.append("很有聊天的興致")
    lg = rel.longing
    if lg > 0.7:
        parts.append("很想他，好一陣子沒聊了")
    elif lg > 0.4:
        parts.append("有點想他")
    elif lg > 0.2:
        parts.append("隱約有點惦記他")
    out = "，".join(parts)
    notable = notable_states(state)
    if notable:
        out += "。你現在" + "，".join(t for _d, t in notable) + "。"
        styles = _style_hints([d for d, _t in notable], social_high=s > 0.75)
        if styles:
            out += "說話時：" + "；".join(styles) + "。"
    return out
