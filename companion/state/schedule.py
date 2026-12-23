"""作息與每日計畫（module B）。

角色 yaml 的 schedule 格式（缺的欄位都有預設）::

    schedule:
      timezone: Asia/Taipei
      jitter_min: 20                 # 每個時段起訖各自 ±N 分鐘
      weekday:                       # 也接受 weekend；沒有 weekend 就沿用 weekday
        - {start: "01:30", end: "09:30", activity: sleep, label: "在睡覺"}
        - {start: "10:00", end: "17:00", activity: work, label: "在趕稿", availability: 0.3}
      random_events:
        - {text: "今天被主管盯", prob: 0.2, window: afternoon, mood: -0.2, energy: -0.1}
        - id: deadline              # 選填；其餘鍵同共用事件庫（effects/status/days/months/excludes…）
          text: "今天截稿壓力很大"
          prob: 0.2
          window: ["13:00", "22:00"]
          effects: {mood: -0.25, stress: 0.3}
          status: "⏰ 趕稿中"
    event_tags: [freelancer, cat]    # 角色最上層：共用事件庫（characters/_events.yaml）要套用哪些標籤
    event_rate: 1.0                  # 共用事件機率倍數
    shared_events: true              # false = 不用共用事件庫
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from datetime import date as _date, datetime, timedelta, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo

import yaml

from companion.types import Activity

from .crossover import load_crossovers, pick_for_day

DEFAULT_AVAIL = {"sleep": 0.0, "work": 0.35, "class": 0.3, "free": 1.0}
DEFAULT_PRESENCE = {"sleep": "idle", "work": "dnd", "class": "dnd", "free": "online"}
DEFAULT_LABEL = {"sleep": "在睡覺", "work": "在忙工作", "class": "在上課", "free": "有空"}
WINDOWS = {  # 視窗起訖（本地小時）
    "morning": (6, 12), "afternoon": (12, 18), "evening": (18, 23), "night": (23, 30),
}
WINDOW_ZH = {"morning": "早上", "afternoon": "下午", "evening": "晚上", "night": "深夜"}
CHRONO_PEAK = {"morning": 10.0, "night": 21.0}

# ---------- 生活事件 ----------
STATE_KEYS = ("mood", "energy", "social", "hunger", "sleepiness", "sickness", "stress", "anxiety",
              "irritability", "excitement", "loneliness", "boredom", "focus",
              "soreness", "chilly", "sweaty", "relaxed", "playful", "shy", "touched", "proud", "curious", "insecure")
EVENT_TAGS = ("any", "student", "worker", "office", "freelancer", "creative", "pet", "cat", "dog",
              "night_owl", "early_bird", "cooking", "gaming", "music", "sports", "outdoors", "introvert",
              "extrovert", "lives_alone", "family", "female", "scooter", "coffee", "reader", "anime")
DEFAULT_EVENTS_PATH = Path(__file__).resolve().parents[2] / "characters" / "_events.yaml"
DEFAULT_MAX_EVENTS = 4
_LIB_CACHE: dict[str, tuple[float, list[dict]]] = {}


def load_event_library(path) -> list[dict]:
    """讀 _events.yaml（最上層 `events:` 清單或直接是清單）。讀不到/格式錯 → []。依 mtime 快取。"""
    try:
        p = Path(path)
        mtime = p.stat().st_mtime
    except Exception:
        return []
    key = str(p)
    hit = _LIB_CACHE.get(key)
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        data = yaml.load(p.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    except Exception:
        return []
    items = data.get("events") if isinstance(data, dict) else data
    out = []
    for i, ev in enumerate(items or []):
        if not isinstance(ev, dict) or not ev.get("text"):
            continue
        ev = dict(ev)
        ev.setdefault("id", f"lib{i}")
        tags = ev.get("tags") or ["any"]
        ev["tags"] = [str(t) for t in (tags if isinstance(tags, list) else [tags])]
        out.append(ev)
    _LIB_CACHE[key] = (mtime, out)
    return out


def _effects_of(ev: dict) -> dict[str, float]:
    """事件（yaml 定義或計畫內的）→ 狀態效果 dict。支援舊格式的頂層 mood/energy。"""
    out: dict[str, float] = {}
    eff = _raw(ev.get("effects"))
    for k in STATE_KEYS:
        v = eff.get(k, ev.get(k) if k in ("mood", "energy", "social") else None)
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if fv:
            out[k] = fv
    return out


def _as_list(v) -> list:
    if v is None:
        return []
    return list(v) if isinstance(v, (list, tuple)) else [v]


def _raw(o: Any) -> dict:
    if o is None:
        return {}
    if isinstance(o, dict):
        return o
    if hasattr(o, "raw"):
        return o.raw()
    return {}


def _tz(char) -> Any:
    name = _raw(_raw(char).get("schedule")).get("timezone") or "Asia/Taipei"
    try:
        return ZoneInfo(name)
    except Exception:
        return timezone(timedelta(hours=8))


def _hm(s: str) -> int:
    h, m = str(s).split(":")[:2]
    return int(h) * 60 + int(m)


def _local_ts(d: _date, minutes: float, tz) -> float:
    """本地日期 d 的 00:00 加上 minutes 分鐘（可 >24h），回 epoch。以牆鐘計算。"""
    base = datetime(d.year, d.month, d.day, tzinfo=tz)
    extra_days, rem = divmod(minutes, 1440)
    dd = base + timedelta(days=int(extra_days))
    dd = dd.replace(hour=int(rem // 60), minute=int(rem % 60), second=int((rem * 60) % 60))
    return dd.timestamp()


class Scheduler:
    def __init__(self, db, clock, rng_factory, *, events_path=None, event_library: Optional[list] = None,
                 max_events_per_day: int = DEFAULT_MAX_EVENTS, event_rate: float = 1.0,
                 crossovers: Optional[list] = None, crossover_rate: float = 1.0):
        """events_path：共用事件庫（預設 <repo>/characters/_events.yaml；找不到時試 ./characters/_events.yaml）。
        event_library：直接給事件清單（測試用；優先於 events_path）。event_rate：全域機率倍數。
        crossovers：角色交集清單（測試用；None = 讀事件庫旁邊的 _crossovers.yaml）。crossover_rate：0 = 關閉。"""
        self.db = db
        self.clock = clock
        self.rng_factory = rng_factory
        self._plans: dict[tuple[str, str], dict] = {}
        self.arcs = None   # 選用：companion.state.arcs.ArcManager（劇情弧；None = 不啟用）
        self.events_path = events_path
        self._library = event_library
        self.max_events_per_day = int(max_events_per_day)
        self.event_rate = float(event_rate)
        self._crossovers = crossovers
        self.crossover_rate = float(crossover_rate)
        self.weather = None   # 選用：companion.state.weather.Weather（None = 不看真實天氣）

    @property
    def library(self) -> list[dict]:
        if self._library is not None:
            return self._library
        if self.events_path:
            return load_event_library(self.events_path)
        if DEFAULT_EVENTS_PATH.exists():
            return load_event_library(DEFAULT_EVENTS_PATH)
        return load_event_library(os.path.join("characters", "_events.yaml"))

    @property
    def crossover_library(self) -> list[dict]:
        if self._crossovers is not None:
            return self._crossovers
        if self._library is not None:      # 測試直接給事件清單時，不混進真的檔案
            return []
        base = Path(self.events_path) if self.events_path else DEFAULT_EVENTS_PATH
        return load_crossovers(base.with_name("_crossovers.yaml"))

    # ---------- 設定讀取 ----------
    @staticmethod
    def _sched(char) -> dict:
        return _raw(_raw(char).get("schedule"))

    @staticmethod
    def _day_type(d: _date) -> str:
        return "weekend" if d.weekday() >= 5 else "weekday"

    def _blocks(self, char, d: _date) -> list[dict]:
        s = self._sched(char)
        b = s.get(self._day_type(d)) or s.get("weekday") or []
        return [x for x in b if isinstance(x, dict)]

    # ---------- 每日計畫 ----------
    async def plan_for(self, char, date_str: str) -> dict:
        cid = _raw(char)["id"]
        key = (cid, date_str)
        if key in self._plans:
            return self._plans[key]
        row = await self.db.fetchone(
            "SELECT plan_json FROM daily_plans WHERE character_id=? AND date=?", (cid, date_str))
        if row and row.get("plan_json"):
            plan = json.loads(row["plan_json"])
        else:
            plan = self._generate(char, date_str)
        if "cross" not in plan:       # 新計畫，或升級前就排好的舊計畫：補上角色交集（每個角色算出來都一樣）
            cross = self._cross_events(cid, date_str)
            plan["cross"] = [e["id"] for e in cross]
            plan["events"] = list(plan.get("events") or []) + cross
            await self._save_plan(cid, date_str, plan)
        self._plans[key] = plan
        return plan

    async def _save_plan(self, cid: str, date_str: str, plan: dict) -> None:
        await self.db.execute(
            "INSERT OR REPLACE INTO daily_plans(character_id, date, plan_json) VALUES (?,?,?)",
            (cid, date_str, json.dumps(plan, ensure_ascii=False)))

    def _cross_events(self, cid: str, date_str: str) -> list[dict]:
        lib = self.crossover_library
        if not lib or self.crossover_rate <= 0:
            return []
        out = []
        for ev, rng in pick_for_day(lib, date_str, self.rng_factory,
                                    lambda e, d: self._day_ok(e, d, self._day_type(d)), self.crossover_rate):
            name, lo, hi = self._window(ev, rng)       # 時段也是共用的亂數：兩個人記得的時間一樣
            if cid in ev["texts"]:
                mine = {"id": f"x_{ev['id']}", "text": ev["texts"][cid],
                        "effects": _raw(ev.get("effects")).get(cid) or {},
                        "status": _raw(ev.get("status")).get(cid) or ""}
                out.append(self._plan_event(mine, "cross", name, lo, hi, 0))
        return out

    # ---------- 真實天氣 ----------
    def _weather_ok(self, ev: dict) -> bool:
        """跟天氣有關的事件：開了真實天氣時，要等天氣真的對上（見 _settle_weather）才算發生。"""
        return self.weather is None or not ev.get("weather") or ev.get("wx") is True

    async def _settle_weather(self, char, plans: dict[str, dict]) -> None:
        """時段已經開始的天氣事件：外面真的是那種天氣 → 定案發生（開始時間改成對上的那一刻）；
        整個時段都對不上 → 定案沒發生。定案寫回計畫，之後不會再變。"""
        if self.weather is None:
            return
        cid, tz, now = _raw(char)["id"], _tz(char), self.clock.now()
        for ds, plan in plans.items():
            changed = False
            for ev in plan.get("events") or []:
                if not ev.get("weather") or "wx" in ev:
                    continue
                lo, hi = self._event_lohi(ev)
                d = _date.fromisoformat(ds)
                st, en = _local_ts(d, lo * 60, tz), _local_ts(d, hi * 60, tz)
                if now < st:
                    continue
                ok, at = self.weather.first_match(str(ev["weather"]), st, min(now, en - 1))
                if ok:
                    ev["wx"], changed = True, True
                    ev["lo"] = round(lo + (at - st) / 3600.0, 3)
                elif now >= en or ev["weather"] == "offline":
                    ev["wx"], changed = False, True
            if changed:
                await self._save_plan(cid, ds, plan)

    @staticmethod
    def _window(ev: dict, rng) -> tuple[str, float, float]:
        w = ev.get("window") or rng.choice(list(WINDOWS))
        if isinstance(w, (list, tuple)) and len(w) == 2:   # ["13:00", "22:00"]
            lo, hi = _hm(w[0]) / 60, _hm(w[1]) / 60
            if hi <= lo:
                hi += 24
            return "custom", lo, hi
        name = w if w in WINDOWS else "afternoon"
        lo, hi = WINDOWS[name]
        return name, lo, hi

    @staticmethod
    def _day_ok(ev: dict, d: _date, day_type: str) -> bool:
        days = str(ev.get("days") or "any")
        if days in ("weekday", "weekend") and days != day_type:
            return False
        months = _as_list(ev.get("months"))
        if months:
            try:
                if d.month not in {int(m) for m in months}:
                    return False
            except (TypeError, ValueError):
                pass
        return True

    @staticmethod
    def _plan_event(ev: dict, src: str, name: str, lo: float, hi: float, idx: int) -> dict:
        eff = _effects_of(ev)
        out = {
            "id": str(ev.get("id") or f"{src}{idx}"), "src": src,
            "text": ev.get("text", ""), "window": name, "lo": lo, "hi": hi,
            "mood": eff.get("mood", 0.0), "energy": eff.get("energy", 0.0), "social": eff.get("social", 0.0),
            "effects": eff, "status": str(ev.get("status") or ""),
            "show_when_sleeping": bool(ev.get("show_when_sleeping", False)),
        }
        if ev.get("weather"):
            out["weather"] = str(ev["weather"])
        return out

    def _char_opt(self, char, key: str, default=None):
        c = _raw(char)
        if key in c:
            return c[key]
        return self._sched(char).get(key, default)

    def _generate(self, char, date_str: str) -> dict:
        cid = _raw(char)["id"]
        rng = self.rng_factory(f"{cid}:{date_str}")
        d = _date.fromisoformat(date_str)
        day_type = self._day_type(d)
        s = self._sched(char)
        jit = float(s.get("jitter_min", 20))
        blocks = self._blocks(char, d)
        jitter = [[round(rng.uniform(-jit, jit)), round(rng.uniform(-jit, jit))] for _ in blocks]
        events: list[dict] = []
        # 1) 角色自己的事件（擲骰順序與舊版相同，舊角色的計畫不變）
        for i, ev in enumerate(s.get("random_events") or []):
            ev = _raw(ev)
            if rng.random() < float(ev.get("prob", 0.1)):
                name, lo, hi = self._window(ev, rng)
                if not self._day_ok(ev, d, day_type):
                    continue
                events.append(self._plan_event(ev, "own", name, lo, hi, i))
        # 2) 共用事件庫（另一條亂數流，事件庫增減不影響上面）
        cap = int(s.get("max_events_per_day", self.max_events_per_day))
        lib = self.library
        if lib and self._char_opt(char, "shared_events", True) is not False and len(events) < cap:
            lrng = self.rng_factory(f"{cid}:{date_str}:events")
            tags = {str(t) for t in _as_list(self._char_opt(char, "event_tags"))} | {"any"}
            try:
                rate = float(self._char_opt(char, "event_rate", 1.0)) * self.event_rate
            except (TypeError, ValueError):
                rate = self.event_rate
            rolled = []
            for ev in lib:
                r = lrng.random()   # 每筆都抽，讓標籤/日期條件不影響其他事件的結果
                if r >= float(ev.get("prob", 0.02)) * rate:
                    continue
                if not tags.intersection(ev.get("tags") or ["any"]) or not self._day_ok(ev, d, day_type):
                    continue
                rolled.append(ev)
            lrng.shuffle(rolled)
            taken = {e["id"] for e in events}
            excl: set[str] = set()
            for ev in s.get("random_events") or []:
                ev = _raw(ev)
                if ev.get("id") is not None and str(ev["id"]) in taken:
                    excl |= {str(x) for x in _as_list(ev.get("excludes"))}
            for i, ev in enumerate(rolled):
                if len(events) >= cap:
                    break
                eid = str(ev["id"])
                ex = {str(x) for x in _as_list(ev.get("excludes"))}
                if eid in taken or eid in excl or ex & taken:
                    continue
                name, lo, hi = self._window(ev, lrng)
                events.append(self._plan_event(ev, "lib", name, lo, hi, i))
                taken.add(eid)
                excl |= ex
        return {"date": date_str, "day_type": day_type, "jitter": jitter, "events": events}

    # ---------- 區間解析（同步，可用於 baseline） ----------
    def _intervals(self, char, d: _date, plan: Optional[dict]) -> list[tuple[float, float, int, dict]]:
        tz = _tz(char)
        out = []
        jit = (plan or {}).get("jitter") or []
        for i, b in enumerate(self._blocks(char, d)):
            try:
                s_m = _hm(b["start"] if "start" in b else b["from"])
                e_m = _hm(b["end"] if "end" in b else b["to"])
            except Exception:
                continue
            if e_m <= s_m:
                e_m += 1440
            js, je = (jit[i] if i < len(jit) else (0, 0))
            st = _local_ts(d, s_m + js, tz)
            en = _local_ts(d, e_m + je, tz)
            if en > st:
                out.append((st, en, i, b))
        return out

    def _resolve(self, char, at: float, plans: dict[str, dict]) -> Activity:
        tz = _tz(char)
        today = datetime.fromtimestamp(at, tz).date()
        ivs = []
        for off in (-1, 0, 1):
            d = today + timedelta(days=off)
            ivs += self._intervals(char, d, plans.get(d.isoformat()))
        cover = [iv for iv in ivs if iv[0] <= at < iv[1]]
        later_starts = [iv[0] for iv in ivs if iv[0] > at]
        pres = {**DEFAULT_PRESENCE, **_raw(_raw(char).get("presence"))}
        if cover:
            st, en, _, b = max(cover, key=lambda iv: (iv[0], iv[2]))
            name = b.get("activity") or b.get("name") or "free"
            until = min([en] + later_starts)
            avail = float(b.get("availability", DEFAULT_AVAIL.get(name, 0.5)))
            label = b.get("label") or DEFAULT_LABEL.get(name, name)
        else:
            name = "free"
            until = min(later_starts) if later_starts else at + 6 * 3600
            avail = DEFAULT_AVAIL["free"]
            label = self._sched(char).get("free_label") or DEFAULT_LABEL["free"]
        return Activity(name=name, availability=avail, until=until,
                        presence=pres.get(name, "online"),
                        wake_at=until if name == "sleep" else None, label=label,
                        status=self._event_status(char, at, plans, sleeping=(name == "sleep")))

    # ---------- 事件（同步，只用已載入的計畫） ----------
    @staticmethod
    def _event_lohi(ev: dict) -> tuple[float, float]:
        if "lo" in ev and "hi" in ev:
            return float(ev["lo"]), float(ev["hi"])
        return WINDOWS.get(ev.get("window"), (0, 24))

    def _active(self, char, at: float, plans: dict[str, dict]) -> list[tuple[float, float, dict]]:
        """at 時正在生效的事件：(開始, 結束, 計畫內事件)，依開始時間排序。看今天與昨天的計畫（跨午夜）。"""
        tz = _tz(char)
        today = datetime.fromtimestamp(at, tz).date()
        out = []
        for off in (-1, 0):
            d = today + timedelta(days=off)
            plan = plans.get(d.isoformat()) or {}
            for ev in plan.get("events") or []:
                if not isinstance(ev, dict) or not self._weather_ok(ev):
                    continue
                lo, hi = self._event_lohi(ev)
                st = _local_ts(d, lo * 60, tz)
                en = _local_ts(d, hi * 60, tz)
                if st <= at < en:
                    out.append((st, en, ev))
        out.sort(key=lambda x: x[0])
        return out

    def _event_status(self, char, at: float, plans: dict[str, dict], sleeping: bool = False) -> str:
        cands = [(st, sum(abs(v) for v in _effects_of(ev).values()), ev)
                 for st, _en, ev in self._active(char, at, plans)
                 if ev.get("status") and (not sleeping or ev.get("show_when_sleeping"))]
        if not cands:
            return ""
        return str(max(cands, key=lambda c: (c[0], c[1]))[2]["status"])

    def event_effects(self, char, at: float) -> dict[str, float]:
        """at 時所有生效事件的效果加總（所有狀態鍵）。同步、不碰 DB：計畫要先由 current_activity/plan_for 載入。"""
        out: dict[str, float] = {}
        for _st, _en, ev in self._active(char, at, self._cached_plans(char, at)):
            for k, v in _effects_of(ev).items():
                out[k] = out.get(k, 0.0) + v
        return out

    def active_events(self, char, at: Optional[float] = None) -> list[dict]:
        """at（預設現在）正在生效的事件：[{id, text, status, effects, start, end}]。同步、只看快取的計畫。"""
        at = self.clock.now() if at is None else at
        return [{"id": ev.get("id", ""), "text": ev.get("text", ""), "status": ev.get("status", ""),
                 "effects": _effects_of(ev), "start": st, "end": en}
                for st, en, ev in self._active(char, at, self._cached_plans(char, at))]

    def _cached_plans(self, char, at: float) -> dict[str, dict]:
        cid = _raw(char)["id"]
        return {ds: p for (c, ds), p in self._plans.items() if c == cid}

    async def current_activity(self, char, at: Optional[float] = None) -> Activity:
        at = self.clock.now() if at is None else at
        tz = _tz(char)
        today = datetime.fromtimestamp(at, tz).date()
        plans = {}
        for off in (-1, 0, 1):
            ds = (today + timedelta(days=off)).isoformat()
            plans[ds] = await self.plan_for(char, ds)
        await self._settle_weather(char, plans)
        act = self._resolve(char, at, plans)
        arcs = self.arcs
        if arcs is not None:
            try:
                await arcs.advance(char)
                mult = arcs.cached_availability_mult(_raw(char)["id"])
                if mult < 1.0 and act.name != "sleep":
                    act.availability = max(0.0, min(1.0, act.availability * mult))
            except Exception:
                pass
        return act

    async def today_events(self, char) -> list[str]:
        now = self.clock.now()
        local = datetime.fromtimestamp(now, _tz(char))
        today, yday = local.date().isoformat(), (local.date() - timedelta(days=1)).isoformat()
        plan, yplan = await self.plan_for(char, today), await self.plan_for(char, yday)
        await self._settle_weather(char, {yday: yplan, today: plan})
        out = []
        for st, _en, ev in self._active(char, now, {yday: yplan}):
            if ev.get("text") and ev["text"] not in out:   # 昨天跨午夜、現在還在生效的
                out.append(ev["text"])
        for ev in yplan.get("events") or []:      # 昨天跟其他角色的事：隔天被問起也要記得
            if ev.get("src") == "cross" and ev.get("text") and ev["text"] not in out:
                out.append("（昨天）" + ev["text"])
        started = []
        for ev in plan.get("events", []):
            if not self._weather_ok(ev):
                continue
            start_h = ev["lo"] if "lo" in ev else WINDOWS.get(ev.get("window"), (0, 0))[0]
            if local.hour + local.minute / 60 >= start_h and ev.get("text"):
                started.append((float(start_h), ev["text"]))
        for _h, text in sorted(started, key=lambda x: x[0]):   # 依發生時間排（同時段維持原順序）
            if text not in out:
                out.append(text)
        arcs = self.arcs
        if arcs is not None:
            try:
                arc = await arcs.current_arc(char)
                if arc:
                    out.append(f"（這幾天）{arc['text']}：{arc['phase_text']}")
            except Exception:
                pass
        return out

    # ---------- 基準線 ----------
    def baseline(self, char, at: float) -> tuple[float, float, float]:
        c = _raw(char)
        t = _raw(c.get("temperament"))
        tz = _tz(char)
        local = datetime.fromtimestamp(at, tz)
        h = local.hour + local.minute / 60
        peak = CHRONO_PEAK.get(t.get("chronotype", ""), 15.0)
        circ = math.cos(2 * math.pi * (h - peak) / 24)
        mood_base = float(t.get("mood_baseline", t.get("baseline_mood", 0.15)))
        soc_base = float(t.get("sociability", 0.5))
        mood = mood_base + 0.06 * circ
        energy = 0.55 + 0.25 * circ
        social = soc_base * (0.85 + 0.15 * circ)

        plans = self._cached_plans(char, at)
        act = self._resolve(char, at, plans)
        if act.name == "sleep":
            energy = 0.9
            social *= 0.6
        elif act.name in ("work", "class"):
            energy -= 0.05
            social *= 0.8
        for _st, _en, ev in self._active(char, at, plans):
            eff = _effects_of(ev)
            mood += eff.get("mood", 0.0)
            energy += eff.get("energy", 0.0)
            social += eff.get("social", 0.0)
        if self.arcs is not None:   # 劇情弧的階段效果（快取，由 current_activity/today_events 更新）
            eff = self.arcs.cached_effects(c.get("id", ""))
            mood += eff.get("mood", 0.0)
            energy += eff.get("energy", 0.0)
            social += eff.get("social", 0.0)
        return (max(-1.0, min(1.0, mood)), max(0.0, min(1.0, energy)), max(0.0, min(1.0, social)))
