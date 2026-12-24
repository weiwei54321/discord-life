"""作息與每日計畫（module B）。

角色 yaml 的 schedule 格式（缺的欄位都有預設）::

    schedule:
      timezone: Asia/Taipei
      jitter_min: 20                 # 每個時段起訖各自 ±N 分鐘（時段內也可寫 jitter_min 覆蓋）
      weekend_jitter_scale: 1.5      # 假日沿用平日時段或沒寫時段 jitter_min 時，抖動放大倍數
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
          kinds: [busy]             # 選填：事件性質（見 ARC_KIND_RULES / STATE_RULES）
          off_arc: 0.25             # 選填：角色有帶這種 kinds 的劇情弧、但現在沒在進行時，機率乘上這個數
          variants: ["今天被截稿追著跑", "離截稿只剩{n}天，一直在趕"]   # 選填：說法變體（和 text 一起抽）
          n: [2, 5]                 # 選填：text/variants 裡 {n} 的範圍（整數，含兩端）
          lasts_days: 3             # 選填：多日事件，隔天起自動延續（followups 是第 2、3… 天的說法）
          memorable: true           # 選填：重要的事，過幾天還會記得（最近 14 天的回想，見 recent_life）
          cooldown_days: 30         # 選填：上次發生後 N 天內不會再發生（看已存的每日計畫）
          max_per_year: 2           # 選填：最近 365 天內最多發生幾次
          once: true                # 選填：一輩子只發生一次（例如考上研究所）
          after: {ids: [crunch, big_deadline#2], within_days: 5}
                                    # 選填：前置條件。前 N 天（含今天）內發生過其中一件事、或在那個劇情弧裡
                                    #       （弧 id；`弧id#2` = 弧進行到第 3 個階段以後），而且那段之後自己還沒發生過，
                                    #       才可能發生。例如「客戶說稿子過了」要先趕過稿。within_days: 0 = 只看今天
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

from companion.behavior.rhythm import schedule_jitter
from companion.types import Activity, Obj

from .crossover import after_source_date, details_note, load_crossovers, pick_for_day, pick_text

DEFAULT_AVAIL = {"sleep": 0.0, "work": 0.35, "class": 0.3, "free": 1.0}
DEFAULT_PRESENCE = {"sleep": "invisible", "work": "dnd", "class": "dnd", "free": "online"}
# 睡覺時的上線狀態：大多顯示離線（invisible），約 15% 的晚上手機沒關、維持閒置（idle）。
# 以前一律 idle，角色永遠不離線，很不自然。每晚抽一次（以角色 id 與這段睡眠的開始時間當種子），同一晚不會跳來跳去。
# 角色 yaml 的 presence.sleep 寫 idle 或 invisible/offline 都走這個邏輯；寫 online/dnd 才照寫的顯示。
SLEEP_IDLE_RATE = 0.15             # 角色最上層 sleep_idle_rate 可覆蓋
_SLEEP_SOFT = ("idle", "invisible", "offline")
DEFAULT_LABEL = {"sleep": "在睡覺", "work": "在忙工作", "class": "在上課", "free": "有空"}
WINDOWS = {  # 視窗起訖（本地小時）
    "morning": (6, 12), "afternoon": (12, 18), "evening": (18, 23), "night": (23, 30),
}
WINDOW_ZH = {"morning": "早上", "afternoon": "下午", "evening": "晚上", "night": "深夜"}
CHRONO_PEAK = {"morning": 10.0, "night": 21.0}



def sleep_presence(char, sleep_from: float, configured: str = "idle") -> str:
    """這一晚睡覺時顯示什麼：大多 invisible（離線），偶爾 idle（手機沒關）。
    同一個角色、同一段睡眠永遠同一個結果（確定性）；起床後由醒著的活動決定（通常 online）。"""
    if str(configured) not in _SLEEP_SOFT:
        return str(configured)
    try:
        rate = float(_raw(char).get("sleep_idle_rate", SLEEP_IDLE_RATE))
    except (TypeError, ValueError):
        rate = SLEEP_IDLE_RATE
    from companion.behavior.rhythm import seeded_rng
    rng = seeded_rng("sleep-presence", _raw(char).get("id", ""), int(sleep_from))
    return "idle" if rng.random() < rate else "invisible"


# ---------- 生活事件 ----------
STATE_KEYS = ("mood", "energy", "social", "hunger", "sleepiness", "sickness", "stress", "anxiety",
              "irritability", "excitement", "loneliness", "boredom", "focus",
              "soreness", "chilly", "sweaty", "relaxed", "playful", "shy", "touched", "proud", "curious", "insecure")
EVENT_TAGS = ("any", "student", "worker", "office", "freelancer", "creative", "pet", "cat", "dog",
              "night_owl", "early_bird", "cooking", "gaming", "music", "sports", "outdoors", "introvert",
              "extrovert", "lives_alone", "family", "female", "scooter", "coffee", "reader", "anime")
DEFAULT_EVENTS_PATH = Path(__file__).resolve().parents[2] / "characters" / "_events.yaml"
DEFAULT_MAX_EVENTS = 4
_LIB_CACHE: dict[str, tuple[float, list[dict], dict]] = {}

# ---------- 事件與劇情弧的因果 ----------
# 事件與劇情弧都可以有 kinds（性質標籤，跟決定「誰會遇到」的 tags 不同）。常用的：
#   sick 生病｜sick_onset 開始生病（感冒那一下）｜outdoor 要出門｜active 運動/體力活｜social 跟人見面
#   party 喝酒唱歌熱鬧場合｜busy 趕工/課業壓力｜work 去上班/顧店｜leisure 休閒娛樂｜homebody 窩在家
#   bad_weather 壞天氣（區域事件）｜worry 擔心某件事｜hobby 迷上某個興趣｜relief 忙完鬆一口氣
# 劇情弧（或它目前的階段）帶著某個 kind 時，每日事件依下表調整機率（乘數；0 = 不會發生）。
ARC_KIND_RULES: dict[str, dict[str, float]] = {
    "sick": {"outdoor": 0.15, "social": 0.25, "active": 0.0, "party": 0.0, "work": 0.4,
             "sick_onset": 0.0, "sick": 1.5, "homebody": 1.8},
    "busy": {"busy": 3.0, "leisure": 0.4, "outdoor": 0.6, "social": 0.5, "party": 0.3, "homebody": 0.6,
             "relief": 0.4},          # 還在趕的時候比較少「鬆一口氣」，多半等到弧的最後一段（relief）
    "worry": {"leisure": 0.6, "party": 0.3, "outdoor": 0.7},
    "hobby": {"leisure": 1.5, "busy": 0.8},
    "relief": {"busy": 0.2, "leisure": 1.5, "social": 1.3, "relief": 2.5},
}
# 當天已知的事（區域/大樓事件、延續中的多日事件）帶來的 kind
DAY_KIND_RULES: dict[str, dict[str, float]] = {
    "bad_weather": {"outdoor": 0.2, "active": 0.3},
    "sick": {"active": 0.2, "party": 0.2},
}
# 當天預估狀態（劇情弧效果＋延續中的事件＋區域事件）超過門檻時的乘數
STATE_RULES: tuple[tuple[str, float, dict[str, float]], ...] = (
    ("sickness", 0.3, {"active": 0.0, "outdoor": 0.15, "social": 0.3, "party": 0.0, "sick_onset": 0.0}),
    ("sickness", 0.15, {"active": 0.3, "party": 0.5}),
    ("stress", 0.3, {"leisure": 0.7, "party": 0.6}),
    ("energy", -0.25, {"active": 0.3}),          # energy 是「低於」門檻（負值）時才算
)
SCOPES = ("building", "area")          # 事件的 scope：同一棟樓／整區的角色同一天一起遇到
_KEEP_RANK = {"scope": 0, "cross": 0, "cont": 1, "own": 2, "lib": 3}   # 超過每日上限時，數字大的先拿掉
WEEKDAY_ZH = "一二三四五六日"
RECENT_DAYS = 14
RECENT_LIMIT = 3
# 交集事件：任一方當天這樣就不出門見人（跳過那件交集）
CROSS_SICK_AT = 0.3        # 預估 sickness ≥ 這個數
CROSS_TIRED_AT = -0.35     # 預估 energy ≤ 這個數（很累）
AFTER_RUN_MAX = 30         # 前置條件往回找「這一段從哪天開始」最多找幾天


def _load_lib_file(path) -> tuple[list[dict], dict]:
    try:
        p = Path(path)
        mtime = p.stat().st_mtime
    except Exception:
        return [], {}
    key = str(p)
    hit = _LIB_CACHE.get(key)
    if hit and hit[0] == mtime:
        return hit[1], hit[2]
    try:
        data = yaml.load(p.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    except Exception:
        return [], {}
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
    blds = {}
    raw_b = data.get("buildings") if isinstance(data, dict) else None
    if isinstance(raw_b, dict):
        for name, members in raw_b.items():
            for cid in _as_list(members):
                blds[str(cid)] = str(name)
    _LIB_CACHE[key] = (mtime, out, blds)
    return out, blds


def load_event_library(path) -> list[dict]:
    """讀 _events.yaml（最上層 `events:` 清單或直接是清單）。讀不到/格式錯 → []。依 mtime 快取。"""
    return _load_lib_file(path)[0]


def load_buildings(path) -> dict[str, str]:
    """_events.yaml 最上層的 `buildings:`（樓名 → 住戶角色 id 清單），轉成 角色 id → 樓名。"""
    return _load_lib_file(path)[1]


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


_DOW = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}


class Scheduler:
    def __init__(self, db, clock, rng_factory, *, events_path=None, event_library: Optional[list] = None,
                 max_events_per_day: int = DEFAULT_MAX_EVENTS, event_rate: float = 1.0,
                 crossovers: Optional[list] = None, crossover_rate: float = 1.0,
                 buildings: Optional[dict] = None):
        """events_path：共用事件庫（預設 <repo>/characters/_events.yaml；找不到時試 ./characters/_events.yaml）。
        event_library：直接給事件清單（測試用；優先於 events_path）。event_rate：全域機率倍數。
        crossovers：角色交集清單（測試用；None = 讀事件庫旁邊的 _crossovers.yaml）。crossover_rate：0 = 關閉。
        buildings：角色 id → 樓名（測試用；None = 讀事件庫的 buildings:）。"""
        self.db = db
        self.clock = clock
        self.rng_factory = rng_factory
        self._plans: dict[tuple[str, str], dict] = {}
        self._provisional: set[tuple[str, str]] = set()   # 未來日子的計畫：先排著用，不存檔，到了當天重排
        self._buildings = buildings
        self.arcs = None   # 選用：companion.state.arcs.ArcManager（劇情弧；None = 不啟用）
        self.events_path = events_path
        self._library = event_library
        self.max_events_per_day = int(max_events_per_day)
        self.event_rate = float(event_rate)
        self._crossovers = crossovers
        self.crossover_rate = float(crossover_rate)
        self.weather = None   # 選用：companion.state.weather.Weather（None = 不看真實天氣）
        # 已存計畫裡真的發生過的事件：角色 id → {日期: 事件 id 集合}（冷卻、每年上限、前置條件、說法輪替用）
        self._hist: dict[str, dict[str, frozenset]] = {}
        self._chars: dict[str, Any] = {}       # 排過計畫的角色（交集要看另一方那天身體狀況）
        self._xday: dict[str, list[str]] = {}  # 日期 → 那天因為有人生病/很累而拿掉的交集 id（當天以前的才記）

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
    def building_map(self) -> dict[str, str]:
        if self._buildings is not None:
            return self._buildings
        if self._library is not None:
            return {}
        if self.events_path:
            return load_buildings(self.events_path)
        if DEFAULT_EVENTS_PATH.exists():
            return load_buildings(DEFAULT_EVENTS_PATH)
        return load_buildings(os.path.join("characters", "_events.yaml"))

    def _scope_key(self, char, scope: str) -> str:
        """scope 事件的共用種子鍵：area = 整區一起；building = 同一棟（角色 yaml 的 building 優先，
        其次事件庫的 buildings:；都沒有就自己一棟）。"""
        if scope == "area":
            return "area"
        c = _raw(char)
        b = c.get("building") or self.building_map.get(str(c.get("id")))
        return f"building:{b}" if b else f"solo:{c.get('id')}"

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

    @staticmethod
    def _block_jitter(s: dict, b: dict, day_type: str) -> float:
        """時段起訖的抖動（±分鐘）。時段自己的 jitter_min 優先，其次 schedule.jitter_min（預設 20）。
        假日起床/作息比較隨性：假日沒有自己的時段表（沿用平日）或沒寫時段 jitter_min 時，乘上
        weekend_jitter_scale（預設 1.5）。jitter_min: 0 永遠是 0。"""
        try:
            base = float(s.get("jitter_min", 20))
            own = b.get("jitter_min")
            if day_type == "weekend":
                scale = float(s.get("weekend_jitter_scale", 1.5))
                if own is not None and s.get("weekend"):
                    return max(0.0, float(own))
                return max(0.0, float(own if own is not None else base) * scale)
            return max(0.0, float(own if own is not None else base))
        except (TypeError, ValueError):
            return 20.0

    def _blocks(self, char, d: _date) -> list[dict]:
        s = self._sched(char)
        b = s.get(self._day_type(d)) or s.get("weekday") or []
        return [x for x in b if isinstance(x, dict)]

    # ---------- 每日計畫 ----------
    def _today_iso(self, char) -> str:
        try:
            return datetime.fromtimestamp(self.clock.now(), _tz(char)).date().isoformat()
        except Exception:
            return "9999-12-31"

    async def plan_for(self, char, date_str: str) -> dict:
        cid = _raw(char)["id"]
        self._chars[cid] = char
        key = (cid, date_str)
        future = date_str > self._today_iso(char)
        if key in self._plans and (key not in self._provisional or future):
            return self._plans[key]
        row = await self.db.fetchone(
            "SELECT plan_json FROM daily_plans WHERE character_id=? AND date=?", (cid, date_str))
        ctx = None
        if row and row.get("plan_json"):
            plan = json.loads(row["plan_json"])
            new = False
        else:
            ctx = await self._gen_ctx(char, date_str)
            plan = self._generate(char, date_str, ctx)
            new = True
        if "cross" not in plan:       # 新計畫，或升級前就排好的舊計畫：補上角色交集（每個角色算出來都一樣）
            arc = ctx.get("arc") if ctx is not None else await self._arc_on(char, date_str)
            cross = await self._cross_events(cid, date_str, own=plan, arc=arc, future=future)
            plan["cross"] = [e["id"] for e in cross]
            events = list(plan.get("events") or []) + cross
            if new:                   # 交集也算在每日上限內（拿掉的是自己/共用事件，交集兩邊要一致）
                events = self._trim(events, self._cap(char))
            plan["events"] = events
            new = True
        if new and not future:        # 未來的計畫不存：劇情弧可能還會變，到了當天再依當時情況重排
            await self._save_plan(cid, date_str, plan)
        if future:
            self._provisional.add(key)
        else:
            self._provisional.discard(key)
        self._plans[key] = plan
        return plan

    async def _arc_on(self, char, date_str: str) -> Optional[dict]:
        arcs = self.arcs
        if arcs is None or not getattr(arcs, "enabled", True):
            return None
        try:
            return await arcs.arc_on(char, _date.fromisoformat(date_str))
        except Exception:
            return None

    async def _history(self, cid: str) -> dict[str, frozenset]:
        """角色已存計畫裡發生過的事件（第一次用時從 daily_plans 讀進來，之後由 _save_plan 更新）。
        只認已存的計畫，所以重開機、換一個程序重跑，算出來都一樣。"""
        h = self._hist.get(cid)
        if h is None:
            h = {}
            if self.db is not None:
                try:
                    rows = await self.db.fetchall(
                        "SELECT date, plan_json FROM daily_plans WHERE character_id=?", (cid,))
                except Exception:
                    rows = []
                for r in rows:
                    try:
                        h[str(r["date"])] = self._happened_ids(json.loads(r["plan_json"]))
                    except Exception:
                        continue
            self._hist[cid] = h
        return h

    @staticmethod
    def _happened_ids(plan: dict) -> frozenset:
        """計畫裡「真的發生」的事件 id：不含延續（同一件事的第 2 天以後）和定案沒發生的天氣事件。"""
        return frozenset(str(e.get("id")) for e in (plan.get("events") or [])
                         if isinstance(e, dict) and e.get("src") != "cont" and e.get("wx") is not False)

    @staticmethod
    def _after_need(evs) -> int:
        n = 0
        for ev in evs:
            spec = Scheduler._after_of(_raw(ev))
            if spec:
                n = max(n, spec[1])
        return n

    @staticmethod
    def _after_of(ev: dict) -> Optional[tuple[list[str], int]]:
        """事件的前置條件 → ([id 或 弧id#階段], 往前看幾天)；沒有 → None。
        寫法：`after: 某id`、`after: [a, b]`、`after: {id: a, within_days: 3}`、`after: {ids: [a, b], within_days: 3}`。"""
        a = ev.get("after")
        if not a:
            return None
        n = ev.get("within_days", 7)
        if isinstance(a, dict):
            ids = _as_list(a.get("ids") if a.get("ids") is not None else a.get("id"))
            n = a.get("within_days", n)
        else:
            ids = _as_list(a)
        try:
            n = max(0, int(n))
        except (TypeError, ValueError):
            n = 7
        ids = [str(x) for x in ids if x]
        return (ids, n) if ids else None

    async def _gen_ctx(self, char, date_str: str) -> dict:
        """排每日事件要參考的前後文：那天進行中的劇情弧、前一天的計畫（多日事件延續用）、
        已存計畫裡發生過的事（冷卻/前置條件）、前置條件要看的前幾天劇情弧。"""
        ctx: dict = {"arc": None, "arc_kinds_possible": set(), "prev": None}
        arcs = self.arcs
        if arcs is not None and getattr(arcs, "enabled", True):
            try:
                from .arcs import templates
                ctx["arc_kinds_possible"] = {k for t in templates(char)
                                             for k in (t.get("kinds") or []) + [x for p in t["phases"]
                                                                                for x in p.get("kinds") or []]}
                ctx["arc"] = await arcs.arc_on(char, _date.fromisoformat(date_str))
            except Exception:
                ctx["arc"] = None
        cid = _raw(char)["id"]
        yday = (_date.fromisoformat(date_str) - timedelta(days=1)).isoformat()
        prev = self._plans.get((cid, yday))
        if prev is None and self.db is not None:
            try:
                row = await self.db.fetchone(
                    "SELECT plan_json FROM daily_plans WHERE character_id=? AND date=?", (cid, yday))
                prev = json.loads(row["plan_json"]) if row and row.get("plan_json") else None
            except Exception:
                prev = None
        ctx["prev"] = prev
        ctx["hist"] = await self._history(cid)
        # 前置條件可能指向劇情弧：把前幾天的弧（id, 階段）先查好，_generate 是同步的
        need = self._after_need(list(self._sched(char).get("random_events") or []) + list(self.library or []))
        back: dict[str, tuple[str, int]] = {}
        if need and arcs is not None and getattr(arcs, "enabled", True):
            d0 = _date.fromisoformat(date_str)
            for k in range(1, need + AFTER_RUN_MAX + 1):
                a = await self._arc_on(char, (d0 - timedelta(days=k)).isoformat())
                if a:
                    back[(d0 - timedelta(days=k)).isoformat()] = (str(a.get("arc_id")), int(a.get("phase_idx") or 0))
                elif k > need:
                    break
        ctx["arcs_back"] = back
        return ctx

    def _cap(self, char) -> int:
        try:
            return int(self._sched(char).get("max_events_per_day", self.max_events_per_day))
        except (TypeError, ValueError):
            return self.max_events_per_day

    @staticmethod
    def _trim(events: list[dict], cap: int) -> list[dict]:
        """超過每日上限時，從優先度最低（共用事件 → 自己的事件 → 延續中的事件）、排在後面的開始拿掉。
        大樓/區域事件與角色交集不拿掉：別的角色那天也有。"""
        out = list(events)
        while len(out) > max(0, cap):
            cand = [(_KEEP_RANK.get(e.get("src"), 3), i) for i, e in enumerate(out)
                    if _KEEP_RANK.get(e.get("src"), 3) > 0]
            if not cand:
                break
            out.pop(max(cand)[1])
        return out

    async def _save_plan(self, cid: str, date_str: str, plan: dict) -> None:
        await self.db.execute(
            "INSERT OR REPLACE INTO daily_plans(character_id, date, plan_json) VALUES (?,?,?)",
            (cid, date_str, json.dumps(plan, ensure_ascii=False)))
        if cid in self._hist:
            self._hist[cid][date_str] = self._happened_ids(plan)

    def _cross_day_ok(self, e: dict, d: _date) -> bool:
        return self._day_ok(e, d, self._day_type(d))

    @staticmethod
    def _unwell(events: list[dict], arc: Optional[dict]) -> bool:
        """這天生病或很累（不會出門見人）：劇情弧是生病類，或劇情弧＋當天自己的事件（含延續）
        加起來 sickness 偏高 / energy 很低。交集事件本身不算。"""
        if arc and "sick" in (arc.get("kinds") or []):
            return True
        st: dict[str, float] = {}
        for k, v in ((arc or {}).get("effects") or {}).items():
            st[k] = st.get(k, 0.0) + float(v or 0.0)
        for e in events or []:
            if not isinstance(e, dict) or e.get("src") == "cross" or e.get("wx") is False:
                continue
            for k, v in (e.get("effects") or {}).items():
                try:
                    st[k] = st.get(k, 0.0) + float(v)
                except (TypeError, ValueError):
                    continue
        return st.get("sickness", 0.0) >= CROSS_SICK_AT or st.get("energy", 0.0) <= CROSS_TIRED_AT

    def _party_char(self, pid: str):
        """交集另一方的角色設定：排過計畫的優先；還沒見過就從事件庫旁邊的角色檔讀（只在用真的事件檔時）。
        這樣第一天、或某個角色當天還沒排計畫時，也一樣看得到他的身體狀況，結果不受排程順序影響。"""
        ch = self._chars.get(pid)
        if ch is not None or self._crossovers is not None or self._library is not None:
            return ch
        base = Path(self.events_path) if self.events_path else DEFAULT_EVENTS_PATH
        f = base.with_name(f"{pid}.yaml")
        try:
            data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        except Exception:
            return None
        if not isinstance(data, dict) or not isinstance(data.get("schedule"), dict):
            return None
        data["id"] = str(data.get("id") or pid)
        if data["id"] != pid:
            return None
        ch = Obj(data)
        self._chars[pid] = ch
        return ch

    async def _party_unwell(self, pid: str, date_str: str, me: Optional[tuple[str, dict, Optional[dict]]]) -> bool:
        """交集的某一方那天是不是生病/很累。自己 → 用剛排好的計畫；別人 → 那天正式的計畫（已存或已排定），
        沒有就照同一套種子先排一份看看（不存）。兩邊算出來的都是「當天」的狀態，不管誰先排計畫：
        - 對方今天的劇情弧可能還沒擲（擲骰在他自己推進弧的時候）→ 先幫他推進到今天（冪等、用同一個日期種子），
          不然先排計畫的人會看到「還沒感冒」的阿晴；
        - 前一天先排好的「明天」暫定計畫是照當時的弧推的，不算數，今天重排一份；
        - 他的昨天還沒排 → 先排（他自己排今天前也會先排昨天），多日事件的延續才對得上。
        認不得的角色當作沒事。"""
        if me is not None and pid == me[0]:
            return self._unwell(me[1].get("events") or [], me[2])
        ch = self._party_char(pid)
        if ch is None:
            return False
        today = date_str == self._today_iso(ch)
        arcs = self.arcs
        if today and arcs is not None and getattr(arcs, "enabled", True):
            try:
                await arcs.advance(ch)
            except Exception:
                pass
        key = (pid, date_str)
        plan = self._plans.get(key) if key not in self._provisional else None
        if plan is None and self.db is not None:
            try:
                row = await self.db.fetchone(
                    "SELECT plan_json FROM daily_plans WHERE character_id=? AND date=?", (pid, date_str))
                plan = json.loads(row["plan_json"]) if row and row.get("plan_json") else None
            except Exception:
                plan = None
        if plan is None:
            if today:
                # 他自己排今天之前一定會先排昨天（current_activity 排前後各一天），延續中的事件看的是昨天的計畫：
                # 昨天還沒排就先照同一套規則排好存起來，暫排的今天才會跟他之後自己排的一樣
                yday = (_date.fromisoformat(date_str) - timedelta(days=1)).isoformat()
                await self.plan_for(ch, yday)
            ctx = await self._gen_ctx(ch, date_str)
            plan, arc = self._generate(ch, date_str, ctx), ctx.get("arc")
        else:
            arc = await self._arc_on(ch, date_str)
        return self._unwell(plan.get("events") or [], arc)

    async def _cross_day(self, date_str: str, me: Optional[tuple[str, dict, Optional[dict]]] = None,
                         future: bool = False, _depth: int = 0) -> list[tuple[dict, Any]]:
        """這天真的發生的交集（所有角色共用同一份）：骰子抽到的，再拿掉任一方生病或很累的，
        以及前置交集那天被拿掉的（沒送晚餐就不會還便當盒）。
        當天以前的結果第一次算出來就存進 kv，之後不管哪個角色、重開機都照這份；未來的日子只是暫定，不存。"""
        lib = self.crossover_library
        if not lib or self.crossover_rate <= 0:
            return []
        picked = pick_for_day(lib, date_str, self.rng_factory, self._cross_day_ok, self.crossover_rate)
        if not picked:
            return []
        # 存的是「拿掉了哪些」：事件庫之後增減，骰子抽到的照常算，只有拿掉的決定固定下來
        dropped = None if future else await self._cross_saved(date_str)
        if dropped is None:
            dropped = []
            for ev, _rng in picked:
                if any([await self._party_unwell(str(p), date_str, me) for p in ev["texts"]]):
                    dropped.append(str(ev["id"]))
                    continue
                src = after_source_date(lib, ev, date_str, self.rng_factory, self._cross_day_ok, self.crossover_rate)
                if src and _depth < 30:
                    a = ev.get("after")
                    aid = str(a.get("id") if isinstance(a, dict) else a)
                    before = await self._cross_day(src, None, False, _depth + 1)
                    if not any(str(e["id"]) == aid for e, _r in before):
                        dropped.append(str(ev["id"]))
            if not future:
                await self._cross_store(date_str, dropped)
        return [(ev, rng) for ev, rng in picked if str(ev["id"]) not in dropped]

    async def _cross_saved(self, date_str: str) -> Optional[list[str]]:
        if date_str in self._xday:
            return self._xday[date_str]
        if self.db is None:
            return None
        try:
            row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (f"crossdrop:{date_str}",))
        except Exception:
            return None
        if not row:
            return None
        try:
            ids = [str(x) for x in json.loads(row["value"])]
        except Exception:
            return None
        self._xday[date_str] = ids
        return ids

    async def _cross_store(self, date_str: str, ids: list[str]) -> None:
        self._xday[date_str] = list(ids)
        if self.db is None:
            return
        try:
            await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)",
                                  (f"crossdrop:{date_str}", json.dumps(list(ids))))
        except Exception:
            pass

    async def _cross_events(self, cid: str, date_str: str, own: Optional[dict] = None,
                            arc: Optional[dict] = None, future: bool = False) -> list[dict]:
        out = []
        me = (cid, own or {}, arc)
        for ev, rng in await self._cross_day(date_str, me, future):
            name, lo, hi = self._window(ev, rng)       # 時段也是共用的亂數：兩個人記得的時間一樣
            if cid in ev["texts"]:
                mine = {"id": f"x_{ev['id']}", "text": pick_text(ev, cid, date_str, self.rng_factory),
                        "effects": _raw(ev.get("effects")).get(cid) or {},
                        "status": _raw(ev.get("status")).get(cid) or ""}
                memo = ev.get("memorable")      # 交集也可以是值得之後提起的事（true，或 角色 id → true/false）
                if isinstance(memo, dict) or isinstance(memo, Obj):
                    memo = _raw(memo).get(cid)
                if memo:
                    mine["memorable"] = True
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
        raw_days = ev.get("days") or "any"
        if isinstance(raw_days, (list, tuple)):        # 指定星期幾：[mon, tue, thu, fri, sat] 或 0–6（週一=0）
            allow = set()
            for x in raw_days:
                x = str(x).strip().lower()[:3]
                if x.isdigit():
                    allow.add(int(x) % 7)
                elif x in _DOW:
                    allow.add(_DOW[x])
            if allow and d.weekday() not in allow:
                return False
        else:
            days = str(raw_days)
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
        kinds = [str(k) for k in _as_list(ev.get("kinds"))]
        if kinds:
            out["kinds"] = kinds
        try:
            lasts = int(ev.get("lasts_days") or 1)
        except (TypeError, ValueError):
            lasts = 1
        if lasts > 1:
            out["lasts"], out["day"] = lasts, 1
            for k in ("days", "months"):      # 延續時要再檢查哪些日子會發生
                if ev.get(k):
                    out[k] = ev[k] if k == "days" else list(_as_list(ev[k]))
            fu = [str(x) for x in _as_list(ev.get("followups")) if x]
            if fu:
                out["followups"] = fu
        memo = ev.get("memorable")
        if memo or (memo is None and "sick" in kinds and eff.get("sickness", 0.0) >= 0.3):
            out["memo"] = True
        return out

    def _pick_text(self, ev: dict, seed: str, hist: Optional[dict] = None, cid: str = "") -> str:
        """text 與 variants 裡抽一句；{n} 換成 n: [lo, hi] 範圍內的整數。用自己的亂數流，不影響其他擲骰。
        給了 hist（已存計畫裡發生過的事）時改成輪流講：這件事之前發生過 k 次，就用第 k 輪洗牌後的那一句，
        每一輪每種說法剛好用一次，一年下來不會有哪一句特別多。"""
        pool = [str(ev.get("text") or "")] + [str(v) for v in _as_list(ev.get("variants")) if v]
        if len(pool) == 1 and "{n}" not in pool[0]:
            return pool[0]
        r = self.rng_factory(f"text:{seed}:{ev.get('id')}")
        if hist is not None and len(pool) > 1:
            eid = str(ev.get("id"))
            day = seed.rsplit(":", 1)[-1]
            k = sum(1 for ds, ids in hist.items() if ds < day and eid in ids)
            order = list(range(len(pool)))
            self.rng_factory(f"textcycle:{cid}:{eid}:{k // len(pool)}").shuffle(order)
            t = pool[order[k % len(pool)]]
            r.random()               # 跟抽籤版一樣先用掉一個數，{n} 的結果才穩定
        else:
            t = pool[int(r.random() * len(pool)) % len(pool)]
        if "{n}" in t:
            rng_n = _as_list(ev.get("n")) or [2, 5]
            try:
                lo, hi = int(rng_n[0]), int(rng_n[-1])
            except (TypeError, ValueError):
                lo, hi = 2, 5
            t = t.replace("{n}", str(r.randint(min(lo, hi), max(lo, hi))))
        return t

    def _char_opt(self, char, key: str, default=None):
        c = _raw(char)
        if key in c:
            return c[key]
        return self._sched(char).get(key, default)

    # ---------- 因果：劇情弧 / 狀態 / 當天已知的事 → 事件機率 ----------
    @staticmethod
    def _kind_mult(ev: dict, cx: dict) -> float:
        kinds = {str(k) for k in _as_list(ev.get("kinds"))}
        st = cx["state"]
        m = 1.0
        avoid = _raw(ev.get("avoid_state"))
        for k, v in avoid.items():
            try:
                if st.get(str(k), 0.0) >= float(v):
                    return 0.0
            except (TypeError, ValueError):
                continue
        if not kinds:
            return m
        for ak in cx["arc_kinds"]:
            rules = ARC_KIND_RULES.get(ak, {})
            for k in kinds:
                m *= rules.get(k, 1.0)
        off = ev.get("off_arc")
        if off is not None and kinds & cx["possible"] and not kinds & cx["arc_kinds"]:
            try:
                m *= max(0.0, float(off))
            except (TypeError, ValueError):
                pass
        for dk in cx["day_kinds"]:
            rules = DAY_KIND_RULES.get(dk, {})
            for k in kinds:
                m *= rules.get(k, 1.0)
        for dim, thr, rules in STATE_RULES:
            v = st.get(dim, 0.0)
            if (v <= thr) if thr < 0 else (v >= thr):
                for k in kinds:
                    m *= rules.get(k, 1.0)
        return m

    def _continuations(self, prev: Optional[dict], d: Optional[_date] = None, day_type: str = "",
                       own: Optional[list] = None) -> list[dict]:
        """前一天還沒結束的多日事件 → 今天的延續（效果逐日減弱，說法用 followups）。
        給了 d/day_type 時也要符合事件的 days/months（例如平日限定的裝潢不會延續到週六）；
        不符合的那天就不延續，事件也就此提前結束（隔天的前一天計畫裡已經沒有它）。"""
        out = []
        for pe in (prev or {}).get("events") or []:
            if not isinstance(pe, dict) or pe.get("src") == "cross" or pe.get("wx") is False:
                continue
            try:
                n, k = int(pe.get("lasts") or 1), int(pe.get("day") or 1)
            except (TypeError, ValueError):
                continue
            if k >= n:
                continue
            if d is not None and day_type:
                rule = pe if ("days" in pe or "months" in pe) else self._event_src(str(pe.get("id")), own)
                if not self._day_ok(rule, d, day_type):
                    continue
            base = pe.get("base_text") or pe.get("text") or ""
            fu = pe.get("followups") or []
            text = fu[k - 1] if k - 1 < len(fu) else f"{base}（已經第 {k + 1} 天了）"
            f = max(0.3, 1.0 - 0.25 * k)
            eff = {kk: round(float(v) * f, 3) for kk, v in (pe.get("effects") or {}).items()}
            c = {kk: vv for kk, vv in pe.items() if kk not in ("wx",)}
            c.update({"src": "cont", "text": text, "base_text": base, "effects": eff, "day": k + 1,
                      "mood": eff.get("mood", 0.0), "energy": eff.get("energy", 0.0),
                      "social": eff.get("social", 0.0)})
            c.pop("memo", None)
            out.append(c)
        return out

    def _event_src(self, eid: str, own: Optional[list] = None) -> dict:
        """依 id 找事件原本的設定（角色自己的優先，其次事件庫）；舊計畫沒存 days/months 時用。找不到回空 dict。"""
        for ev in list(own or []) + list(self.library or []):
            ev = _raw(ev)
            if str(ev.get("id")) == eid:
                return ev
        return {}

    def _scoped_events(self, char, date_str: str, d: _date, day_type: str, tags: set[str]) -> list[dict]:
        """大樓/區域事件：用「範圍 + 事件 id + 日期」當種子，同棟（或全區）的角色同一天一起遇到，
        時段也一樣。不乘角色的 event_rate（不然同一棟的人會對不上）。"""
        out = []
        for ev in self.library:
            scope = ev.get("scope")
            if scope not in SCOPES:
                continue
            srng = self.rng_factory(f"scope:{self._scope_key(char, scope)}:{ev['id']}:{date_str}")
            if srng.random() >= float(ev.get("prob", 0.02)) or not self._day_ok(ev, d, day_type):
                continue
            name, lo, hi = self._window(ev, srng)
            if not tags.intersection(ev.get("tags") or ["any"]):
                continue
            # 說法變體也用「範圍 + 日期」當種子：同棟（或全區）的人同一天說法一致
            out.append(self._plan_event({**ev, "text": self._pick_text(ev, f"{self._scope_key(char, scope)}:{date_str}")},
                                        "scope", name, lo, hi, 0))
        return out

    def _generate(self, char, date_str: str, ctx: Optional[dict] = None) -> dict:
        """排一天的計畫。ctx（選填，plan_for 會給）：{"arc": 那天的劇情弧, "arc_kinds_possible": 角色劇情弧
        帶得到的 kinds, "prev": 前一天的計畫}。沒有 ctx 時只看當天（舊行為，測試直接呼叫用）。"""
        ctx = ctx or {}
        cid = _raw(char)["id"]
        rng = self.rng_factory(f"{cid}:{date_str}")
        d = _date.fromisoformat(date_str)
        day_type = self._day_type(d)
        s = self._sched(char)
        blocks = self._blocks(char, d)
        jits = [self._block_jitter(s, b, day_type) for b in blocks]
        jitter = schedule_jitter(rng, jits, cid, date_str)   # 有尾巴、跟前一天相關；擲骰次數不變
        cap = self._cap(char)
        lib = self.library
        use_lib = bool(lib) and self._char_opt(char, "shared_events", True) is not False
        tags = {str(t) for t in _as_list(self._char_opt(char, "event_tags"))} | {"any"}
        try:
            rate = float(self._char_opt(char, "event_rate", 1.0)) * self.event_rate
        except (TypeError, ValueError):
            rate = self.event_rate
        seed = f"{cid}:{date_str}"

        # 0) 當天已知的事：延續中的多日事件、大樓/區域事件、劇情弧 → 當天的預估狀態與性質
        conts = self._continuations(ctx.get("prev"), d, day_type, s.get("random_events") or [])
        scoped = self._scoped_events(char, date_str, d, day_type, tags) if use_lib and rate > 0 else []
        arc = ctx.get("arc") or None
        state: dict[str, float] = {}
        for k, v in ((arc or {}).get("effects") or {}).items():
            state[k] = state.get(k, 0.0) + float(v)
        day_kinds: set[str] = set()
        for e in conts + scoped:
            for k, v in (e.get("effects") or {}).items():
                state[k] = state.get(k, 0.0) + float(v)
            day_kinds |= set(e.get("kinds") or [])
        cx = {"state": state, "arc_kinds": set((arc or {}).get("kinds") or []),
              "possible": set(ctx.get("arc_kinds_possible") or ()), "day_kinds": day_kinds}
        taken = {e["id"] for e in conts + scoped}
        excl: set[str] = set()
        for e in conts + scoped:
            src_ev = next((x for x in lib if str(x.get("id")) == e["id"]), None) or {}
            excl |= {str(x) for x in _as_list(src_ev.get("excludes"))}

        # 1) 角色自己的事件（擲骰順序與舊版相同；機率依劇情弧/狀態調整）
        own: list[dict] = []
        for i, ev in enumerate(s.get("random_events") or []):
            ev = _raw(ev)
            if rng.random() < float(ev.get("prob", 0.1)) * self._kind_mult(ev, cx):
                name, lo, hi = self._window(ev, rng)
                if not self._day_ok(ev, d, day_type):
                    continue
                if ev.get("id") is not None and (str(ev["id"]) in taken or str(ev["id"]) in excl):
                    continue
                if not self._hist_ok(ev, d, ctx):
                    continue
                own.append(self._plan_event({**ev, "text": self._pick_text(ev, seed, ctx.get("hist"), cid)},
                                            "own", name, lo, hi, i))
        events: list[dict] = own + scoped + conts
        # 2) 共用事件庫（另一條亂數流，事件庫增減不影響上面）
        libev: list[dict] = []
        if use_lib and len(events) < cap:
            lrng = self.rng_factory(f"{cid}:{date_str}:events")
            rolled = []
            own_ids = {str(_raw(e).get("id")) for e in s.get("random_events") or [] if _raw(e).get("id") is not None}
            for ev in lib:
                r = lrng.random()   # 每筆都抽，讓標籤/日期條件不影響其他事件的結果
                if ev.get("scope") in SCOPES:
                    continue        # 大樓/區域事件上面已經用共用種子決定過
                if str(ev.get("id")) in own_ids:
                    continue        # 角色自己有同 id 的版本（例如小雨的趕稿）→ 用自己的，共用的不擲
                if r >= float(ev.get("prob", 0.02)) * rate * self._kind_mult(ev, cx):
                    continue
                if not tags.intersection(ev.get("tags") or ["any"]) or not self._day_ok(ev, d, day_type):
                    continue
                if not self._hist_ok(ev, d, ctx):
                    continue
                rolled.append(ev)
            lrng.shuffle(rolled)
            taken |= {e["id"] for e in events}
            for ev in s.get("random_events") or []:
                ev = _raw(ev)
                if ev.get("id") is not None and str(ev["id"]) in taken:
                    excl |= {str(x) for x in _as_list(ev.get("excludes"))}
            for i, ev in enumerate(rolled):
                if len(events) + len(libev) >= cap:
                    break
                eid = str(ev["id"])
                ex = {str(x) for x in _as_list(ev.get("excludes"))}
                if eid in taken or eid in excl or ex & taken:
                    continue
                name, lo, hi = self._window(ev, lrng)
                libev.append(self._plan_event({**ev, "text": self._pick_text(ev, seed, ctx.get("hist"), cid)},
                                              "lib", name, lo, hi, i))
                taken.add(eid)
                excl |= ex
        events += libev
        events = self._drop_conflicts(events, state, self.rng_factory(f"{seed}:conflict"))
        events = self._trim(events, cap)
        return {"date": date_str, "day_type": day_type, "jitter": jitter, "events": events}

    def _hist_ok(self, ev: dict, d: _date, ctx: dict) -> bool:
        """冷卻、每年上限、只發生一次、前置條件。只看已存的計畫（ctx["hist"]）與劇情弧紀錄，結果可重現。
        沒有前後文（測試直接呼叫 _generate）時不檢查，跟舊行為一樣。"""
        hist = ctx.get("hist")
        if hist is None:
            return True
        eid = str(ev.get("id"))
        day = d.isoformat()

        def on(k: int) -> bool:             # k 天前發生過這件事
            return eid in hist.get((d - timedelta(days=k)).isoformat(), ())
        if ev.get("once") and any(eid in ids for ds, ids in hist.items() if ds < day):
            return False
        try:
            cd = int(ev.get("cooldown_days") or 0)
            cap = int(ev["max_per_year"]) if ev.get("max_per_year") is not None else None
        except (TypeError, ValueError):
            cd, cap = 0, None
        if cd > 0 and any(on(k) for k in range(1, cd + 1)):
            return False
        if cap is not None and sum(1 for k in range(1, 366) if on(k)) >= cap:
            return False
        spec = self._after_of(ev)
        if spec:
            ids, within = spec
            back = dict(ctx.get("arcs_back") or {})
            arc = ctx.get("arc")
            if arc:
                back[day] = (str(arc.get("arc_id")), int(arc.get("phase_idx") or 0))

            def pre(k: int, whole_arc: bool = False) -> bool:   # k 天前（0 = 今天）前置條件成立
                ds = (d - timedelta(days=k)).isoformat()
                got = hist.get(ds, ()) if k > 0 else ()
                a = back.get(ds)
                for x in ids:
                    if x in got:
                        return True
                    if a:
                        aid, _, ph = x.partition("#")
                        try:
                            if a[0] == aid and (whole_arc or a[1] >= int(ph or 0)):
                                return True
                        except ValueError:
                            continue
                return False
            hit = next((k for k in range(0, within + 1) if pre(k)), None)
            if hit is None:
                return False
            # 這一段前置從哪天開始：連續成立的日子往回找；指定階段的弧，整個弧（前面的階段）都算同一段，
            # 所以大案子剛開始時趕過一次稿、過了稿，快交稿時不會再「過稿」一次
            start = hit
            while start + 1 <= hit + AFTER_RUN_MAX and pre(start + 1, whole_arc=True):
                start += 1
            if any(on(k) for k in range(1, start + 1)):
                return False               # 這一段之後已經發生過了（一次趕稿只會過稿一次）
        return True

    @staticmethod
    def _drop_conflicts(events: list[dict], state: dict[str, float], rng) -> list[dict]:
        """同一天生病（抽到 sick 類事件、感冒延續中、或預估 sickness 偏高）又抽到「出門/運動/聚會」：
        運動和聚會一定拿掉，出門/見人大多拿掉（一成機率是硬撐著去）。
        只拿掉自己/共用事件；大樓事件、交集、延續中的事件不動。"""
        sick = state.get("sickness", 0.0) + sum(float((e.get("effects") or {}).get("sickness", 0.0))
                                                for e in events if e.get("src") in ("own", "lib"))
        if sick < 0.25 and not any("sick" in (e.get("kinds") or []) for e in events):
            return events
        out = []
        for e in events:
            k = set(e.get("kinds") or [])
            if e.get("src") in ("own", "lib") and "sick" not in k:
                if k & {"active", "party"}:
                    continue
                if k & {"outdoor", "social"} and rng.random() >= 0.1:
                    continue
            out.append(e)
        return out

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
        sleep_from = None
        if cover:
            st, en, _, b = max(cover, key=lambda iv: (iv[0], iv[2]))
            name = b.get("activity") or b.get("name") or "free"
            until = min([en] + later_starts)
            avail = float(b.get("availability", DEFAULT_AVAIL.get(name, 0.5)))
            label = b.get("label") or DEFAULT_LABEL.get(name, name)
            sleep_from = st
        else:
            name = "free"
            until = min(later_starts) if later_starts else at + 6 * 3600
            avail = DEFAULT_AVAIL["free"]
            label = self._sched(char).get("free_label") or DEFAULT_LABEL["free"]
        presence = pres.get(name, "online")
        if name == "sleep" and sleep_from is not None:
            presence = sleep_presence(char, sleep_from, presence)
        return Activity(name=name, availability=avail, until=until,
                        presence=presence,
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
        """at 時所有生效事件的效果加總（所有狀態鍵）。同步、不碰 DB：計畫要先由 current_activity/plan_for 載入。
        劇情弧目前階段的細部狀態效果（例如感冒弧的 sickness、趕稿弧的 stress）也加進來，StateEngine 經由這裡吃到；
        弧的 mood/energy/social 已在 baseline 處理，這裡不重複加。"""
        out: dict[str, float] = {}
        for _st, _en, ev in self._active(char, at, self._cached_plans(char, at)):
            for k, v in _effects_of(ev).items():
                out[k] = out.get(k, 0.0) + v
        if self.arcs is not None:
            try:
                for k, v in (self.arcs.cached_effects(_raw(char)["id"]) or {}).items():
                    if k in STATE_KEYS and k not in ("mood", "energy", "social") and v:
                        out[k] = out.get(k, 0.0) + float(v)
            except Exception:
                pass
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

    # ---------- 劇情弧階段的說法變體 ----------
    @staticmethod
    def _arc_phases(char, arc_id: str) -> list[dict]:
        """角色 yaml 裡某個弧的階段（篩法跟 arcs.templates 一樣：有 text 的才算）。"""
        for t in _raw(char).get("arcs") or []:
            t = _raw(t)
            if isinstance(t, dict) and str(t.get("id")) == str(arc_id):
                return [_raw(p) for p in t.get("phases") or [] if isinstance(_raw(p), dict) and _raw(p).get("text")]
        return []

    @classmethod
    def _phase_pool(cls, char, arc_id: str, idx: int) -> list[str]:
        """某個弧第 idx 個階段的 [text, *variants]。"""
        phases = cls._arc_phases(char, arc_id)
        if 0 <= idx < len(phases):
            p = phases[idx]
            return [str(p["text"])] + [str(v) for v in _as_list(p.get("variants")) if v]
        return []

    def _phase_text(self, char, arc_id: str, idx: int, start_iso: str, default: str) -> str:
        """同一次弧、同一個階段永遠是同一句（種子 = 角色 + 弧 + 開始日 + 階段）；下次再遇到同一個弧才可能換說法。"""
        pool = self._phase_pool(char, arc_id, idx)
        if len(pool) <= 1:
            return default
        r = self.rng_factory(f"arcphase:{_raw(char).get('id')}:{arc_id}:{start_iso}:{idx}")
        return pool[int(r.random() * len(pool)) % len(pool)]

    def _vary_arc(self, char, arc: Optional[dict]) -> Optional[dict]:
        """把劇情弧（ArcManager 快取裡的那份）目前階段的說法換成這次抽到的變體；已換過就不動。
        換在快取的物件上，所以 prompt 的 mention_hint 也會拿到同一句。"""
        if not arc or arc.get("_phase_base") is not None:
            return arc
        try:
            start = datetime.fromtimestamp(float(arc["started_at"]), _tz(char)).date().isoformat()
            base = str(arc.get("phase_text") or "")
            arc["_phase_base"] = base
            arc["phase_text"] = self._phase_text(char, str(arc.get("arc_id")), int(arc.get("phase_idx") or 0),
                                                 start, base)
        except Exception:
            pass
        return arc

    async def current_activity(self, char, at: Optional[float] = None) -> Activity:
        at = self.clock.now() if at is None else at
        arcs = self.arcs
        if arcs is not None:          # 先推進劇情弧，今天的計畫才會依今天的弧來排
            try:
                self._vary_arc(char, await arcs.advance(char))
            except Exception:
                pass
        tz = _tz(char)
        today = datetime.fromtimestamp(at, tz).date()
        plans = {}
        for off in (-1, 0, 1):
            ds = (today + timedelta(days=off)).isoformat()
            plans[ds] = await self.plan_for(char, ds)
        await self._settle_weather(char, plans)
        act = self._resolve(char, at, plans)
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
        if self.arcs is not None:
            try:
                await self.arcs.advance(char)
            except Exception:
                pass
        local = datetime.fromtimestamp(now, _tz(char))
        today, yday = local.date().isoformat(), (local.date() - timedelta(days=1)).isoformat()
        plan, yplan = await self.plan_for(char, today), await self.plan_for(char, yday)
        await self._settle_weather(char, {yday: yplan, today: plan})
        out, seen = [], set()

        def add(key, line: str) -> None:              # 用 (哪天, 說法) 去重：昨天跟今天剛好同一件事時兩筆都留
            if key not in seen:
                seen.add(key)
                out.append(line)

        for st, _en, ev in self._active(char, now, {yday: yplan}):
            if not ev.get("text"):                      # 昨天跨午夜、現在還在生效的
                continue
            if ev.get("src") == "cross":
                add((yday, ev["text"]), self._cross_line(ev, yday, "（昨天）"))
            else:
                add(ev["text"], ev["text"])
        for ev in yplan.get("events") or []:      # 昨天跟其他角色的事：隔天被問起也要記得
            if ev.get("src") == "cross" and ev.get("text"):
                add((yday, ev["text"]), self._cross_line(ev, yday, "（昨天）"))
        started = []
        for ev in plan.get("events", []):
            if not self._weather_ok(ev):
                continue
            start_h = ev["lo"] if "lo" in ev else WINDOWS.get(ev.get("window"), (0, 0))[0]
            if local.hour + local.minute / 60 >= start_h and ev.get("text"):
                started.append((float(start_h), ev))
        for _h, ev in sorted(started, key=lambda x: x[0]):   # 依發生時間排（同時段維持原順序）
            if ev.get("src") == "cross":
                add((today, ev["text"]), self._cross_line(ev, today))
            else:
                add(ev["text"], ev["text"])
        arcs = self.arcs
        if arcs is not None:
            try:
                arc = self._vary_arc(char, await arcs.current_arc(char))
                if arc:
                    out.append(f"（這幾天）{arc['text']}：{arc['phase_text']}")
            except Exception:
                pass
        try:
            for line in await self.recent_life(char):
                if not any(line.split("）", 1)[-1] in x for x in out):
                    out.append(line)
        except Exception:
            pass
        return out

    # ---------- 最近兩週的回想 ----------
    @staticmethod
    def _when(d: _date, today: _date) -> str:
        k = (today - d).days
        if k <= 1:
            return "昨天"
        if k == 2:
            return "前天"
        wk = (today - timedelta(days=today.weekday()) - (d - timedelta(days=d.weekday()))).days // 7
        if wk == 0:
            return f"這禮拜{WEEKDAY_ZH[d.weekday()]}"
        if wk == 1:
            return f"上禮拜{WEEKDAY_ZH[d.weekday()]}"
        return f"{k} 天前"

    async def recent_life(self, char, days: int = RECENT_DAYS, limit: int = RECENT_LIMIT) -> list[str]:
        """過去約兩週內自己生活裡的重要事（memorable 事件、生病、結束的劇情弧），每件一行，最多 limit 條。
        讓角色說得出「上禮拜感冒那幾天…」。資料來自已存的每日計畫（daily_plans）與 story_arcs，不另外存。"""
        if self.db is None or limit <= 0:
            return []
        cid = _raw(char)["id"]
        now = self.clock.now()
        today = datetime.fromtimestamp(now, _tz(char)).date()
        lo, hi = (today - timedelta(days=days)).isoformat(), (today - timedelta(days=1)).isoformat()
        try:
            rows = await self.db.fetchall(
                "SELECT date, plan_json FROM daily_plans WHERE character_id=? AND date>=? AND date<=? ORDER BY date",
                (cid, lo, hi))
        except Exception:
            rows = []
        groups: list[dict] = []          # {id, start, end, text}
        for row in rows:
            try:
                ds = _date.fromisoformat(row["date"])
                plan = json.loads(row["plan_json"])
            except Exception:
                continue
            for ev in plan.get("events") or []:
                # 天氣事件：定案沒發生、或開了真實天氣但還沒確定發生（比照 _weather_ok），都不算發生過
                if not isinstance(ev, dict) or ev.get("wx") is False or not self._weather_ok(ev) or not ev.get("text"):
                    continue
                if ev.get("src") == "cont":
                    g = next((g for g in groups if g["id"] == ev.get("id") and g["end"] == ds - timedelta(days=1)), None)
                    if g:
                        g["end"] = ds
                    continue
                if ev.get("memo"):
                    groups.append({"id": ev.get("id"), "start": ds, "end": ds, "text": ev["text"]})
        items: list[tuple[_date, str]] = []
        for g in groups:
            n = (g["end"] - g["start"]).days + 1
            span = f"起連續 {n} 天" if n > 1 else ""
            items.append((g["end"], f"（{self._when(g['start'], today)}{span}，已經過去的事）{g['text']}"))
        if self.arcs is not None:
            try:
                for a in await self.arcs.recent(char, now, days):
                    n = (a["end"] - a["start"]).days + 1
                    last = len(self._arc_phases(char, a["arc_id"])) - 1
                    lt = self._phase_text(char, a["arc_id"], last, a["start"].isoformat(), a["last_phase_text"])
                    items.append((a["end"], f"（{self._when(a['start'], today)}起那 {n} 天，已經結束）"
                                            f"{a['text']}——最後是：{lt}"))
            except Exception:
                pass
        items.sort(key=lambda x: x[0], reverse=True)
        return [line for _d, line in items[:limit]]

    def _cross_line(self, ev: dict, date_str: str, prefix: str = "") -> str:
        """交集事件進提示詞的樣子：自己的說法＋兩邊共享的細節（時間取計畫裡的開始時間，兩個角色一樣）。
        細節每次從事件庫依「事件 id + 日期」重新抽，所以升級前就排好的舊計畫也有；事件庫沒這筆就只有時間。"""
        eid = str(ev.get("id") or "")
        src = next((e for e in self.crossover_library if f"x_{e.get('id')}" == eid), None) or {}
        at = ev.get("lo")
        return prefix + ev["text"] + details_note(src, date_str, float(at) if at is not None else None)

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
