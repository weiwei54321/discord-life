"""多日生活劇情弧（Story arcs）。

角色 yaml 的 `arcs:` 範本（皆選用，缺的欄位有預設）::

    arcs:
      - id: deadline
        text: "在趕一個大案子"
        prob_per_week: 0.3            # 每週開始的機率（每天擲一次，約 /7）
        cooldown_days: 21             # 同一個弧結束後多少天內不再開始
        kinds: [busy]                 # 選填：弧的性質標籤（sick/busy/worry/hobby/relief…），每日事件會依此
                                      #       壓低衝突的事件、提高相關的事件（規則見 schedule.ARC_KIND_RULES）
        requires_weekdays: [0, 1, 2]  # 只能在這些星期開始（0=週一）；省略 = 不限
        avoid_weekdays: [5, 6]        # 不能在這些星期開始
        months: [4, 11]               # 選填：只能在這些月份開始（1–12，學期、節日類劇情用）；省略 = 不限
        phases:
          - {text: "剛接到案子，開始排進度", days: 1, effects: {mood: -0.05, energy: -0.05},
             availability_mult: 0.9, mention_prob: 0.25}
          - {text: "忙到沒時間", days: 2, effects: {energy: -0.15, stress: 0.3}, availability_mult: 0.6, mention_prob: 0.4}
          - {text: "交出去了", days: 1, kinds: [relief]}   # 階段的 kinds 會取代弧的 kinds

effects 可以寫任何狀態（mood/energy/social 之外，sickness、stress、anxiety… 見 schedule.STATE_KEYS）：
mood/energy/social 進 Scheduler.baseline，其他的經由 Scheduler.event_effects 進 StateEngine 的細部狀態。

規則：同一角色同時最多一個弧；每個本地日只擲一次（種子 = 角色:日期，重啟後結果相同）；
使用者危機（distress）後 24 小時內不會開始新弧（pipeline 呼叫 `note_crisis`）。
弧的狀態存在 `story_arcs` 表（schema v5），重啟後延續。
"""
from __future__ import annotations

from datetime import date as _date, datetime, timedelta
from typing import Any, Optional

from .schedule import STATE_KEYS, _raw, _tz

CRISIS_BLOCK_HOURS = 24.0
MIN_GAP_DAYS = 2          # 一個弧結束後，至少隔幾天才可能開始下一個（任何弧）


def _f(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _kinds(v) -> list[str]:
    if v is None:
        return []
    return [str(x) for x in (v if isinstance(v, (list, tuple)) else [v])]


def _months(v) -> list[int]:
    """月份條件：接受單一數字或清單，濾掉不合法的值。"""
    if v is None:
        return []
    out = []
    for x in (v if isinstance(v, (list, tuple)) else [v]):
        try:
            m = int(x)
        except (TypeError, ValueError):
            continue
        if 1 <= m <= 12:
            out.append(m)
    return out


def templates(char) -> list[dict]:
    """角色的有效弧範本（至少要有 id 與一個 phase）。"""
    out = []
    for t in _raw(char).get("arcs") or []:
        t = _raw(t)
        if not isinstance(t, dict) or not t.get("id"):
            continue
        phases = []
        for p in t.get("phases") or []:
            p = _raw(p)
            if isinstance(p, dict) and p.get("text"):
                phases.append({
                    "text": str(p["text"]), "days": max(1, int(_f(p.get("days"), 1))),
                    "effects": {k: _f(v) for k, v in _raw(p.get("effects")).items() if k in STATE_KEYS},
                    "kinds": _kinds(p.get("kinds") if p.get("kinds") is not None else t.get("kinds")),
                    "availability_mult": max(0.0, min(1.0, _f(p.get("availability_mult"), 1.0))),
                    "mention_prob": max(0.0, min(1.0, _f(p.get("mention_prob"), 0.2))),
                })
        if phases:
            out.append({"id": str(t["id"]), "text": str(t.get("text") or t["id"]),
                        "prob_per_week": _f(t.get("prob_per_week"), 0.1),
                        "cooldown_days": _f(t.get("cooldown_days"), 14),
                        "requires": list(t.get("requires_weekdays") or t.get("requires") or []),
                        "avoid": list(t.get("avoid_weekdays") or t.get("avoid") or []),
                        "months": _months(t.get("months")),
                        "kinds": _kinds(t.get("kinds")), "memorable": t.get("memorable", True) is not False,
                        "phases": phases})
    return out


def mention_hint(arc: dict | None) -> str:
    """給 prompt 的一句話（不含數字）。"""
    if not arc:
        return ""
    return (f"你這幾天「{arc['text']}」，現在的狀況是：{arc['phase_text']}。"
            "如果聊到近況或自然的時機，可以順口提一下（不要每句都講，也不要像在報告）。")


class ArcManager:
    def __init__(self, db, clock, rng_factory, enabled: bool = True):
        self.db = db
        self.clock = clock
        self.rng_factory = rng_factory
        self.enabled = enabled
        self._cache: dict[str, dict] = {}     # char_id -> {"date": iso, "arc": dict|None}

    # ---------- 同步快取讀取（Scheduler.baseline 用） ----------
    def cached_arc(self, char_id: str) -> Optional[dict]:
        c = self._cache.get(char_id)
        return c["arc"] if c else None

    def cached_effects(self, char_id: str) -> dict:
        a = self.cached_arc(char_id)
        return dict(a["effects"]) if a else {}

    def cached_availability_mult(self, char_id: str) -> float:
        a = self.cached_arc(char_id)
        return float(a["availability_mult"]) if a else 1.0

    # ---------- 危機 ----------
    async def note_crisis(self, char_id: str) -> None:
        now = self.clock.now()
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)",
                              (f"arc_crisis:{char_id}", repr(now)))
        # 同一輪對話才剛（<10 分鐘）開始的弧（作息檢查先於情緒評估）→ 取消，確保危機當下不會開新弧
        await self.db.execute(
            "DELETE FROM story_arcs WHERE character_id=? AND ended_at IS NULL AND phase_idx=0 AND started_at>?",
            (char_id, now - 600.0))
        self._cache.pop(char_id, None)

    async def _crisis_blocked(self, char_id: str) -> bool:
        row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (f"arc_crisis:{char_id}",))
        if not row:
            return False
        return self.clock.now() - _f(row["value"]) < CRISIS_BLOCK_HOURS * 3600.0

    # ---------- 主要 API ----------
    async def current_arc(self, char, *, blocked: bool = False) -> Optional[dict]:
        return await self.advance(char, blocked=blocked)

    async def advance(self, char, *, blocked: bool = False) -> Optional[dict]:
        """推進到現在：結束過期的弧、換階段、或（每個本地日至多一次）決定是否開始新弧。冪等。"""
        if not self.enabled:
            return None
        cid = _raw(char)["id"]
        tz = _tz(char)
        now = self.clock.now()
        today = datetime.fromtimestamp(now, tz).date()
        ck = self._cache.get(cid)
        if ck and ck["date"] == today.isoformat() and not ck.get("dirty"):
            return ck["arc"]
        tmpls = {t["id"]: t for t in templates(char)}
        row = await self.db.fetchone(
            "SELECT * FROM story_arcs WHERE character_id=? AND ended_at IS NULL ORDER BY id DESC LIMIT 1", (cid,))
        arc: Optional[dict] = None
        if row:
            tmpl = tmpls.get(row["arc_id"])
            arc = self._resolve(row, tmpl, today, tz) if tmpl else None
            if arc is None:
                await self.db.execute("UPDATE story_arcs SET ended_at=? WHERE id=?", (now, row["id"]))
            elif arc["phase_idx"] != row["phase_idx"]:
                await self.db.execute("UPDATE story_arcs SET phase_idx=?, phase_started_at=? WHERE id=?",
                                      (arc["phase_idx"], now, row["id"]))
        dirty = False
        if arc is None and tmpls:
            if blocked or await self._crisis_blocked(cid):
                dirty = True     # 今天不擲，之後再試
            else:
                arc = await self._maybe_start(cid, tmpls, today, tz, now)
        self._cache[cid] = {"date": today.isoformat(), "arc": arc, "dirty": dirty}
        return arc

    @staticmethod
    def _resolve(row: dict, tmpl: dict, today: _date, tz) -> Optional[dict]:
        day0 = datetime.fromtimestamp(row["started_at"], tz).date()
        elapsed = (today - day0).days
        if elapsed < 0:
            elapsed = 0
        acc = 0
        for i, ph in enumerate(tmpl["phases"]):
            if elapsed < acc + ph["days"]:
                total = sum(p["days"] for p in tmpl["phases"])
                return {"arc_id": tmpl["id"], "text": tmpl["text"], "phase_idx": i, "phase_text": ph["text"],
                        "effects": dict(ph["effects"]), "availability_mult": ph["availability_mult"],
                        "kinds": list(ph.get("kinds") or []),
                        "mention_prob": ph["mention_prob"], "day_index": elapsed, "total_days": total,
                        "started_at": row["started_at"], "last_phase": i == len(tmpl["phases"]) - 1}
            acc += ph["days"]
        return None   # 超過全部階段 → 結束

    async def _maybe_start(self, cid: str, tmpls: dict[str, dict], today: _date, tz, now: float) -> Optional[dict]:
        roll_key = f"arcroll:{cid}"
        r = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (roll_key,))
        if r and r["value"] == today.isoformat():
            return None                                   # 今天擲過了
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (roll_key, today.isoformat()))
        last = await self.db.fetchone(
            "SELECT ended_at FROM story_arcs WHERE character_id=? AND ended_at IS NOT NULL "
            "ORDER BY ended_at DESC LIMIT 1", (cid,))
        if last and now - last["ended_at"] < MIN_GAP_DAYS * 86400.0:
            return None
        rng = self.rng_factory(f"arc:{cid}:{today.isoformat()}")
        order = list(tmpls.values())
        rng.shuffle(order)
        for t in order:
            wd = today.weekday()
            if t["requires"] and wd not in t["requires"]:
                continue
            if wd in t["avoid"]:
                continue
            if t.get("months") and today.month not in t["months"]:
                continue                                  # 季節/學期限定（例如期中考只在 4、11 月）
            prev = await self.db.fetchone(
                "SELECT started_at, ended_at FROM story_arcs WHERE character_id=? AND arc_id=? "
                "ORDER BY id DESC LIMIT 1", (cid, t["id"]))
            if prev and now - (prev["ended_at"] or now) < t["cooldown_days"] * 86400.0:
                continue
            if rng.random() < t["prob_per_week"] / 7.0:
                return await self.start(cid, t, now, tz)
        return None

    async def start(self, cid: str, tmpl: dict, now: float, tz=None) -> dict:
        """（測試/除錯也可直接呼叫）開始一個弧；呼叫者負責確認沒有進行中的弧。"""
        rid = await self.db.execute(
            "INSERT INTO story_arcs(character_id, arc_id, started_at, phase_idx, phase_started_at) VALUES (?,?,?,?,?)",
            (cid, tmpl["id"], now, 0, now))
        row = {"id": rid, "arc_id": tmpl["id"], "started_at": now}
        today = datetime.fromtimestamp(now, tz or _tz({})).date()
        arc = self._resolve(row, tmpl, today, tz or _tz({}))
        self._cache.pop(cid, None)
        return arc  # type: ignore[return-value]

    async def force_start(self, char, arc_id: str) -> Optional[dict]:
        """除錯用：結束現有的弧並立刻開始指定的弧。"""
        cid = _raw(char)["id"]
        tm = {t["id"]: t for t in templates(char)}.get(arc_id)
        if tm is None:
            return None
        await self.db.execute("UPDATE story_arcs SET ended_at=? WHERE character_id=? AND ended_at IS NULL",
                              (self.clock.now(), cid))
        arc = await self.start(cid, tm, self.clock.now(), _tz(char))
        self._cache.pop(cid, None)
        return arc

    async def arc_on(self, char, d: _date) -> Optional[dict]:
        """本地日期 d 那天進行中的弧（已解析成該天的階段）；沒有 → None。不改 DB、不擲骰。
        給 Scheduler 排每日事件用：過去的日子照紀錄算，明天則依進行中的弧往後推。"""
        if not self.enabled:
            return None
        cid = _raw(char)["id"]
        tz = _tz(char)
        tmpls = {t["id"]: t for t in templates(char)}
        if not tmpls:
            return None
        day_end = datetime(d.year, d.month, d.day, tzinfo=tz).timestamp() + 86400.0
        rows = await self.db.fetchall(
            "SELECT * FROM story_arcs WHERE character_id=? AND started_at<? ORDER BY id DESC LIMIT 3",
            (cid, day_end))
        for row in rows:
            tmpl = tmpls.get(row["arc_id"])
            if not tmpl:
                continue
            arc = self._resolve(row, tmpl, d, tz)
            if arc is None:
                continue
            ended = row.get("ended_at")
            if ended is not None and datetime.fromtimestamp(ended, tz).date() < d:
                continue          # 被提早結束的弧（例如除錯時強制換弧）
            return arc
        return None

    async def recent(self, char, now: float, days: int = 14) -> list[dict]:
        """最近 days 天內「已經結束」的弧：[{arc_id, text, start, end, last_phase_text}]，新的在前。
        給角色回想「上禮拜感冒那幾天」用；進行中的弧不算（今天的提示詞另外有）。"""
        try:
            cid = _raw(char)["id"]
            tz = _tz(char)
            tmpls = {t["id"]: t for t in templates(char)}
            rows = await self.db.fetchall(
                "SELECT * FROM story_arcs WHERE character_id=? AND started_at>=? ORDER BY id DESC LIMIT 10",
                (cid, now - days * 86400.0))
        except Exception:
            return []
        today = datetime.fromtimestamp(now, tz).date()
        out = []
        for row in rows:
            tmpl = tmpls.get(row["arc_id"])
            if not tmpl or not tmpl.get("memorable", True):
                continue
            start = datetime.fromtimestamp(row["started_at"], tz).date()
            total = sum(p["days"] for p in tmpl["phases"])
            end = start + timedelta(days=total - 1)
            ended = row.get("ended_at")
            if ended is not None:
                end = min(end, datetime.fromtimestamp(ended, tz).date())
            if end >= today:
                continue
            out.append({"arc_id": tmpl["id"], "text": tmpl["text"], "start": start, "end": end,
                        "last_phase_text": tmpl["phases"][-1]["text"]})
        return out

    async def history(self, char_id: str, limit: int = 10) -> list[dict]:
        return await self.db.fetchall(
            "SELECT * FROM story_arcs WHERE character_id=? ORDER BY id DESC LIMIT ?", (char_id, int(limit)))


async def arc_diary_context(db, char, now: float) -> str:
    """給日記的一行背景（目前進行中、或今天剛結束的弧）；沒有則空字串。"""
    try:
        cid = _raw(char)["id"]
        tz = _tz(char)
        today = datetime.fromtimestamp(now, tz).date()
        tm = {t["id"]: t for t in templates(char)}
        row = await db.fetchone(
            "SELECT * FROM story_arcs WHERE character_id=? AND (ended_at IS NULL OR ended_at>=?) "
            "ORDER BY id DESC LIMIT 1", (cid, now - 86400.0))
        if not row or row["arc_id"] not in tm:
            return ""
        t = tm[row["arc_id"]]
        arc = ArcManager._resolve(row, t, today, tz)
        if arc is None:
            return f"這幾天你剛結束「{t['text']}」那段日子。"
        return f"這幾天你「{t['text']}」，今天的狀況是：{arc['phase_text']}。"
    except Exception:
        return ""
