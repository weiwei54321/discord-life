"""吵架與和好：relationships.tension（0..1）。

- 上升：使用者對「角色本人」明顯敵意/輕蔑（appraisal.directed_hostility 高且 valence 很負）；
  角色的難過/重要訊息被晾了好幾小時（`check_neglect`，proactive tick 呼叫）；承諾落空（`check_broken_promises`）。
- 下降：隨時間指數衰減（半衰期 = 4 + 44*grudge 小時，grudge 來自角色 yaml `temperament.grudge`，預設 0.4）；
  道歉/關心訊息（appraisal.apology 或關鍵字 + affection_delta>0）大幅降低，誠心道歉直接清零。
- 安全：distress_level >= 0.5 時完全忽略 tension（角色保持溫暖），且不會上升；每日上升有上限；
  好感度有下限（見 relationship.AFFECTION_FLOOR），所以再怎麼吵也不會變成冷酷無情。
資料存在 relationships.tension / tension_at（schema v5）。對 prompt 一律用自然語言，不露數字。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from .schedule import _raw, _tz

APOLOGY_RE = re.compile(r"對不起|抱歉|我錯了|是我不好|道歉|對不住|不該那樣|sorry", re.I)
CARING_RE = re.compile(r"別生氣|不要生氣|不氣|你還好嗎|還好嗎|抱抱|辛苦了|我在乎|很在意你|想你|愛你|謝謝你|乖")
SAD_RE = re.compile(r"難過|不開心|心情不好|好累|好煩|想哭|低落|不舒服|擔心|害怕|好怕|睡不著|拜託|"
                    r"想跟你說|有件事|聽我說|可以聊聊|壓力")

DAILY_RISE_CAP = 0.6
NEGLECT_HOURS = 4.0
NEGLECT_RISE = 0.12
NEGLECT_CEILING = 0.5       # 單靠被晾不會超過這個值
PROMISE_RISE = 0.10
PROMISE_GRACE_H = 36.0
DISTRESS_IGNORE = 0.5       # 安全：distress >= 此值 → 忽略 tension


def _clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


@dataclass
class TensionUpdate:
    before: float = 0.0
    after: float = 0.0
    event: str = ""          # "" | rise | softened | cleared | ignored_distress
    effective: float = 0.0   # 這一輪實際用於風格/時機的值（安全規則套用後）


def grudge_of(char) -> float:
    t = _raw(_raw(char).get("temperament"))
    try:
        return _clamp(float(t.get("grudge", 0.4)))
    except (TypeError, ValueError):
        return 0.4


def half_life_hours(grudge: float) -> float:
    return 4.0 + 44.0 * _clamp(grudge)


def effective(tension: float, distress: float = 0.0) -> float:
    """安全規則：對方狀態不好（distress >= 0.5）時完全忽略張力。"""
    return 0.0 if distress >= DISTRESS_IGNORE else _clamp(tension)


def describe_tension(t: float) -> str:
    """給關係描述（自然語言，無數字）。"""
    if t >= 0.6:
        return "你們剛吵過架，你還在氣頭上"
    if t >= 0.35:
        return "你們之前有點不愉快，你還在生他的氣"
    if t >= 0.15:
        return "你心裡還留著一點剛剛的小不爽"
    return ""


def style_hint(t: float) -> str:
    """給本輪回覆的風格提醒。"""
    if t >= 0.6:
        return ("你還在生對方的氣：只簡短、偏冷淡地回（像「嗯」「喔」「隨便你」這種程度），不主動找話題、不撒嬌、不用可愛語氣；"
                "但不要罵人、不要人身攻擊、不要說傷人的話。如果對方真心道歉或關心，可以慢慢軟化。")
    if t >= 0.35:
        return ("你還有點不開心：回得比平常短、比較冷淡，不主動延伸話題，也先不撒嬌；"
                "不要惡言相向，對方示好時可以給個台階。")
    if t >= 0.15:
        return "你心裡還有一點小彆扭，語氣比平常淡一點點就好，不用特別提。"
    return ""


MAKEUP_HINT = "對方剛剛誠心道歉/示好，你的氣消了：用自己的方式自然地軟化，像「好啦原諒你」這種感覺，簡短就好，不要長篇大論。"
SOFTEN_HINT = "對方有表達善意，你的氣消了一些：語氣稍微軟下來，但還沒完全釋懷也沒關係。"


def plan_with_tension(plan: str, t: float, rng) -> str:
    """tension 高時回覆更短（deep→normal；normal→short 看機率）。t==0 不動 rng。"""
    if t < 0.35:
        return plan
    if plan == "deep":
        plan = "normal"
    if plan == "normal" and rng.random() < (0.6 if t >= 0.6 else 0.35):
        plan = "short"
    return plan


class TensionEngine:
    def __init__(self, db, clock, cfg=None, enabled: Optional[bool] = None):
        self.db = db
        self.clock = clock
        self.cfg = cfg
        if enabled is None:
            try:
                enabled = bool(cfg.behavior.get("quarrel_enabled", True))
            except Exception:
                enabled = True
        self.enabled = enabled

    # ---------- 存取 ----------
    async def _ensure(self, cid: str, uid: int) -> None:
        await self.db.execute(
            "INSERT OR IGNORE INTO relationships(character_id,user_id,affection,trust,familiarity,longing,stage,"
            "nickname,last_interaction_at,msg_count) VALUES (?,?,20,20,5,0,'stranger','',0,0)", (cid, uid))

    async def current(self, char, uid: int) -> float:
        """衰減後的 tension（會寫回）。沒啟用 → 0。"""
        if not self.enabled:
            return 0.0
        cid = _raw(char)["id"]
        row = await self.db.fetchone(
            "SELECT tension, tension_at FROM relationships WHERE character_id=? AND user_id=?", (cid, uid))
        if not row or not row.get("tension"):
            return 0.0
        now = self.clock.now()
        t = float(row["tension"])
        at = float(row["tension_at"] or now)
        dt_h = max(0.0, (now - at) / 3600.0)
        if dt_h > 0:
            t *= 0.5 ** (dt_h / half_life_hours(grudge_of(char)))
        if t < 0.02:
            t = 0.0
        if abs(t - float(row["tension"])) > 0.005 or t == 0.0:
            await self.db.execute(
                "UPDATE relationships SET tension=?, tension_at=? WHERE character_id=? AND user_id=?",
                (t, now, cid, uid))
        return t

    async def set(self, char, uid: int, value: float) -> float:
        cid = _raw(char)["id"]
        v = _clamp(float(value))
        await self._ensure(cid, uid)
        await self.db.execute("UPDATE relationships SET tension=?, tension_at=? WHERE character_id=? AND user_id=?",
                              (v, self.clock.now(), cid, uid))
        return v

    async def bump(self, char, uid: int, amount: float, *, ceiling: float = 1.0) -> float:
        cur = await self.current(char, uid)
        if cur >= ceiling and amount > 0:
            return cur
        return await self.set(char, uid, min(ceiling, cur + amount) if amount > 0 else max(0.0, cur + amount))

    async def _daily_room(self, cid: str, uid: int, want: float) -> float:
        """今日剩餘可上升量（DAILY_RISE_CAP）；回傳實際可加的量並記帳。"""
        today = datetime.fromtimestamp(self.clock.now(), _tz({})).date().isoformat()
        key = f"tensionrise:{cid}:{uid}"
        row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
        used = 0.0
        if row:
            try:
                d = json.loads(row["value"])
                if d.get("date") == today:
                    used = float(d.get("used", 0.0))
            except Exception:
                pass
        give = max(0.0, min(want, DAILY_RISE_CAP - used))
        if give > 0:
            await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)",
                                  (key, json.dumps({"date": today, "used": used + give})))
        return give

    # ---------- 每則訊息 ----------
    async def on_appraisal(self, char, uid: int, appraisal, text: str = "") -> TensionUpdate:
        if not self.enabled:
            return TensionUpdate()
        cid = _raw(char)["id"]
        before = await self.current(char, uid)
        distress = float(getattr(appraisal, "distress_level", 0.0) or 0.0)
        up = TensionUpdate(before=before, after=before)
        if distress >= DISTRESS_IGNORE:
            after = before * 0.7                         # 對方狀態不好：不上升、順便讓氣消一點
            if before > 0:
                await self.set(char, uid, after)
            up.after, up.event, up.effective = after, "ignored_distress", 0.0
            return up
        g = grudge_of(char)
        sens = 0.5 + g                                   # 0.5..1.5
        hostility = float(getattr(appraisal, "directed_hostility", 0.0) or 0.0)
        valence = float(getattr(appraisal, "valence_impact", 0.0) or 0.0)
        intensity = float(getattr(appraisal, "intensity", 0.0) or 0.0)
        aff = float(getattr(appraisal, "affection_delta", 0.0) or 0.0)
        hostile = hostility >= 0.3 and valence <= -0.3
        apol = bool(getattr(appraisal, "apology", False)) or bool(APOLOGY_RE.search(text or ""))
        caring = aff > 0 and (bool(CARING_RE.search(text or "")) or apol)
        after, event = before, ""
        if hostile:
            want = (0.15 + 0.35 * hostility) * sens * (0.5 + 0.5 * intensity)
            give = await self._daily_room(cid, uid, want)
            after = _clamp(before + give)
            event = "rise" if give > 0 else ""
        elif apol and before > 0:
            sincere = (aff > 0 or intensity >= 0.3 or len((text or "").strip()) >= 10
                       or len(APOLOGY_RE.findall(text or "")) >= 2)
            if sincere:
                after, event = 0.0, ("cleared" if before >= 0.15 else "")
            else:
                after, event = before * 0.45, ("softened" if before >= 0.15 else "")
        elif caring and before > 0:
            after, event = max(0.0, before - 0.25), ("softened" if before >= 0.15 else "")
        if after != before:
            await self.set(char, uid, after)
        up.after, up.event = after, event
        up.effective = effective(after, distress)
        return up

    # ---------- proactive tick 的檢查 ----------
    async def check_neglect(self, char, uid: int) -> bool:
        """角色最後的 DM 訊息是難過/重要的內容，且對方好幾小時都沒回 → tension 小幅上升（每則只算一次）。"""
        if not self.enabled:
            return False
        cid = _raw(char)["id"]
        rows = await self.db.fetchall(
            "SELECT id, role, content, created_at FROM messages WHERE character_id=? AND scope_key=? "
            "ORDER BY id DESC LIMIT 6", (cid, f"dm:{uid}"))
        if not rows or rows[0]["role"] != "assistant":
            return False
        last = rows[0]
        if self.clock.now() - last["created_at"] < NEGLECT_HOURS * 3600.0:
            return False
        if not any(r["role"] == "user" for r in rows) or not SAD_RE.search(last["content"] or ""):
            return False
        key = f"tension_neglect:{cid}:{uid}"
        seen = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
        if seen and seen["value"] == str(last["id"]):
            return False
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (key, str(last["id"])))
        await self.bump(char, uid, NEGLECT_RISE * (0.5 + grudge_of(char)), ceiling=NEGLECT_CEILING)
        return True

    async def check_broken_promises(self, char, uid: int) -> int:
        """承諾（category=promise、有 due_at）過期超過寬限期仍沒完成 → tension 小幅上升（每條只算一次）。"""
        if not self.enabled:
            return 0
        cid = _raw(char)["id"]
        try:
            rows = await self.db.fetchall(
                "SELECT id FROM memories WHERE character_id=? AND subject_user_id=? AND category='promise' "
                "AND superseded_by IS NULL AND due_at IS NOT NULL AND due_at<? AND COALESCE(followup_done,0)=0 "
                "ORDER BY due_at DESC LIMIT 3", (cid, uid, self.clock.now() - PROMISE_GRACE_H * 3600.0))
        except Exception:
            return 0
        n = 0
        for r in rows:
            key = f"tension_promise:{r['id']}"
            if await self.db.fetchone("SELECT 1 AS x FROM kv WHERE key=?", (key,)):
                continue
            await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (key, "1"))
            await self.bump(char, uid, PROMISE_RISE * (0.5 + grudge_of(char)), ceiling=NEGLECT_CEILING)
            n += 1
        return n
