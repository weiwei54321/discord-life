"""關係數值（角色 × 使用者）（module B）。

每日上限做法：用 kv 表（CONTRACT 既有）存 `relcap:<char>:<user>` = {"date","aff","trust","fam"}，
記錄當天（角色時區）已累積的淨變化量，超過上限的部分截掉；日期變了就重置。不需額外資料表。
dm_channel_id 不在 Relationship dataclass，users_with_dm 回傳的物件會動態附上 `.dm_channel_id`。
"""
from __future__ import annotations

import json
import math
from datetime import datetime

from companion.types import Appraisal, Relationship

from .schedule import _raw, _tz

CAPS = {"aff": 3.0, "trust": 1.5, "fam": 2.0}      # 每日淨變化上限（正負皆然）
ATTACH_FACTOR = {"anxious": 1.6, "avoidant": 0.5, "secure": 1.0}
LONGING_RATE = 0.03                                  # 每小時基礎速率
AFFECTION_FLOOR = 15.0   # 對方的敵意訊息最多把好感壓到這裡（吵架再兇也不會變成冷酷無情）
TRUST_FLOOR = 10.0
COLD_WORDS = ("冷淡", "高冷", "疏離", "保守", "戒備", "reserved", "cold", "guarded")
WARM_WORDS = ("熱情", "親切", "外向", "友善", "自來熟", "warm", "friendly", "outgoing")


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _from_row(r: dict) -> Relationship:
    return Relationship(
        character_id=r["character_id"], user_id=r["user_id"],
        affection=r["affection"] if r["affection"] is not None else 20.0,
        trust=r["trust"] if r["trust"] is not None else 20.0,
        familiarity=r["familiarity"] if r["familiarity"] is not None else 5.0,
        longing=r["longing"] or 0.0, stage=r["stage"] or "stranger",
        nickname=r["nickname"] or "", last_interaction_at=r["last_interaction_at"] or 0.0,
        msg_count=r["msg_count"] or 0, tension=float(r.get("tension") or 0.0))


class RelationshipStore:
    def __init__(self, db, clock):
        self.db = db
        self.clock = clock

    async def get(self, char_id: str, user_id: int) -> Relationship:
        r = await self.db.fetchone(
            "SELECT * FROM relationships WHERE character_id=? AND user_id=?", (char_id, user_id))
        if r:
            return _from_row(r)
        rel = Relationship(char_id, user_id)
        await self.db.execute(
            "INSERT OR IGNORE INTO relationships(character_id,user_id,affection,trust,familiarity,longing,"
            "stage,nickname,last_interaction_at,msg_count) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (char_id, user_id, rel.affection, rel.trust, rel.familiarity, 0.0, rel.stage, "", 0.0, 0))
        return rel

    async def _save(self, rel: Relationship) -> None:
        await self.db.execute(
            "UPDATE relationships SET affection=?, trust=?, familiarity=?, longing=?, stage=?, nickname=?,"
            " last_interaction_at=?, msg_count=? WHERE character_id=? AND user_id=?",
            (rel.affection, rel.trust, rel.familiarity, rel.longing, rel.stage, rel.nickname,
             rel.last_interaction_at, rel.msg_count, rel.character_id, rel.user_id))

    @staticmethod
    def compute_stage(char, rel: Relationship) -> str:
        stance = _raw(char).get("stance")
        text = json.dumps(stance, ensure_ascii=False) if stance is not None else ""
        mult = 1.0
        if any(w in text for w in COLD_WORDS):
            mult = 1.2
        elif any(w in text for w in WARM_WORDS):
            mult = 0.85
        if rel.affection >= 60 * mult and rel.trust >= 45 * mult and rel.familiarity >= 40 * mult:
            return "close"
        if rel.affection >= 32 * mult and rel.familiarity >= 15 * mult:
            return "acquaintance"
        return "stranger"

    async def _apply_capped(self, char, user_id: int, deltas: dict[str, float]) -> dict[str, float]:
        """回傳經每日上限截斷後的實際變化量。"""
        cid = _raw(char)["id"]
        today = datetime.fromtimestamp(self.clock.now(), _tz(char)).date().isoformat()
        key = f"relcap:{cid}:{user_id}"
        row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
        used = {"date": today, "aff": 0.0, "trust": 0.0, "fam": 0.0}
        if row:
            try:
                old = json.loads(row["value"])
                if old.get("date") == today:
                    used.update(old)
            except Exception:
                pass
        out = {}
        for k, d in deltas.items():
            cur = used[k]
            new = _clamp(cur + d, -CAPS[k], CAPS[k])
            out[k] = new - cur
            used[k] = new
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (key, json.dumps(used)))
        return out

    async def on_interaction(self, char, user_id: int, appraisal: Appraisal) -> Relationship:
        cid = _raw(char)["id"]
        rel = await self.get(cid, user_id)
        d_aff = _clamp(float(appraisal.affection_delta), -2.0, 2.0) * 0.5 + 0.03
        neg = appraisal.affection_delta < 0
        d_trust = -0.15 * abs(appraisal.affection_delta) if neg else 0.05
        d_fam = 0.12
        eff = await self._apply_capped(char, user_id, {"aff": d_aff, "trust": d_trust, "fam": d_fam})
        old_aff, old_trust = rel.affection, rel.trust
        rel.affection = _clamp(rel.affection + eff["aff"], 0.0, 100.0)
        rel.trust = _clamp(rel.trust + eff["trust"], 0.0, 100.0)
        if getattr(appraisal, "directed_hostility", 0.0) >= 0.3:   # 敵意訊息：好感/信任不會被壓到下限以下
            rel.affection = max(rel.affection, min(old_aff, AFFECTION_FLOOR))
            rel.trust = max(rel.trust, min(old_trust, TRUST_FLOOR))
        rel.familiarity = _clamp(rel.familiarity + eff["fam"], 0.0, 100.0)
        rel.longing = 0.0
        rel.msg_count += 1
        rel.last_interaction_at = self.clock.now()
        rel.stage = self.compute_stage(char, rel)
        await self._save(rel)
        return rel

    async def update_longing(self, char, user_id: int) -> Relationship:
        cid = _raw(char)["id"]
        rel = await self.get(cid, user_id)
        if rel.last_interaction_at <= 0:
            return rel
        hours = max(0.0, (self.clock.now() - rel.last_interaction_at) / 3600.0)
        att = _raw(_raw(char).get("temperament")).get("attachment", "secure")
        factor = ATTACH_FACTOR.get(att, 1.0)
        rate = LONGING_RATE * (0.2 + rel.affection / 100.0) * factor
        rel.longing = _clamp(1.0 - math.exp(-rate * hours), 0.0, 1.0)
        await self.db.execute(
            "UPDATE relationships SET longing=? WHERE character_id=? AND user_id=?",
            (rel.longing, cid, user_id))
        return rel

    async def users_with_dm(self, char_id: str) -> list[Relationship]:
        rows = await self.db.fetchall(
            "SELECT * FROM relationships WHERE character_id=? AND dm_channel_id IS NOT NULL", (char_id,))
        out = []
        for r in rows:
            rel = _from_row(r)
            rel.dm_channel_id = r["dm_channel_id"]  # type: ignore[attr-defined]
            out.append(rel)
        return out

    async def set_dm_channel(self, char_id: str, user_id: int, channel_id: int) -> None:
        await self.get(char_id, user_id)
        await self.db.execute(
            "UPDATE relationships SET dm_channel_id=? WHERE character_id=? AND user_id=?",
            (channel_id, char_id, user_id))

    def describe(self, char, rel: Relationship) -> str:
        stage_txt = {
            "stranger": "你們才剛認識，還不熟，保持禮貌和一點距離",
            "acquaintance": "你們算是認識的朋友，聊得來但還沒那麼親",
            "close": "你們很親近，可以放鬆開玩笑、說心裡話",
        }.get(rel.stage, "你們還不太熟")
        parts = [stage_txt]
        if rel.affection >= 75:
            parts.append("你很喜歡對方")
        elif rel.affection < 20:
            parts.append("你對對方沒什麼好感")
        if rel.trust >= 70:
            parts.append("你很信任對方")
        elif rel.trust < 15:
            parts.append("你對對方有些戒心")
        if rel.nickname:
            parts.append(f"你習慣叫對方「{rel.nickname}」")
        if rel.longing > 0.6:
            parts.append("你們好久沒聊了，你有點想他")
        elif rel.longing > 0.3:
            parts.append("你們有一陣子沒聊了")
        if getattr(rel, "tension", 0.0) > 0:   # 吵架張力（pipeline 已套用安全規則；自然語言、不露數字）
            from .quarrel import describe_tension
            t = describe_tension(rel.tension)
            if t:
                parts.append(t)
        return "，".join(parts)
