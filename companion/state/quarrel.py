"""吵架與和好：relationships.tension（0..1）。

- 上升：使用者對「角色本人」明顯敵意/輕蔑（appraisal.directed_hostility 高且 valence 很負）；
  角色的難過/重要訊息被晾了好幾小時（`check_neglect`，proactive tick 呼叫）；承諾落空（`check_broken_promises`）；
  角色認真分享或問了一件事，對方只回「嗯」「喔」敷衍（`check_brushoff`，只有一點點失落，上限很低）。
- 下降：隨時間指數衰減（半衰期 = 4 + 44*grudge 小時，grudge 來自角色 yaml `temperament.grudge`，預設 0.4）；
  道歉/關心訊息（appraisal.apology 或關鍵字 + affection_delta>0）大幅降低，誠心道歉直接清零。
- 安全：distress_level >= 0.5 時完全忽略 tension（角色保持溫暖），且不會上升；每日上升有上限；
  好感度有下限（見 relationship.AFFECTION_FLOOR），所以再怎麼吵也不會變成冷酷無情。
資料存在 relationships.tension / tension_at（schema v5）。對 prompt 一律用自然語言，不露數字。
"""
from __future__ import annotations

import json
import re
import unicodedata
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

# ---- 被敷衍：角色認真分享/問了一件事，對方只回「嗯」「喔」 ----
BRUSHOFF_RISE = 0.05        # 一次的基礎上升量（再乘 0.5+grudge；連續兩次或角色講了一大段 ×1.8）
BRUSHOFF_CEILING = 0.25     # 單靠被敷衍不會超過這個值：只是有點失落，不是吵架
BRUSHOFF_MAX_AGE_H = 3.0    # 角色那句話已經超過這麼久 → 對方大概只是剛看到，不算
BRUSHOFF_BUSY_H = 2.0       # 對方這段時間內說過在忙/要睡 → 不算
BRUSHOFF_STRONG = 1.8

_MINIMAL_RE = re.compile(r"^(?:嗯|恩|喔|哦|噢|歐|好|ok|okay|k|kk|是喔|是哦|喔是喔|哦是哦|👍|👌|🆗)"
                         r"[\s。．.、，,～~！!…]*$", re.I)
_WARM_EMOJI = set("😂🤣😆😹😍🥰😘😻❤💕💖💗💞🧡💛💚💙💜🤍🥺😭🥹🤩👏🎉🙏😳🤭😮😱")
_CUSTOM_EMOJI_RE = re.compile(r"<a?:\w+:\d+>|\[表情[^\]]*\]")
CLOSING_RE = re.compile(r"晚安|掰|拜拜|bye|886|先睡|去睡|睡了|先去|先忙|去忙|再聊|明天見|下次聊|先這樣|回頭聊|晚點聊|等等聊",
                        re.I)
_QMARK_RE = re.compile(r"[?？]|嗎|呢")
_OPEN_Q_RE = re.compile(r"什麼|甚麼|怎麼|怎樣|為什麼|為啥|哪|幾|多少|如何|誰|啥|咋")
_REQUEST_RE = re.compile(r"記得|別忘|不要忘|早點|小心|快去|你先|幫我|一起|好不好|要不要|可以嗎|去吃|去睡|多喝|吃飯|休息")
_HEARTFELT_RE = re.compile(r"跟你說|告訴你|你看|終於|好開心|超開心|好難過|其實我|我一直|分享|想給你看|第一次|好想")
BUSY_RE = re.compile(r"在忙|很忙|好忙|忙死|上班|開會|上課|考試|在外面|開車|騎車|在路上|等等|晚點|待會|先睡|要睡|想睡|好睏|睏了|"
                     r"好累|累了|晚安|洗澡|掰")


def _clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def _emoji_only(s: str) -> bool:
    """只有表情符號（含 Discord 自訂表情）；笑哭、愛心、感動這類有情緒的表情不算敷衍。"""
    s = (s or "").strip()
    if not s:
        return False
    rest = _CUSTOM_EMOJI_RE.sub("", s).strip()
    if not rest:
        return True
    if any(ch in _WARM_EMOJI for ch in rest):
        return False
    return all(unicodedata.category(ch) in ("So", "Sk", "Mn", "Cf", "Zs") for ch in rest)


def is_minimal_reply(text: str) -> bool:
    """整批訊息都是「嗯」「喔」「好」「ok」「👍」或單純表情這種極短回覆。"""
    lines = [x.strip() for x in (text or "").split("\n") if x.strip()]
    return bool(lines) and all(_MINIMAL_RE.match(x) or _emoji_only(x) for x in lines)


def brushoff_weight(char_turn: str) -> float:
    """角色上一輪說的話 → 被回「嗯」算不算敷衍：0 = 不算；1 = 一般；BRUSHOFF_STRONG = 角色講了一大段心裡話。

    - 太短、是道別（晚安/掰/先去忙）→ 不算
    - 是非題（「你吃飽了嗎」「要看嗎」）→「嗯」「好」就是答案，不算
    - 叮嚀/提議（「記得帶傘」「要不要一起」）→「好」是答應，不算
    - 分享一件事、或問開放式問題（「你今天過得怎樣」）→ 算
    """
    t = (char_turn or "").strip()
    if len(t) < 8 or CLOSING_RE.search(t):
        return 0.0
    bubbles = [b for b in t.split("\n") if b.strip()]
    q = next((b for b in reversed(bubbles) if _QMARK_RE.search(b)), "")
    if q:
        if not _OPEN_Q_RE.search(q):
            return 0.0
    else:
        if _REQUEST_RE.search(t) or len(t) < 12:
            return 0.0
    return BRUSHOFF_STRONG if (len(t) >= 40 or SAD_RE.search(t) or _HEARTFELT_RE.search(t)) else 1.0


@dataclass
class TensionUpdate:
    before: float = 0.0
    after: float = 0.0
    event: str = ""          # "" | rise | softened | cleared | ignored_distress | brushoff
    effective: float = 0.0   # 這一輪實際用於風格/時機的值（安全規則套用後）
    brushoff: int = 0        # 這輪被敷衍的程度：0 = 沒有；1 = 一般；2 = 連續兩次或角色講了一大段


@dataclass
class BrushOff:
    level: int = 0           # 0 = 不算；1 = 一般；2 = 比較受傷
    streak: bool = False     # 連續兩次都被這樣回
    heartfelt: bool = False  # 角色上一輪講了一大段 / 心裡話
    before: float = 0.0
    after: float = 0.0
    why: str = ""            # level 0 時的原因（除錯用）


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
BRUSHOFF_HINT = ("你剛剛很認真跟對方分享（或問）了一件事，他只回了一個字，你心裡有一點點失落。"
                 "回短一點，或輕輕問一句「你在忙喔」；不要明講生氣，也不要討拍、質問或說教。")
BRUSHOFF_HINT_STRONG = ("你剛剛很用心跟對方講了一段（或他已經連著兩次都只回一個字），你有點受傷。"
                        "這次回得比平常短、淡一點，或輕輕問一句「你在忙喔」「是不是不想聊這個」；"
                        "不要明講生氣，也不要討拍、質問或說教。他之後認真回你，你就自然恢復。")


def brushoff_hint(level: int) -> str:
    """被敷衍的那一輪給的提醒（自然語言、不露數字）；level 0 → 空字串。"""
    if level <= 0:
        return ""
    return BRUSHOFF_HINT_STRONG if level >= 2 else BRUSHOFF_HINT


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

    async def check_brushoff(self, char, uid: int, text: str) -> BrushOff:
        """對方用「嗯」「喔」「👍」回了角色剛剛認真分享/問的事 → tension 小幅上升（上限 BRUSHOFF_CEILING；
        每則角色訊息只算一次）。只看私訊。呼叫端負責：伺服器、distress、陌生人、深夜、功能開關。"""
        if not self.enabled:
            return BrushOff(why="disabled")
        if not is_minimal_reply(text):
            return BrushOff(why="not_minimal")
        cid = _raw(char)["id"]
        rows = await self.db.fetchall(
            "SELECT id, role, content, created_at FROM messages WHERE character_id=? AND scope_key=? "
            "ORDER BY id DESC LIMIT 24", (cid, f"dm:{uid}"))
        i, now_users = 0, []
        while i < len(rows) and rows[i]["role"] == "user":       # 這批（可能還有前面沒被回的幾則）
            now_users.append(rows[i])
            i += 1
        turn = []
        while i < len(rows) and rows[i]["role"] == "assistant":  # 角色上一輪（一個氣泡一列）
            turn.append(rows[i])
            i += 1
        prev_users = []
        while i < len(rows) and rows[i]["role"] == "user":       # 再上一批對方說的
            prev_users.append(rows[i])
            i += 1
        if not turn:
            return BrushOff(why="no_turn")
        if any(not is_minimal_reply(r["content"] or "") for r in now_users):
            return BrushOff(why="not_minimal")
        now = self.clock.now()
        if now - float(turn[0]["created_at"] or 0) > BRUSHOFF_MAX_AGE_H * 3600.0:
            return BrushOff(why="old")
        recent = [r for r in rows if r["role"] == "user" and now - float(r["created_at"] or 0) <= BRUSHOFF_BUSY_H * 3600]
        if any(BUSY_RE.search(r["content"] or "") for r in recent) or BUSY_RE.search(text or ""):
            return BrushOff(why="busy")
        weight = brushoff_weight("\n".join(r["content"] or "" for r in reversed(turn)))
        if weight <= 0:
            return BrushOff(why="not_a_share")
        key = f"tension_brushoff:{cid}:{uid}"
        seen = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
        if seen and seen["value"] == str(turn[0]["id"]):
            return BrushOff(why="seen")
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (key, str(turn[0]["id"])))
        streak = bool(prev_users) and all(is_minimal_reply(r["content"] or "") for r in prev_users)
        heartfelt = weight > 1.0
        level = 2 if (streak or heartfelt) else 1
        before = await self.current(char, uid)
        amount = BRUSHOFF_RISE * (0.5 + grudge_of(char)) * (BRUSHOFF_STRONG if level >= 2 else 1.0)
        after = await self.bump(char, uid, amount, ceiling=BRUSHOFF_CEILING)
        return BrushOff(level=level, streak=streak, heartfelt=heartfelt, before=before, after=after)
