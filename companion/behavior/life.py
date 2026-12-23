"""「有自己的生活」的行為：沒話聊就自然收尾、慢慢說出心事、溫和地關心、看到你跟別的角色聊天會酸一下。

以 mixin 形式給 Pipeline 用。全部只是多給模型一句提示，不多呼叫模型；對方難過、吵架中、在伺服器裡一律不做
（吃醋除外，它只在伺服器）。隨機走 ctx.rng，時間走 ctx.clock。
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from zoneinfo import ZoneInfo

from companion.behavior.decide import _EMOTION_KW, _over
from companion.state import news as _news
from companion.types import Appraisal, Obj

log = logging.getLogger(__name__)

_Q = re.compile(r"[?？]|嗎|呢$|什麼|怎麼|為什麼|哪|幾點|多少|誰")
_ABOUT_YOU = re.compile(r"你.{0,4}(還好|怎麼了|怎麼啦|有心事|有煩惱|不開心|在想什麼|的事|會不會累|壓力)|(說說|聊聊|講講).{0,3}你")
_GOING_OUT = re.compile(r"出門|出去|下班|放學|回家|要去|上班|上課|出發|騎車")
_LONELY = re.compile(r"只有你(懂|陪|會|可以|願意|在|了)|只剩你|只想(跟|和)你|沒有?什麼?朋友|沒人(可以)?(聊|陪|懂|理)|"
                     r"不想(出門|見人|跟人|去學校|去上班)|不需要(別人|朋友)")
HEAVY = re.compile(r"難過|想哭|哭了|崩潰|好累|壓力|分手|過世|去世|生病|住院|焦慮|害怕|想死|不想活|自殺|自殘|吵架|被罵|失眠")

WIND_GAP_S = 3 * 3600.0          # 兩次「我先去忙」至少隔這麼久
WIND_BACK_S = 40 * 60.0          # 說了要走之後，這段時間內對方又傳來 → 要說得通
RUN_GAP_S = 20 * 60.0            # 訊息間隔超過這麼久就不算同一段對話
SECRET_TRY_S = 6 * 3600.0
CARE_GAP_S = 3 * 86400.0
CARE_DAYS = 14
JEALOUS_WINDOW_S = 30 * 60.0
FORCE_KINDS = ("wind_down", "secret", "care", "weather", "jealous")
REPLY_MODES = ("normal", "late", "wake")   # 私訊裡「回對方」的三種情況：馬上回、晚點回、睡醒才回

CARE_HINTS = (
    "順口問他今天有沒有好好吃飯、有沒有睡夠。",
    "順口問他這幾天有沒有出去走走、曬曬太陽。",
    "順口問他最近有沒有跟朋友或家人碰面，有的話你會想聽他說。",
)


def _dict(o) -> dict:
    return o.raw() if isinstance(o, Obj) else o if isinstance(o, dict) else {}


def secrets_of(char) -> list[dict]:
    items = char.get("secrets") or []
    return [_dict(s) for s in items if _dict(s).get("id") and _dict(s).get("text")] if isinstance(items, list) else []


def secret_unlocked(secret: dict, rel) -> bool:
    w = _dict(secret.get("when"))
    if rel.trust < float(w.get("trust", 0)) or rel.familiarity < float(w.get("familiarity", 0)):
        return False
    order = ("stranger", "acquaintance", "close")
    need = str(w.get("stage") or "stranger")
    return need not in order or (rel.stage in order and order.index(rel.stage) >= order.index(need))


def lean_signals(rows: list[dict], tz) -> dict:
    """最近兩週的私訊 → 長期習慣的訊號（只看次數、時間和少數明講的句子）。"""
    days, nights, lonely = set(), set(), set()
    for r in rows:
        t = datetime.fromtimestamp(float(r["created_at"]), tz)
        days.add(t.date())
        if 1 <= t.hour < 5:
            nights.add(t.date())
        if _LONELY.search(r.get("content") or ""):
            lonely.add(t.date())
    heavy = len(days) >= 12 and len(rows) >= 60 * CARE_DAYS
    return {"days": len(days), "msgs": len(rows), "nights": len(nights), "lonely_days": len(lonely),
            "lean": bool((heavy and (len(nights) >= 5 or len(lonely) >= 2)) or len(lonely) >= 4)}


class LifeMixin:
    # ------------------------------------------------------------------ 小工具
    async def _kv_json(self, key: str) -> dict:
        try:
            d = json.loads(await self._kv_get(key) or "{}")
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    def force_life(self, char_id: str, uid: int, kind: str) -> None:
        """開發者指令：下一次有機會時一定觸發（跳過機率與冷卻，安全條件照舊）。"""
        self.__dict__.setdefault("_life_force", {})[(char_id, int(uid))] = kind

    def _forced_life(self, char_id: str, uid: int) -> str:
        return self.__dict__.get("_life_force", {}).get((char_id, int(uid)), "")

    def _clear_force(self, char_id: str, uid: int) -> None:
        self.__dict__.get("_life_force", {}).pop((char_id, int(uid)), None)

    # ------------------------------------------------------------------ 每輪（私訊）
    async def _life_hints(self, char, uid: int, rel, state, activity, appraisal: Appraisal, batch_text: str, *,
                          mode: str, in_guild: bool, scope: str, now_local, busy: bool, turns: int
                          ) -> tuple[list[str], dict]:
        """→（提示, meta）。一輪最多做一件；meta 交給 _life_sent 在真的送出後記錄。busy = 這輪要講提醒或要用工具。"""
        if in_guild or mode not in REPLY_MODES:
            return [], {}
        forced = self._forced_life(char.id, uid)
        forced = "" if forced == "jealous" else forced      # 吃醋在伺服器觸發，不該擋住私訊的行為
        if mode != "normal" and not forced:                 # 平常只在馬上回時做；開發者觸發的話，睡醒或晚回也算
            return [], {}
        if (appraisal.distress_level >= 0.4 or HEAVY.search(batch_text)
                or float(getattr(rel, "tension", 0.0) or 0.0) >= 0.35 or appraisal.apology):
            return [], {}
        try:
            back = await self._wind_back(char, uid)
            if back and not forced:
                return [back], {}
            if busy:
                return [], {}
            for kind, fn in (("care", self._care_turn), ("secret", self._secret_turn), ("wind_down", self._wind_turn),
                             ("weather", self._weather_turn)):
                if forced and forced != kind:
                    continue
                hint, meta = await fn(char, uid, rel, state, activity, appraisal, batch_text, scope=scope,
                                      now_local=now_local, turns=turns, force=forced == kind)
                if hint:
                    return [hint], {"kind": kind, **meta}
            if forced and await self._force_impossible(char, uid, rel, forced):
                self._clear_force(char.id, uid)      # 根本不可能成立（沒下雨、心事都說完了）：放掉，不要一直卡著
                await self._decision(char, uid, "life_trigger_impossible", what=forced)
            elif forced:                             # 只是這則不適合（例如對方在講心情）：留到下一則
                await self._decision(char, uid, "life_trigger_waiting", what=forced)
        except Exception:
            log.exception("life hints failed")
        return [], {}

    async def _force_impossible(self, char, uid: int, rel, kind: str) -> bool:
        if kind == "secret":
            return not self._flag("secrets_enabled") or all(
                s["told_at"] for s in await self.secret_progress(char, uid, rel))
        if kind == "weather":
            wx, _city = await self._rain_source(uid)
            return wx is None or not wx.rain_soon(self.ctx.clock.now())
        return False

    # ------------------------------------------------------------------ 每個人自己的城市
    async def _user_city(self, uid: int) -> dict:
        return await self._kv_json(f"city:{uid}")

    async def _user_weather(self, uid: int):
        """(對方城市的天氣或 None, 城市設定)。沒設城市 → (None, {})。"""
        city = await self._user_city(uid)
        pool = getattr(self.ctx, "weather_pool", None)
        if not city or pool is None:
            return None, city
        try:
            return await pool.get(city["lat"], city["lon"], city.get("name", "")), city
        except Exception:
            log.debug("user weather failed", exc_info=True)
            return None, city

    async def _rain_source(self, uid: int):
        """判斷「對方要不要帶傘」要看哪裡的天氣：有設城市看那裡（抓不到就不猜），沒設就看角色這邊。"""
        wx, city = await self._user_weather(uid)
        if city:
            return wx, city
        return getattr(self.ctx, "weather", None), {}

    async def _user_weather_line(self, uid: int) -> str:
        """私訊用：對方那邊現在的天氣。伺服器裡不放（城市是對方的私事）。"""
        wx, city = await self._user_weather(uid)
        if wx is None:
            return ""
        s = wx.describe(self.ctx.clock.now())
        return s.replace("你那邊", "對方那邊", 1) + "（對方自己設定的城市；沒聊到就不用提）" if s else ""

    # ------------------------------------------------------------------ 新聞
    def _news_line(self, char) -> str:
        """這個角色今天滑手機看到的一則輕鬆新聞（不是每天都有）。"""
        news = getattr(self.ctx, "news", None)
        if news is None:
            return ""
        try:
            ds = datetime.fromtimestamp(self.ctx.clock.now(), ZoneInfo(self._tz(char))).date().isoformat()
            it = news.seen_today(char, ds, char.get("interests") or [])
        except Exception:
            log.debug("news line failed", exc_info=True)
            return ""
        return f"你今天滑手機時看到一則新聞：「{it['title']}」（想到再聊，不用硬提；只看過標題，細節別編）。" if it else ""

    def _news_hint(self, text: str) -> str:
        """對方在聊時事時，給角色今天看過的標題。"""
        news = getattr(self.ctx, "news", None)
        items = news.headlines(8) if news is not None else []
        if not items or not _news.talks_about_news(text, items):
            return ""
        lines = "\n".join(f"- {it['title']}" + (f"（{it['source']}）" if it["source"] else "") for it in items)
        return ("你今天滑手機有看到這些新聞標題（只看過標題，細節不知道）：\n" + lines
                + "\n對方聊到的事在裡面的話，可以自然地接；細節不要編，真的需要可以去查。政治的事不用選邊站。"
                  "不在裡面、你也不知道的事，就老實說沒注意到。")

    async def _life_sent(self, char, uid: int, meta: dict, sent: list[str]) -> None:
        """訊息真的送出後才記錄（沒送出去就當作沒發生，下次再說）。"""
        kind, now = meta.get("kind"), self.ctx.clock.now()
        if not kind:
            return
        try:
            self._clear_force(char.id, uid)
            if kind == "wind_down":
                await self._kv_set(f"wind:{char.id}:{uid}", json.dumps({"ts": now}))
            elif kind == "care":
                await self._kv_set(f"care:{uid}", json.dumps({"ts": now}))
            elif kind == "weather":
                await self._kv_set(f"wxhint:{char.id}:{uid}", json.dumps({"ts": now}))
            elif kind == "secret":
                text, keys = "\n".join(sent), [str(k) for k in meta.get("keys") or []]
                st = await self._kv_json(f"secret:{char.id}:{uid}")
                st["try"] = now
                told = not keys or any(k in text for k in keys)
                if told:
                    st.setdefault("told", {})[meta["id"]] = now
                await self._kv_set(f"secret:{char.id}:{uid}", json.dumps(st))
                await self._decision(char, uid, "secret_told" if told else "secret_not_yet", id=meta["id"])
                return
            await self._decision(char, uid, f"life_{kind}", **{k: v for k, v in meta.items() if k != "kind"})
        except Exception:
            log.exception("life bookkeeping failed")

    # ------------------------------------------------------------------ 沒話聊就收尾
    async def _run_length(self, char, scope: str) -> int:
        """目前這一段連續對話有幾則（雙方合計）。"""
        rows = await self.ctx.db.fetchall(
            "SELECT created_at FROM messages WHERE character_id=? AND scope_key=? ORDER BY id DESC LIMIT 40",
            (char.id, scope))
        n, prev = 0, self.ctx.clock.now()
        for r in rows:
            if prev - float(r["created_at"]) > RUN_GAP_S:
                break
            n, prev = n + 1, float(r["created_at"])
        return n

    async def _wind_turn(self, char, uid, rel, state, activity, appraisal, text, *, scope, now_local, turns, force):
        rate = float(self._b("wind_down_rate", 0.35))
        emo = (appraisal.user_emotion or "").lower()
        asked = bool(_Q.search(text))
        if (rate <= 0 and not force) or (asked and not force) or any(k in emo for k in _EMOTION_KW) \
                or appraisal.reply_need == "deep" or appraisal.intensity >= 0.6:
            return "", {}
        now = self.ctx.clock.now()
        last = float((await self._kv_json(f"wind:{char.id}:{uid}")).get("ts") or 0)
        if not force and now - last < WIND_GAP_S:
            return "", {}
        run = await self._run_length(char, scope)
        nxt = None
        if activity.name == "free" and 0 < activity.until - now <= 15 * 60:   # 等等真的有事
            act = await self.ctx.sched.current_activity(char, at=activity.until + 120)
            nxt = act if act.name != "free" else None
        rows = await self.ctx.db.fetchall(
            "SELECT content FROM messages WHERE character_id=? AND scope_key=? AND role='user' ORDER BY id DESC LIMIT 3",
            (char.id, scope))
        dry = len(rows) >= 3 and all(len((r["content"] or "").strip()) <= 10 and not _Q.search(r["content"] or "")
                                     for r in rows)
        if nxt is not None and run >= 4:
            p, why = 0.5, {"sleep": "差不多要去睡了", "work": "等等要開始忙了", "class": "等等要上課了"}.get(
                nxt.name, "等等有事要做")
            if nxt.label:
                why += f"（{nxt.label}）"
        elif dry and run >= 12 and activity.name == "free":
            tired = max(_over(state, "sleepiness", 0.4), 1.0 - 2.0 * float(state.energy), 0.0)
            p, why = min(0.8, rate * (1.0 + tired) * (1.0 + max(0.0, 0.5 - float(state.social)))), ""
        elif force:
            p, why = 1.0, ""
        else:
            return "", {}
        if not force and self.ctx.rng.random() >= (p if rate > 0 else 0.0):
            return "", {}
        reason = f"你{why}，" if why else "挑一件你現在真的會去做的小事（照你的作息跟今天的事），"
        return (("先簡單回答對方剛剛問的。" if asked else "") + "話題聊得差不多了，不用硬找新話題，也不要再問問題。" + reason
                + "自然跟對方說一聲，之後再聊。語氣輕鬆，不要道歉，也不要像在趕人。"), {"run": run}

    async def _wind_back(self, char, uid) -> str:
        """剛說完要去忙，對方又傳來：提醒要說得通（只提醒一次）。"""
        key = f"wind:{char.id}:{uid}"
        d = await self._kv_json(key)
        ago = self.ctx.clock.now() - float(d.get("ts") or 0)
        if not d.get("ts") or d.get("back") or ago > WIND_BACK_S:
            return ""
        await self._kv_set(key, json.dumps({**d, "back": 1}))
        when = "剛剛" if ago < 120 else f"{round(ago / 60)} 分鐘前"
        return (f"你{when}才說要先去忙別的。對方如果是在道別，簡單回一句就好；如果還想聊，可以繼續，"
                "但要說得通（例如還沒去、剛好弄完），不要當作沒說過，也不要再說一次要走。")

    # ------------------------------------------------------------------ 心事
    async def secret_progress(self, char, uid: int, rel) -> list[dict]:
        """[{id, text, surface, keys, told_at, unlocked, when}]，照順序。"""
        told = _dict((await self._kv_json(f"secret:{char.id}:{uid}")).get("told"))
        return [{**s, "told_at": told.get(str(s["id"])), "unlocked": secret_unlocked(s, rel)} for s in secrets_of(char)]

    async def _secret_context(self, char, uid: int, rel) -> str:
        """給提示詞：說過的心事（要記得），以及下一段還不想說的（只給表面，內容不給模型）。"""
        if not self._flag("secrets_enabled"):
            return ""
        try:
            items = await self.secret_progress(char, uid, rel)
        except Exception:
            log.debug("secret context failed", exc_info=True)
            return ""
        out = [f"你跟對方說過這件心事：{s['text']}" for s in items if s["told_at"]]
        nxt = next((s for s in items if not s["told_at"]), None)
        if nxt and nxt.get("surface"):
            out.append(f"你心裡有件事還沒跟對方說（{nxt['surface']}）。沒問到就不用提；"
                       "問到了就輕輕帶過、說之後再講，不要自己編內容。")
        return "\n".join(out)

    async def _secret_turn(self, char, uid, rel, state, activity, appraisal, text, *, scope, now_local, turns, force):
        if not self._flag("secrets_enabled"):
            return "", {}
        items = await self.secret_progress(char, uid, rel)
        nxt = next((s for s in items if not s["told_at"]), None)
        if nxt is None or (not force and not nxt["unlocked"]):
            return "", {}
        now, st = self.ctx.clock.now(), await self._kv_json(f"secret:{char.id}:{uid}")
        asked = bool(_ABOUT_YOU.search(text))
        if not force:
            last = max([float(s["told_at"]) for s in items if s["told_at"]] or [0.0])
            if now - last < float(self._b("secret_gap_days", 4)) * 86400.0:
                return "", {}
            if now - float(st.get("try") or 0) < SECRET_TRY_S and not asked:
                return "", {}
            if turns < 6 or (appraisal.reply_need == "short" and not asked):
                return "", {}
            p = 0.06 * (2.0 if now_local.hour >= 22 or now_local.hour < 5 else 1.0) \
                * (2.5 if appraisal.reply_need == "deep" else 1.0)
            if self.ctx.rng.random() >= (0.7 if asked else p):
                return "", {}
        return (f"你心裡一直有件事：{nxt['text']}\n你現在夠信任對方了。先好好回應對方說的，如果接得上，"
                "就用自己的話說出其中一點點，兩三句就好，可以有點猶豫，不用一次講完，也不要求對方安慰。"
                "真的接不上就別硬說。"), {"id": str(nxt["id"]), "keys": nxt.get("keys") or [], "plan": "normal"}

    # ------------------------------------------------------------------ 溫和的關心
    async def lean_status(self, char, uid: int, *, fresh: bool = False) -> dict:
        """最近兩週是不是太依賴聊天（所有角色的私訊合計）。每人快取 6 小時。"""
        cache = self.__dict__.setdefault("_lean_cache", {})
        now = self.ctx.clock.now()
        hit = cache.get(uid)
        if hit and now - hit[0] < 6 * 3600 and not fresh:
            return hit[1]
        ids = list(getattr(self.ctx, "characters", None) or {}) or [char.id]
        rows = await self.ctx.db.fetchall(
            f"SELECT created_at, content FROM messages WHERE character_id IN ({','.join('?' * len(ids))}) "
            "AND scope_key=? AND role='user' AND created_at>=?", (*ids, f"dm:{uid}", now - CARE_DAYS * 86400.0))
        tzname = (await self._user_settings(uid)).get("timezone") or self._tz(char)
        try:
            tz = ZoneInfo(tzname)
        except Exception:
            tz = ZoneInfo("Asia/Taipei")
        out = lean_signals(rows, tz)
        cache[uid] = (now, out)
        return out

    async def _is_lean(self, char, uid: int) -> bool:
        if not self._flag("care_enabled"):
            return False
        try:
            return bool((await self.lean_status(char, uid))["lean"])
        except Exception:
            log.debug("lean check failed", exc_info=True)
            return False

    async def _care_turn(self, char, uid, rel, state, activity, appraisal, text, *, scope, now_local, turns, force):
        if not force:
            if turns < 4 or _Q.search(text) or not await self._is_lean(char, uid):
                return "", {}
            last = float((await self._kv_json(f"care:{uid}")).get("ts") or 0)     # 所有角色共用，不會輪流唸
            if self.ctx.clock.now() - last < CARE_GAP_S or self.ctx.rng.random() >= 0.3:
                return "", {}
        return ("你有點掛心對方的日常。先回應對方說的，再" + self.ctx.rng.choice(CARE_HINTS)
                + "像朋友一樣一句就好：不要說教、不要分析他、不要說他太常找你，也不要讓他覺得被推開。"), {}

    # ------------------------------------------------------------------ 天氣
    def _weather_line(self) -> str:
        wx = getattr(self.ctx, "weather", None)
        if wx is None:
            return ""
        try:
            s = wx.describe(self.ctx.clock.now())
        except Exception:
            log.debug("weather line failed", exc_info=True)
            return ""
        return s + "（對方不一定在同一個地方；沒聊到就不用特別提。）" if s else ""

    async def _weather_turn(self, char, uid, rel, state, activity, appraisal, text, *, scope, now_local, turns, force):
        wx, city = await self._rain_source(uid)
        if wx is None:
            return "", {}
        now = self.ctx.clock.now()
        rain = wx.rain_soon(now)
        if not rain or (not force and not _GOING_OUT.search(text)):
            return "", {}
        if not force:
            last = float((await self._kv_json(f"wxhint:{char.id}:{uid}")).get("ts") or 0)
            if now - last < 12 * 3600 or self.ctx.rng.random() >= 0.7:
                return "", {}
        if city:
            where = f"對方那邊（{city.get('name', '')}）"
            return ((f"{where}正在下雨。" if rain == "now" else f"{where}晚點可能會下雨。")
                    + "對方好像要在外面跑，可以順口叫他記得帶傘。"), {}
        return (("你那邊正在下雨。" if rain == "now" else "你那邊晚點可能會下雨。")
                + "對方好像要在外面跑，可以順口叫他記得帶傘；你不確定他那邊有沒有下，別說得太肯定。"), {}

    # ------------------------------------------------------------------ 吃醋（伺服器）
    def _note_talk(self, char, batch) -> str:
        """記下「這個人正在跟哪個角色講話」；回傳這批訊息的對象（沒有 = 空字串）。"""
        talk = self.__dict__.setdefault("_talk", {})
        now, to = self.ctx.clock.now(), ""
        for m in batch:
            other = getattr(m, "talking_to", "") or ""
            if not other or other == char.id:
                continue
            to = other
            key = (char.id, m.channel_id, m.author_id)
            talk[key] = [t for t in talk.get(key, []) if now - t[0] <= JEALOUS_WINDOW_S][-20:] + [(now, other)]
        return to

    async def _jealous_hint(self, char, batch, state, rel, activity, since_min: float) -> str:
        """對方正跟別的角色聊得開心 → 偶爾酸一句的提示；空字串 = 這次不做。"""
        to = self._note_talk(char, batch)
        last = batch[-1]
        uid = last.author_id
        if not to:
            return ""
        force = self._forced_life(char.id, uid) == "jealous"
        rate = float(self._b("jealous_rate", 0.12))
        text = "\n".join(m.content or "" for m in batch)
        if HEAVY.search(text) or (rate <= 0 and not force):       # 對方在講心事：絕對不鬧
            return ""
        temp = char.get("temperament")
        level = float(temp.get("jealousy", 1.0)) if temp is not None else 1.0
        now = self.ctx.clock.now()
        if not force:
            seen = [t for t in self._talk.get((char.id, last.channel_id, uid), []) if now - t[0] <= JEALOUS_WINDOW_S]
            if (len(seen) < 3 or level <= 0 or since_min < 30 or rel.stage == "stranger" or rel.affection < 40
                    or activity.availability < 0.5):
                return ""
            attach = {"anxious": 1.6, "avoidant": 0.6}.get(temp.get("attachment", "") if temp is not None else "", 1.0)
            p = rate * level * attach * (0.6 + 0.8 * rel.affection / 100.0) \
                * (1.0 + _over(state, "insecure", 0.3)) * (1.0 + 0.5 * float(rel.longing))
            if self.ctx.rng.random() >= min(0.5, p):
                return ""
            # 同一個人一天最多被鬧一次，不管哪個角色。先占位再查資料庫：好幾個角色會同時看到同一則訊息
            claim, gap = self.__dict__.setdefault("_jealous_at", {}), float(self._b("jealous_gap_h", 24)) * 3600.0
            if now - claim.get(uid, -1e18) < gap:
                return ""
            before = claim.get(uid)
            claim[uid] = now
            stored = float((await self._kv_json(f"jealous:{uid}")).get("ts") or 0)
            tension = 0.0
            eng = getattr(self.ctx, "tension", None)
            if eng is not None:
                try:
                    tension = float(await eng.current(char, uid))
                except Exception:
                    pass
            if now - stored < gap or tension >= 0.35 or await self._is_lean(char, uid):
                if before is None:
                    claim.pop(uid, None)
                else:
                    claim[uid] = before
                return ""
        await self._kv_set(f"jealous:{uid}", json.dumps({"ts": now}))
        self._clear_force(char.id, uid)
        await self._decision(char, uid, "jealous", to=to, forced=force)
        other = (getattr(self.ctx, "characters", None) or {}).get(to)
        name = other.get("name", to) if other is not None else to
        return (f"沒有人叫你。{last.author_name}正在跟你認識的{name}聊得很開心，你看到了，心裡有一點點酸。"
                "照你自己的個性，用鬧著玩的口氣插一句就好，像在虧他們。"
                "不要說沒人理你、不要叫對方選邊或來陪你、不要真的生氣；旁邊有別人，不要提你們私下的事。")
