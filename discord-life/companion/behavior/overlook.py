"""漏看訊息：對方一次連發好幾則時，角色偶爾只看到其中幾則，漏掉中間一兩則不重要的短句；
之後某一輪（通常是下一輪、幾小時內）不忙的時候才發現，自然補一句「欸剛剛沒看到你說…」。

以 mixin 形式給 Pipeline 用，不多呼叫模型：
- 漏看的訊息照樣寫進資料庫（記憶抽取、之後「發現」都靠它），只是這一輪不放進 batch_text；
  還沒發現之前，載入對話紀錄時也先拿掉（_overlook_hidden_ids），模型看不到。
- 只在「馬上回（normal）」和「晚點回（late）」兩種模式做；睡醒才回（wake）跟插話（chime）不做。
- 永遠不漏看：最後一則、叫到名字或 @ 的、帶圖片/檔案/網址的、提醒相關或講到幾點的、心情沉重或敏感的、
  認真的問題、請你幫忙的、道別的、很長的；對方難過（distress >= 0.5）、在吵架、在道歉、剛抱怨被忽略時整批都不漏看。
- 私訊漏看的內容只存在那個私訊的 scope；伺服器只會在同一個頻道提起（本來就是在那裡公開說的話）。
隨機一律走 ctx.rng，時間一律走 ctx.clock；沒有符合條件的訊息時完全不抽亂數，不影響其他行為的亂數序列。
"""
from __future__ import annotations

import difflib
import json
import logging
import re

from companion import reminders as R
from companion.behavior.human import SENSITIVE_RE
from companion.behavior.life import HEAVY

log = logging.getLogger(__name__)

MODES = ("normal", "late")          # 會漏看、也會發現的模式
BUSY_ACTS = ("work", "class", "sleep")
DEFAULT_OVERLOOK_RATE = 0.08        # behavior.overlook_rate 預設（連發三則、有空又不累時漏看一則的機率）
MAX_P = 0.5                         # 一批最多這麼容易漏看（再忙再累也一樣）
MAX_LEN = 60                        # 超過這麼長的訊息不會漏看（打這麼多字通常是重要的事）
QUOTE_LEN = 50
COMPLAIN_WINDOW_S = 2 * 3600.0      # 對方抱怨被忽略後這段時間內，很少再漏看
RECENT_S = 20 * 60.0
EARLIER_S = 2 * 3600.0

_URL = re.compile(r"https?://|www\.", re.I)
_TAG = re.compile(r"\[(?:附件|檔案|圖片|貼圖|影片|語音|gif|GIF)[^\]]*\]")
_EMOJI_CODE = re.compile(r"<a?:\w+:\d+>|:\w+:")
_FILLER = re.compile(
    r"真的假的|原來如此|我的天|笑死|好扯|真假|是喔|是哦|這樣喔|這樣哦|原來|天啊|天哪|好喔|好哦|好吧|好啊|好呀|沒事|"
    r"對啊|對呀|對阿|也是|有道理|okay|ok|lol|哈+|呵+|嘻+|ㄏ+|蛤+|哇+|靠+|酷+|讚+|嗯+|恩+|喔+|哦+|噢+|欸+|"
    r"耶+|啊+|阿+|呀+|啦+|吧+|嘛+|唷+|齁+|xd+|w+", re.I)
_Q = re.compile(r"[?？]|嗎|呢|什麼|怎麼|為什麼|為何|哪|幾點|多少|誰|是不是|會不會|要不要|有沒有|好不好|可不可以|能不能")
_YOU = re.compile(r"你|妳|您")
_SERIOUS = re.compile(r"認真|老實|說真的|真心|怎麼辦|該怎麼|該不該|要不要|生氣|討厭|在意|重要|喜歡我|我們(?:之間|兩個|倆|的關係)|以後|未來|約|見面|答應")
_ASK = re.compile(r"幫我|幫忙|拜託|請你|麻煩你|教我|告訴我|查一下|算一下|翻譯|推薦|可以.{0,8}嗎|能不能|可不可以|你覺得")
_CLOCK = re.compile(r"\d{1,2}\s*[:：]\s*\d{2}|[0-9０-９]{1,2}\s*[點点]|"
                    r"(?<![有早晚快慢差好多少])[一二兩三四五六七八九十]{1,3}\s*[點点](?![點点心])")
_BYE = re.compile(r"晚安|掰掰|拜拜|bye|先睡|去睡|睡了|先去|下線|先這樣|等等聊|晚點聊|待會聊|回頭聊|先忙", re.I)
_IGNORED = re.compile(
    r"不[理回甩]我|都不[理回看]|沒[在有]?[理回]我|理我[啦嘛啊阿]|理一下我|已讀不回|無視我|忽略我|跳過我|漏看|"
    r"(?:有|沒有?)看到我(?:剛剛|剛才|前面|上面)?(?:說|講|傳|問|的訊息)|"
    r"(?:剛剛|剛才|前面|上面)(?:說|講|問|傳)的.{0,6}(?:呢|勒|咧|沒回|不回)|"
    r"我(?:剛剛|剛才|前面|上面)?(?:有)?(?:說|講|問|傳)(?:的|過)?.{0,8}你(?:都)?(?:沒|沒有|不)(?:回|看|理)")


# ---------------------------------------------------------------- 純函式
def _num(o, key: str, default: float) -> float:
    try:
        v = getattr(o, key, default)
        return float(default if v is None else v)
    except (TypeError, ValueError):
        return float(default)


def _core(text: str) -> str:
    """比對用：去掉空白、標點、表情符號、轉大小寫。"""
    s = _EMOJI_CODE.sub("", text or "")
    return re.sub(r"[\W_]+", "", s).lower()


def is_trivial(text: str) -> bool:
    """只是語助詞、笑聲、附和（「哈哈」「好喔」「真的假的」）：漏掉也沒什麼好補的。"""
    s = _core(_TAG.sub("", text or ""))
    return len(_FILLER.sub("", s)) < 2


def ignored_complaint(text: str) -> bool:
    """對方在抱怨你沒理他、沒看到他說的話。"""
    return bool(_IGNORED.search(text or ""))


def _name_hit(text: str, char) -> bool:
    try:
        from companion.bot import name_hit
        return bool(name_hit(text, char))
    except Exception:          # 沒有 discord 套件（例如單獨測試）：用同樣的規則自己比
        low = (text or "").lower()
        for w in (char.get("name_false_hits") or []) if char is not None else []:
            if w:
                low = low.replace(str(w).lower(), "\x00")
        names = [char.get("name")] + list(char.get("aliases") or []) if char is not None else []
        return any(n and str(n).lower() in low for n in names)


def has_media(m) -> bool:
    text = getattr(m, "content", "") or ""
    return bool(getattr(m, "attachments", 0) or getattr(m, "media", None) or getattr(m, "files", None)
                or getattr(m, "annotated", False) or _URL.search(text) or _TAG.search(text))


def miss_reason(m, idx: int, n: int, char, *, in_guild: bool, keep_ids=()) -> str:
    """這則能不能漏看：空字串 = 可以；否則回傳不能漏看的原因。"""
    text = (m.content or "").strip()
    if idx >= n - 1:
        return "last"
    if m.discord_id in set(keep_ids or ()):
        return "keep"
    if not text:
        return "empty"
    if has_media(m):
        return "media"
    if (in_guild and getattr(m, "mentioned", False)) or _name_hit(text, char):
        return "name"
    if R.strong_trigger(text) or R.weak_trigger(text) or R.CANCEL.search(R.norm(text)) or _CLOCK.search(text):
        return "reminder"            # 提醒相關，或講到幾點（常是約定、行程）
    if HEAVY.search(text) or SENSITIVE_RE.search(text) or _SERIOUS.search(text):
        return "serious"
    if _ASK.search(text):
        return "ask"
    if _BYE.search(text):
        return "bye"
    if len(_core(text)) > MAX_LEN:
        return "long"
    if is_trivial(text):
        return "trivial"
    return ""


def miss_weight(text: str, idx: int) -> float:
    """越短、越像隨口一句、越在中間，越容易被滑過去。"""
    L = len(_core(text))
    w = 1.0 if L <= 10 else 0.6 if L <= 25 else 0.3
    if idx == 0:
        w *= 0.5                       # 第一則通常會看到，漏的多半是中間
    if _Q.search(text):
        w *= 0.4 if _YOU.search(text) else 0.6
    if "!" in text or "！" in text:
        w *= 0.6
    return w


def candidates(batch, char, *, in_guild: bool, keep_ids=()) -> list[tuple[int, float]]:
    """[(位置, 權重)]：這批裡可以漏看的訊息。"""
    n = len(batch)
    out = []
    for i, m in enumerate(batch):
        if not miss_reason(m, i, n, char, in_guild=in_guild, keep_ids=keep_ids):
            out.append((i, miss_weight(m.content or "", i)))
    return out


def overlook_probability(n: int, rate: float, state=None, activity=None) -> float:
    """這批會漏看的機率：則數越多、越累、越忙越容易。rate = 對方連發三則、角色有空又不累時的機率。"""
    if n < 2 or rate <= 0:
        return 0.0
    p = rate * (n - 1) / 2.0
    energy = _num(state, "energy", 0.7)
    sleepy = _num(state, "sleepiness", 0.2)
    focus = _num(state, "focus", 0.3)
    tired = max(max(0.0, 0.5 - energy) * 2.0, max(0.0, sleepy - 0.4) / 0.6)
    p *= 1.0 + 0.6 * min(1.0, tired)
    name = getattr(activity, "name", "free") if activity is not None else "free"
    if name in ("work", "class"):
        p *= 1.8
    elif name == "sleep" or _num(activity, "availability", 1.0) < 0.5:
        p *= 1.4
    if focus > 0.6:
        p *= 1.0 + (focus - 0.6)       # 正在專心做別的事
    return max(0.0, min(MAX_P, p))


def act_busy(activity) -> bool:
    if activity is None:
        return False
    return getattr(activity, "name", "free") in BUSY_ACTS or _num(activity, "availability", 1.0) < 0.5


def weighted_pick(rng, cands: list[tuple[int, float]], k: int) -> list[int]:
    """依權重不放回地抽 k 個位置（只用 rng.random()）。"""
    pool = [(i, max(1e-6, w)) for i, w in cands]
    out: list[int] = []
    for _ in range(min(k, len(pool))):
        r = rng.random() * sum(w for _i, w in pool)
        for j, (i, w) in enumerate(pool):
            r -= w
            if r <= 0 or j == len(pool) - 1:
                out.append(i)
                pool.pop(j)
                break
    return sorted(out)


def repeated(text: str, others) -> bool:
    """對方後來又說了一樣（或幾乎一樣）的事。"""
    a = _core(text)
    if len(a) < 2:
        return False
    for o in others:
        b = _core(o)
        if not b:
            continue
        if a in b or (len(b) >= max(3, 0.6 * len(a)) and b in a):
            return True
        if difflib.SequenceMatcher(None, a, b).ratio() >= 0.7:
            return True
    return False


def _quote(text: str) -> str:
    s = " ".join((text or "").split())
    return s if len(s) <= QUOTE_LEN else s[:QUOTE_LEN] + "…"


def notice_hint(items: list[dict], *, now: float, complained: bool = False) -> str:
    quotes = "和".join(f"「{_quote(i.get('text', ''))}」" for i in items[:2])
    age = now - min(float(i.get("ts") or now) for i in items)
    when = "剛剛" if age < RECENT_S else "稍早" if age < EARLIER_S else "早一點的時候"
    if complained:
        return (f"對方好像在說你沒理他。你往上看，才發現{when}真的漏看了他說的{quotes}："
                "老實說剛剛沒看到，簡單說聲抱歉，再補回應那句。不要找藉口，也不要長篇道歉。")
    return (f"你{when}漏看了對方說的{quotes}，現在才看到。先回應對方現在說的，"
            "再自然地補一句（例如「欸剛剛沒看到你說…」），輕輕帶過就好，不用鄭重道歉。")


# ---------------------------------------------------------------- mixin
class OverlookMixin:
    """需要 Pipeline 的 self.ctx / self._b / self._decision，以及 HumanMixin 的 _kv_get/_kv_set/_kv_del。"""

    def _overlook_on(self) -> bool:
        try:
            return float(self._b("overlook_rate", DEFAULT_OVERLOOK_RATE)) > 0
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _overlook_key(char, scope: str) -> str:
        return f"overlook:{char.id}:{scope}"

    # 開發者指令：下一批能漏看的一定漏看（跳過機率與冷卻；安全條件照舊）
    def force_overlook(self, char_id: str, uid: int) -> None:
        self.__dict__.setdefault("_overlook_force", set()).add((char_id, int(uid)))

    def _overlook_forced(self, char_id: str, uid: int) -> bool:
        return (char_id, int(uid)) in self.__dict__.get("_overlook_force", set())

    # ------------------------------------------------------------------ 儲存（kv）
    async def _overlook_load(self, char, scope: str) -> list[dict]:
        try:
            d = json.loads(await self._kv_get(self._overlook_key(char, scope)) or "[]")
            return [i for i in d if isinstance(i, dict)] if isinstance(d, list) else []
        except Exception:
            return []

    async def _overlook_save(self, char, scope: str, items: list[dict]) -> None:
        key = self._overlook_key(char, scope)
        if items:
            await self._kv_set(key, json.dumps(items, ensure_ascii=False))
        else:
            await self._kv_del(key)

    async def _overlook_items(self, char, scope: str) -> list[dict]:
        """還沒發現的漏看訊息（過期的順便清掉）。"""
        items = await self._overlook_load(char, scope)
        if not items:
            return []
        now = self.ctx.clock.now()
        try:
            ttl = float(self._b("overlook_notice_hours", 3)) * 3600.0
        except (TypeError, ValueError):
            ttl = 3 * 3600.0
        live = [i for i in items if now - float(i.get("ts") or 0) <= ttl]
        if len(live) != len(items):
            await self._overlook_save(char, scope, live)
            for i in items:
                if i not in live:
                    await self._decision(char, int(i.get("uid") or 0), "overlook_expired", id=i.get("id"), scope=scope)
        return live

    async def _overlook_hidden_ids(self, char, scope: str) -> set:
        """給 _load_history：還沒發現的漏看訊息，模型先看不到（資料庫照樣完整）。"""
        if not self._overlook_on():
            return set()
        try:
            return {int(i["id"]) for i in await self._overlook_items(char, scope) if i.get("id") is not None}
        except Exception:
            log.debug("overlook hidden ids failed", exc_info=True)
            return set()

    async def overlook_status(self, char, scope: str) -> list[dict]:
        """/debug 用：[{id, uid, text, age_min, turns}]。"""
        now = self.ctx.clock.now()
        return [{"id": i.get("id"), "uid": i.get("uid"), "text": _quote(i.get("text", "")),
                 "age_min": round((now - float(i.get("ts") or now)) / 60.0), "turns": int(i.get("turns") or 0)}
                for i in await self._overlook_items(char, scope)]

    # ------------------------------------------------------------------ 漏看
    async def _recent_complaint(self, char, uid: int, scope: str) -> bool:
        try:
            rows = await self.ctx.db.fetchall(
                "SELECT content FROM messages WHERE character_id=? AND scope_key=? AND role='user' AND author_id=? "
                "AND created_at>=? ORDER BY id DESC LIMIT 30",
                (char.id, scope, uid, self.ctx.clock.now() - COMPLAIN_WINDOW_S))
            return any(ignored_complaint(r["content"] or "") for r in rows)
        except Exception:
            return False

    async def _overlook_cooling(self, char, uid: int) -> bool:
        try:
            gap = float(self._b("overlook_gap_min", 120)) * 60.0
            row = await self.ctx.db.fetchone(
                "SELECT ts FROM decision_log WHERE character_id=? AND user_id=? AND decision='overlook' "
                "ORDER BY id DESC LIMIT 1", (char.id, uid))
            return bool(row) and self.ctx.clock.now() - float(row["ts"]) < gap
        except Exception:
            return True

    async def _overlook_pick(self, char, uid: int, batch: list, appraisal, activity, state, mode: str,
                             in_guild: bool, *, scope: str | None = None, rel=None, keep_ids=()) -> tuple[list, list]:
        """→ (這輪看得到的訊息, 漏看的訊息)。不漏看時回 (batch, [])。
        漏看的要等回覆真的送出後，由 _overlook_sent 記下來（沒送出去 = 當作沒發生）。"""
        batch = list(batch or [])
        if len(batch) < 2 or mode not in MODES or not self._overlook_on():
            return batch, []
        try:
            return await self._overlook_pick_inner(char, uid, batch, appraisal, activity, state, mode, in_guild,
                                                   scope=scope, rel=rel, keep_ids=keep_ids)
        except Exception:
            log.exception("overlook pick failed")
            return batch, []

    async def _overlook_pick_inner(self, char, uid, batch, appraisal, activity, state, mode, in_guild, *,
                                   scope, rel, keep_ids):
        ctx = self.ctx
        last = batch[-1]
        scope = scope or (f"ch:{last.channel_id}" if in_guild else f"dm:{uid}")
        # 整批的安全條件：對方難過、心情很重、在吵架/道歉、在講提醒、在抱怨被忽略 → 這批全部都看
        if appraisal is not None and (float(getattr(appraisal, "distress_level", 0.0) or 0.0) >= 0.5
                                      or getattr(appraisal, "apology", False)
                                      or float(getattr(appraisal, "intensity", 0.0) or 0.0) >= 0.6
                                      or getattr(appraisal, "reply_need", "") == "deep"):
            return batch, []
        if float(getattr(rel, "tension", 0.0) or 0.0) >= 0.35:
            return batch, []
        full = "\n".join(m.content or "" for m in batch)
        if (HEAVY.search(full) or SENSITIVE_RE.search(full) or R.strong_trigger(full) or R.looks_like_request(full)
                or ignored_complaint(full)):
            return batch, []
        cands = candidates(batch, char, in_guild=in_guild, keep_ids=keep_ids)
        if not cands:
            return batch, []
        forced = self._overlook_forced(char.id, uid)
        if not forced:
            if await self._overlook_items(char, scope):      # 上一次漏看的還沒發現：不疊加
                return batch, []
            if await self._overlook_cooling(char, uid):
                return batch, []
        try:
            rate = float(self._b("overlook_rate", DEFAULT_OVERLOOK_RATE))
        except (TypeError, ValueError):
            rate = DEFAULT_OVERLOOK_RATE
        p = overlook_probability(len(batch), rate, state, activity)
        recent_complaint = await self._recent_complaint(char, uid, scope)
        if recent_complaint:
            p *= 0.2                                         # 剛被說「都不理我」：會特別注意
        if not forced and ctx.rng.random() >= p:
            return batch, []
        k = 2 if len(batch) >= 5 and len(cands) >= 2 and ctx.rng.random() < 0.3 else 1
        picked = set(weighted_pick(ctx.rng, cands, k))
        hidden = [m for i, m in enumerate(batch) if i in picked]
        visible = [m for i, m in enumerate(batch) if i not in picked]
        self.__dict__.get("_overlook_force", set()).discard((char.id, int(uid)))
        await self._decision(char, uid, "overlook", mode=mode, n=len(batch), idx=sorted(picked),
                             hidden=[m.discord_id for m in hidden], p=round(p, 3), forced=forced,
                             complained_recently=recent_complaint, activity=getattr(activity, "name", ""))
        return visible, hidden

    # ------------------------------------------------------------------ 發現
    async def _overlook_drop_repeats(self, char, uid: int, scope: str, items: list[dict], batch_text: str,
                                     all_items: list[dict]) -> list[dict]:
        """對方之後又說了一樣的事 → 角色已經看到了，不用再補。回傳還留著的。"""
        since = min(float(i.get("ts") or 0) for i in items)
        rows = []
        try:
            rows = await self.ctx.db.fetchall(
                "SELECT content, discord_msg_id FROM messages WHERE character_id=? AND scope_key=? AND role='user' "
                "AND author_id=? AND created_at>=? ORDER BY id DESC LIMIT 40", (char.id, scope, uid, since))
        except Exception:
            log.debug("overlook repeat lookup failed", exc_info=True)
        keep, gone = [], []
        for i in items:
            later = [r["content"] or "" for r in rows if r["discord_msg_id"] != i.get("id")]
            later += [x for x in (batch_text or "").split("\n") if x.strip()]
            (gone if repeated(i.get("text", ""), later) else keep).append(i)
        if gone:
            ids = {i.get("id") for i in gone}
            await self._overlook_save(char, scope, [i for i in all_items if i.get("id") not in ids])
            await self._decision(char, uid, "overlook_cleared", reason="repeated", ids=sorted(ids, key=str))
        return keep

    async def _overlook_hints(self, char, uid: int, scope: str, batch_text: str, mode: str, *, appraisal=None,
                              activity=None, busy: bool = False) -> list[str]:
        """之前漏看的訊息，這輪發現了 → 一句提示。busy = 這輪已經有別的事要講（提醒、工具、生活行為）。
        對方在抱怨沒被理時，不管忙不忙都會發現。"""
        stash = self.__dict__.setdefault("_overlook_noticing", {})
        stash.pop((char.id, int(uid), scope), None)
        if mode not in MODES or not self._overlook_on():
            return []
        try:
            all_items = await self._overlook_items(char, scope)
            items = [i for i in all_items if int(i.get("uid") or 0) == int(uid)]
            if not items:
                return []
            items = await self._overlook_drop_repeats(char, uid, scope, items, batch_text, all_items)
            if not items:
                return []
            complained = ignored_complaint(batch_text)
            if not complained:
                if float(getattr(appraisal, "distress_level", 0.0) or 0.0) >= 0.5 or busy or act_busy(activity):
                    return []
                turns = max(int(i.get("turns") or 0) for i in items)
                try:
                    base = float(self._b("overlook_notice_rate", 0.5))
                except (TypeError, ValueError):
                    base = 0.5
                if base <= 0:
                    return []
                p = 1.0 if base >= 1 else min(0.95, base + 0.15 * turns)    # 每多一輪更容易發現
                if self.ctx.rng.random() >= p:
                    mine = {i.get("id") for i in items}
                    cur = await self._overlook_load(char, scope)
                    for i in cur:
                        if i.get("id") in mine:
                            i["turns"] = int(i.get("turns") or 0) + 1
                    await self._overlook_save(char, scope, cur)
                    return []
            stash[(char.id, int(uid), scope)] = {"ids": [i.get("id") for i in items], "complained": complained}
            return [notice_hint(items, now=self.ctx.clock.now(), complained=complained)]
        except Exception:
            log.exception("overlook hints failed")
            return []

    # ------------------------------------------------------------------ 送出之後
    async def _overlook_sent(self, char, uid: int, scope: str, hidden: list, sent: list) -> None:
        """回覆真的送出後才記：這輪漏看了哪些、這輪補講了哪些。沒送出去 = 都當作沒發生。"""
        noticing = self.__dict__.setdefault("_overlook_noticing", {}).pop((char.id, int(uid), scope), None)
        if not sent or not (hidden or noticing):
            return
        try:
            items = await self._overlook_load(char, scope)
            if noticing:
                ids = set(noticing.get("ids") or [])
                items = [i for i in items if i.get("id") not in ids]
                await self._decision(char, uid, "overlook_noticed", ids=sorted(ids, key=str),
                                     complained=bool(noticing.get("complained")))
            if hidden:
                now = self.ctx.clock.now()
                have = {i.get("id") for i in items}
                for m in hidden:
                    if m.discord_id in have:
                        continue
                    items.append({"id": m.discord_id, "uid": int(m.author_id), "text": (m.content or "").strip()[:200],
                                  "ts": now, "turns": 0})
            await self._overlook_save(char, scope, items)
        except Exception:
            log.exception("overlook bookkeeping failed")
