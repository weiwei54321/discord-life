"""「有自己的生活」的行為：沒話聊就自然收尾、慢慢說出心事、溫和地關心、看到你跟別的角色聊天會酸一下。

以 mixin 形式給 Pipeline 用。全部只是多給模型一句提示，不多呼叫模型；對方難過、吵架中、在伺服器裡一律不做
（吃醋除外，它只在伺服器）。隨機走 ctx.rng，時間走 ctx.clock。
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from companion.behavior.decide import _EMOTION_KW, _over
from companion.state import news as _news
from companion.state.arcs import templates as _arc_templates
from companion.state.schedule import _tz as _char_tz
from companion.state.relationship import shown_trust
from companion.types import Appraisal, Obj

log = logging.getLogger(__name__)

_Q = re.compile(r"[?？]|嗎|呢$|什麼|怎麼|為什麼|哪|幾點|多少|誰")
_ABOUT_YOU = re.compile(r"你.{0,4}(還好|怎麼了|怎麼啦|有心事|有煩惱|不開心|在想什麼|的事|會不會累|壓力)|(說說|聊聊|講講).{0,3}你")
_GOING_OUT = re.compile(r"出門|出去|下班|放學|回家|要去|上班|上課|出發|騎車")
_LONELY = re.compile(r"只有你(懂|陪|會|可以|願意|在|了)|只剩你|只想(跟|和)你|沒有?什麼?朋友|沒人(可以)?(聊|陪|懂|理)|"
                     r"不想(出門|見人|跟人|去學校|去上班)|不需要(別人|朋友)")
HEAVY = re.compile(r"難過|想哭|哭了|崩潰|好累|壓力|分手|過世|去世|生病|住院|焦慮|害怕|想死|不想活|自殺|自殘|吵架|被罵|失眠")

# ---- 對方在講自己的私事或脆弱的一面（心事互惠用；只看私訊裡對方自己說的話）----
# 以「子句」為單位判斷：問句、以「你」或第三人稱為主語、評論作品的子句都不算；
# 剩下的子句要真的講到自己的難處（壓力、分手、被罵、家裡的事、身體、焦慮、真實的害怕）才算。
_CLAUSE = re.compile(r"([。！!？?\n，,；;～~…]+)")
_LEAD = re.compile(r"^(欸|誒|啊|阿|那|所以|然後|可是|但是|但|而且|話說|對了|嗯|喔|哦|哈+|XD|\s)+")
_YOU_SUBJ = re.compile(r"^(你|妳|您)")
_THIRD_SUBJ = re.compile(r"^(他|她|牠|它|他們|她們|大家|別人|朋友|同學|同事)")
_ASK_END = re.compile(r"(嗎|呢|嘛|麼)$")
_MEDIA = re.compile(r"這部|這集|這首|這本|這款|這場|電影|影集|劇情|動畫|漫畫|小說|遊戲|新番|主角|歌")
# 沿用 HEAVY 的詞，但拿掉太日常的「好累」，另外補上常見說法
_D_HEAVY = re.compile(r"難過|想哭|哭了|哭到|崩潰|分手|離婚|過世|去世|走了|生病|住院|開刀|焦慮|憂鬱|恐慌|害怕|想死|不想活|"
                      r"自殺|自殘|吵架|吵了|被罵|失眠|睡不著|自卑|寂寞|孤單|撐不下去|心很累|好想消失|討厭自己|沒自信|"
                      r"壓力(好|很|超|太|真的|有點|蠻|滿)?(大|重)|壓力山大|心情(很|好|超|有點)?(差|不好|低落|很糟)|"
                      r"身體.{0,3}(不好|不太好|出狀況|出問題|很差)|看醫生|看身心科|吃藥")
_D_SCOLD = re.compile(r"被.{0,6}(罵|兇|唸|念|霸凌|排擠|裁|開除|資遣|fire|甩|劈腿|背叛|騙|拒絕|退學|當掉)")
_D_FAMILY = re.compile(r"(我|我們)?(家|家裡|家人|媽|爸|爸媽|父母|阿嬤|阿公|奶奶|爺爺|外婆|外公|哥|姊|姐|弟|妹|前任|男友|女友|"
                       r"男朋友|女朋友|老公|老婆|另一半).{0,10}(吵|病|住院|離婚|過世|走了|不理|罵|開刀|失業|出事|身體不好|欠債|冷戰)")
_D_FEAR = re.compile(r"(怕|害怕|擔心)(被|會|自己|失去|一個人|沒人|以後|未來|找不到|考不上|畢不了業|做不好|讓.{0,4}失望|"
                     r"被丟下|不見|死)")
_D_SECRET = re.compile(r"沒(有)?跟(別人|任何人|家人|朋友)說|不敢跟.{0,6}說|偷偷跟你說|只跟你說|只敢跟你說|"
                       r"我.{0,3}(有|藏著?).{0,3}(心事|秘密)")


def _clauses(text: str) -> list[tuple[str, str]]:
    """切成（子句, 後面的標點）。"""
    parts = _CLAUSE.split(text or "")
    return [(parts[i].strip(), parts[i + 1] if i + 1 < len(parts) else "") for i in range(0, len(parts), 2)]


def is_self_disclosure(text: str) -> bool:
    """這句是不是對方在講自己的私事或脆弱的一面。保守判斷：寧可漏一點，也不要把閒聊當分享。"""
    media = bool(_MEDIA.search(text or ""))       # 整則在聊作品：情緒詞多半是在講劇情（「這集好虐，我哭了」）
    for c, punct in _clauses(text):
        c = _LEAD.sub("", c)
        if not c:
            continue
        me = "我" in c
        if _YOU_SUBJ.match(c):                                       # 以「你」為主語：在問對方或講對方
            continue
        if _THIRD_SUBJ.match(c) and not me:                           # 講別人的事
            continue
        if ("?" in punct or "？" in punct or _ASK_END.search(c)) and not me:   # 問句
            continue
        if _MEDIA.search(c):                                          # 評論作品
            continue
        if _D_SECRET.search(c) or _D_SCOLD.search(c) or _D_FAMILY.search(c):
            return True
        if (_D_HEAVY.search(c) or _D_FEAR.search(c)) and "笑" not in c and not media:
            return True
    return False


WIND_GAP_S = 3 * 3600.0          # 兩次「我先去忙」至少隔這麼久
WIND_BACK_S = 40 * 60.0          # 說了要走之後，這段時間內對方又傳來 → 要說得通
RUN_GAP_S = 20 * 60.0            # 訊息間隔超過這麼久就不算同一段對話
SECRET_TRY_S = 6 * 3600.0
SECRET_BASE_P = 0.06             # 每輪自己開口說心事的基礎機率
SECRET_NIGHT_MULT = 1.3          # 深夜（22–05 點）比較容易說心裡話；對方已經很依賴時不加
SECRET_GAP_DAYS = 30.0           # 兩段心事之間的基準間隔（config behavior.secret_gap_days 可改）
SECRET_GAP_SPAN = (1.4, 0.9)     # 間隔倍率：關係還淺時 ×1.4（約六週）、很深時 ×0.9（約四週）
ARC_SECRET_DAYS = 30.0           # 劇情弧觸發的心事：弧過完後這麼多天內沒說出口就過期（yaml within_days 可改）
SHARE_RECENT_S = 7 * 86400.0     # 對方這段時間內有分享過自己的私事 → 比較願意回以心事
SHARE_RECENT_MIN = 2             # 這段時間內至少要有幾則分享才算（私訊句子＋標成 private 的記憶合計）
SHARE_LONG_S = 30 * 86400.0      # 說過心事後這段時間對方都沒分享過自己的事 → 不太想再單方面說
RECIP_UP = 1.8
RECIP_DOWN = 0.4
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


def _all_secrets(char) -> list[dict]:
    items = char.get("secrets") or []
    return [_dict(s) for s in items if _dict(s).get("id") and _dict(s).get("text")] if isinstance(items, list) else []


def is_arc_secret(secret: dict) -> bool:
    """跟著劇情弧長出來的心事（有 after_arc 或 after_arc_kind）：不在固定清單裡，也不算「說到第幾段」的進度。"""
    return bool(secret.get("after_arc") or secret.get("after_arc_kind"))


def secrets_of(char) -> list[dict]:
    """目前會說的固定心事（照順序）。retired: true 是改版前的舊段落：不再對任何人新說、也不算進度。
    劇情弧觸發的心事另外由 arc_secrets_of 處理。"""
    return [s for s in _all_secrets(char) if not s.get("retired") and not is_arc_secret(s)]


def arc_secrets_of(char) -> list[dict]:
    """劇情弧觸發的心事（照 yaml 順序）。"""
    return [s for s in _all_secrets(char) if not s.get("retired") and is_arc_secret(s)]


def arc_secret_days(secret: dict) -> float:
    """弧結束後幾天內還會想說（within_days，預設 ARC_SECRET_DAYS）；過了就不提了。"""
    try:
        d = float(secret.get("within_days", ARC_SECRET_DAYS))
    except (TypeError, ValueError):
        d = ARC_SECRET_DAYS
    return max(1.0, d)


def arc_secret_matches(secret: dict, tmpl: dict) -> bool:
    """這個弧（範本）符不符合心事的條件：after_arc 比 id、after_arc_kind 比弧或任一階段的 kinds（可寫清單）。"""
    def _ls(v):
        return [str(x) for x in (v if isinstance(v, (list, tuple)) else [v])] if v else []
    ids, kinds = _ls(secret.get("after_arc")), _ls(secret.get("after_arc_kind"))
    if ids and tmpl["id"] in ids:
        return True
    if kinds:
        have = set(tmpl.get("kinds") or []).union(*(p.get("kinds") or [] for p in tmpl.get("phases") or []))
        return bool(have & set(kinds))
    return False


def arc_windows(rows: list[dict], tmpls: dict, tz) -> list[dict]:
    """story_arcs 的紀錄 → 每次弧「過完之後」的時間窗：[{arc_id, text, start, last_day}]。
    start = 弧最後一天的隔天 0 點（角色時區）；被提早結束的弧以結束那天為最後一天。進行中的弧不算。"""
    out = []
    for r in rows:
        t = tmpls.get(r["arc_id"])
        if not t:
            continue
        day0 = datetime.fromtimestamp(float(r["started_at"]), tz).date()
        last = day0 + timedelta(days=sum(p["days"] for p in t["phases"]) - 1)
        if r.get("ended_at") is not None:
            last = min(last, datetime.fromtimestamp(float(r["ended_at"]), tz).date())
        nxt = last + timedelta(days=1)
        out.append({"arc_id": t["id"], "text": t["text"], "last_day": last,
                    "start": datetime(nxt.year, nxt.month, nxt.day, tzinfo=tz).timestamp()})
    return out


def _replaces(secret: dict) -> list[str]:
    """yaml 的 replaces: <舊id>（或清單）：這段是哪個舊段落的改寫版（例如同一台鋼彈換了來歷）。"""
    r = secret.get("replaces")
    if isinstance(r, (list, tuple)):
        return [str(x) for x in r if x]
    return [str(r)] if r else []


def retired_secrets(char) -> list[dict]:
    """改版前的舊心事段落。已經聽過的人要繼續記得聽過「那個版本」，所以內容保留、只是不再觸發。"""
    return [s for s in _all_secrets(char) if s.get("retired")]


def secret_unlocked(secret: dict, rel) -> bool:
    """門檻用打折後的信任：剛吵完和好、信任還沒恢復時，不會馬上掏心掏肺。"""
    w = _dict(secret.get("when"))
    if shown_trust(rel) < float(w.get("trust", 0)) or rel.familiarity < float(w.get("familiarity", 0)):
        return False
    order = ("stranger", "acquaintance", "close")
    need = str(w.get("stage") or "stranger")
    return need not in order or (rel.stage in order and order.index(rel.stage) >= order.index(need))


def secret_gap_s(rel, base_days: float = SECRET_GAP_DAYS) -> float:
    """說完一段心事後，至少隔多久（秒）才會說下一段。人不會連著幾天把心底的事倒完：
    關係越深（打折後的信任＋熟悉度）間隔越短，但最短也有基準的 0.9 倍（基準 30 天 → 約 4～6 週）。"""
    depth = _clamp01(((shown_trust(rel) + float(rel.familiarity)) / 2.0 - 30.0) / 60.0)
    hi, lo = SECRET_GAP_SPAN
    return max(0.0, float(base_days)) * (hi + (lo - hi) * depth) * 86400.0


def _clamp01(x: float) -> float:
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def reciprocity_mult(recent_share: bool, one_sided: bool) -> float:
    """心事互惠：對方最近也有跟你分享私事 → 比較願意說；一直只有你在說、對方從不分享 → 比較不想說。"""
    if recent_share:
        return RECIP_UP
    return RECIP_DOWN if one_sided else 1.0


def secret_chance(hour: int, *, deep: bool, lean: bool, reciprocity: float = 1.0) -> float:
    """這輪自己開口說心事的機率。深夜加一點（對方已經很依賴時不加），對方想深聊時加，再乘上互惠倍率。"""
    night = SECRET_NIGHT_MULT if (hour >= 22 or hour < 5) and not lean else 1.0
    return SECRET_BASE_P * night * (2.5 if deep else 1.0) * reciprocity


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
            return not self._flag("secrets_enabled") or (
                all(s["told_at"] for s in await self.secret_progress(char, uid, rel))
                and not await self.open_arc_secrets(char, uid, rel))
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
    def _lifepath_line(self, char) -> str:
        """人生近況（年紀、年級、生日、人生階段與最近一步），一兩句、≤60 token；見 state/lifepath.py。"""
        try:
            from companion.state import lifepath as _lifepath
            return _lifepath.line_for(self.ctx, char)
        except Exception:
            log.debug("lifepath line failed", exc_info=True)
            return ""

    def _news_line(self, char) -> str:
        """生活描述的「近況」那一段：人生近況（lifepath）＋今天滑手機看到的一則輕鬆新聞（不是每天都有）。"""
        return "\n".join(x for x in (self._lifepath_line(char), self._news_only_line(char)) if x)

    def _news_only_line(self, char) -> str:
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
        # 只列目前的段落（進度、下一段、說完了沒都看這個）；舊版 retired 段落與清單裡找不到的舊 id 一律不算。
        # 聽過舊版的人，改寫自那段的新版（replaces: <舊id>）永久跳過：同一件事不能換個來歷再講一次
        return [{**s, "told_at": told.get(str(s["id"])), "unlocked": secret_unlocked(s, rel)} for s in secrets_of(char)
                if not any(told.get(r) for r in _replaces(s))]

    async def open_arc_secrets(self, char, uid: int, rel, *, include_told: bool = False) -> list[dict]:
        """劇情弧觸發、現在「還在時機內」的心事：[{...secret, arc_text, opens_at, expires_at, unlocked, told_at}]，
        快過期的在前。只看 story_arcs 已存的紀錄（角色時區），不擲骰，所以同一個時間點結果一定相同。
        - 條件：after_arc（弧 id）或 after_arc_kind（弧的 kinds），可以是清單。
        - 時機：弧過完的隔天起 within_days 天內（預設 30）；過了就不提，下次又經歷同一類弧才會再有機會。
        - 每段對每個人只說一次；不受「固定心事說完就結束」限制。
        include_told=True：也回傳說過的（給提示詞記得內容用，不看時機）。"""
        specs = arc_secrets_of(char)
        if not specs:
            return []
        told = _dict((await self._kv_json(f"secret:{char.id}:{uid}")).get("told"))
        if include_told:
            return [{**s, "told_at": told.get(str(s["id"])), "unlocked": True} for s in specs if told.get(str(s["id"]))]
        now = self.ctx.clock.now()
        tmpls = {t["id"]: t for t in _arc_templates(char)}
        if not tmpls:
            return []
        span = max(arc_secret_days(s) for s in specs) + max(sum(p["days"] for p in t["phases"]) for t in tmpls.values())
        try:
            rows = await self.ctx.db.fetchall(
                "SELECT arc_id, started_at, ended_at FROM story_arcs WHERE character_id=? AND started_at>=? "
                "AND started_at<=? ORDER BY started_at", (char.id, now - (span + 2) * 86400.0, now))
        except Exception:
            log.debug("arc secret rows failed", exc_info=True)
            return []
        wins = arc_windows(rows or [], tmpls, _char_tz(char))
        out = []
        for s in specs:
            if told.get(str(s["id"])) or any(told.get(r) for r in _replaces(s)):
                continue
            days = arc_secret_days(s)
            hit = [w for w in wins if arc_secret_matches(s, tmpls[w["arc_id"]]) and w["start"] <= now < w["start"] + days * 86400.0]
            if not hit:
                continue
            w = hit[-1]                                    # 同類的弧經歷了好幾次：以最近一次為準
            out.append({**s, "told_at": None, "unlocked": secret_unlocked(s, rel), "arc_text": w["text"],
                        "opens_at": w["start"], "expires_at": w["start"] + days * 86400.0})
        out.sort(key=lambda x: x["expires_at"])
        return out

    async def told_retired_secrets(self, char, uid: int) -> list[dict]:
        """對方聽過的舊版心事段落（改版前說的）：提示詞要記得當初說的是舊內容，但不再新觸發。"""
        told = _dict((await self._kv_json(f"secret:{char.id}:{uid}")).get("told"))
        return [s for s in retired_secrets(char) if told.get(str(s["id"]))]

    async def _secret_context(self, char, uid: int, rel) -> str:
        """給提示詞：說過的心事（要記得），以及下一段還不想說的（只給表面，內容不給模型）。"""
        if not self._flag("secrets_enabled"):
            return ""
        try:
            items = await self.secret_progress(char, uid, rel)
        except Exception:
            log.debug("secret context failed", exc_info=True)
            return ""
        try:
            old = await self.told_retired_secrets(char, uid)
        except Exception:
            old = []
        try:
            arc_told = await self.open_arc_secrets(char, uid, rel, include_told=True)
            arc_open = await self.open_arc_secrets(char, uid, rel)
        except Exception:
            log.debug("arc secret context failed", exc_info=True)
            arc_told, arc_open = [], []
        out = [f"你跟對方說過這件心事：{s['text']}" for s in old + [s for s in items if s["told_at"]]]
        out += [f"你跟對方說過這件心事（某次經歷之後才有的想法）：「{s['text']}」" for s in arc_told]
        nxt = next((s for s in items if not s["told_at"]), None)
        fresh = next((s for s in arc_open if s["unlocked"]), None)
        if (nxt is None or not nxt["unlocked"]) and fresh and fresh.get("surface"):   # 跟 _secret_turn 選的同一段
            out.append(f"前陣子「{fresh['arc_text']}」之後，你心裡有件事還沒跟對方說（{fresh['surface']}）。"
                       "沒問到就不用提；問到了就輕輕帶過，不要自己編內容。")
        elif nxt and nxt.get("surface"):
            out.append(f"你心裡有件事還沒跟對方說（{nxt['surface']}）。沒問到就不用提；"
                       "問到了就輕輕帶過、說之後再講，不要自己編內容。")
        return "\n".join(out)

    async def _secret_turn(self, char, uid, rel, state, activity, appraisal, text, *, scope, now_local, turns, force):
        if not self._flag("secrets_enabled"):
            return "", {}
        items = await self.secret_progress(char, uid, rel)
        nxt = next((s for s in items if not s["told_at"]), None)
        # 固定清單是關係慢慢變深的主線，下一段夠熟了就先說它；固定的說完了（或下一段還不夠熟）時，
        # 才輪到劇情弧觸發、還在時機內的心事。弧的心事有時效，輪不到就過期，跟真人一樣時機過了就不提。
        # 開發者強制觸發：有時機內的弧心事就先說它（不然很難測到）。
        try:
            arc_open = await self.open_arc_secrets(char, uid, rel)
        except Exception:
            log.debug("arc secrets failed", exc_info=True)
            arc_open = []
        fresh = next((s for s in arc_open if s["unlocked"] or force), None)
        if force:
            pick = fresh or nxt
        else:
            pick = nxt if nxt is not None and nxt["unlocked"] else fresh
        if pick is None:
            return "", {}
        now, st = self.ctx.clock.now(), await self._kv_json(f"secret:{char.id}:{uid}")
        asked = bool(_ABOUT_YOU.search(text))
        if not force:
            # 間隔也要算舊版（retired）段落：昨天剛聽完舊版，今天不該接著聽下一段
            told_all = _dict(st.get("told"))
            ids = {str(s["id"]) for s in _all_secrets(char)}
            last = 0.0
            for k, v in told_all.items():
                try:
                    if str(k) in ids:
                        last = max(last, float(v))
                except (TypeError, ValueError):
                    continue
            if last and now - last < secret_gap_s(rel, float(self._b("secret_gap_days", SECRET_GAP_DAYS))):
                return "", {}
            if now - float(st.get("try") or 0) < SECRET_TRY_S and not asked:
                return "", {}
            if turns < 6 or (appraisal.reply_need == "short" and not asked):
                return "", {}
            told_n = sum(1 for k in told_all if str(k) in ids)     # 互惠看「單方面說了幾段」：弧觸發的也算
            lean = (now_local.hour >= 22 or now_local.hour < 5) and await self._is_lean(char, uid)
            recip = reciprocity_mult(*await self._user_shared(char, uid, told_n))
            p = secret_chance(now_local.hour, deep=appraisal.reply_need == "deep", lean=lean, reciprocity=recip)
            if self.ctx.rng.random() >= (0.7 if asked else p):     # 對方直接問起：照舊比較願意說
                return "", {}
        if pick is fresh:
            lead = (f"前陣子「{pick['arc_text']}」那段過去之後，你心裡多了一件事，大概像這樣：「{pick['text']}」\n"
                    "這是那段日子之後才有的想法（不用照抄這句，對方可能也不知道你經歷了那段，可以順便帶一下）。")
        else:
            lead = f"你心裡一直有件事：{pick['text']}\n"
        return (lead + "你現在夠信任對方了。先好好回應對方說的，如果接得上，"
                "就用自己的話說出其中一點點，兩三句就好，可以有點猶豫，不用一次講完，也不要求對方安慰。"
                "真的接不上就別硬說。"), {"id": str(pick["id"]), "keys": pick.get("keys") or [], "plan": "normal"}

    async def _user_shared(self, char, uid: int, told_n: int) -> tuple[bool, bool]:
        """→（對方最近 7 天有沒有分享自己的私事, 是不是一直只有角色單方面在說）。
        訊號：記憶抽取標成 private 的使用者記憶（不含角色自己的 self），以及私訊裡對方自己講私事的句子
        （見 is_self_disclosure）。最近 7 天要合計至少 SHARE_RECENT_MIN 則才算；30 天內有任何一則就不算單方面。"""
        now = self.ctx.clock.now()

        async def hits(t0: float, need: int) -> bool:
            n = 0
            try:
                r = await self.ctx.db.fetchall(
                    "SELECT id FROM memories WHERE character_id=? AND subject_user_id=? AND sensitivity='private' "
                    "AND COALESCE(category,'')!='self' AND created_at>=? LIMIT ?", (char.id, uid, t0, need))
                n += len(r or [])
            except Exception:
                log.debug("share check (memories) failed", exc_info=True)
            if n >= need:
                return True
            try:
                rows = await self.ctx.db.fetchall(
                    "SELECT content FROM messages WHERE character_id=? AND scope_key=? AND role='user' AND created_at>=? "
                    "ORDER BY id DESC LIMIT 400", (char.id, f"dm:{uid}", t0))
            except Exception:
                return False
            for r in rows:
                if is_self_disclosure(r.get("content") or ""):
                    n += 1
                    if n >= need:
                        return True
            return False

        if await hits(now - SHARE_RECENT_S, SHARE_RECENT_MIN):
            return True, False
        return False, told_n >= 1 and not await hits(now - SHARE_LONG_S, 1)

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
