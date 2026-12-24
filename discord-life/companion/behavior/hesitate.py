"""猶豫的打字、收回訊息、錯字的改法（不多呼叫模型）。

- 幽靈輸入：已經決定不用文字回（appraisal = none / react）時，偶爾「正在輸入…」幾秒後停掉，什麼都沒傳。
- 打到一半停下來：回覆途中打字、停好幾秒、再繼續打，才送出那個氣泡。
- 幽靈輸入只在私訊、熟悉度夠（behavior.hesitate_min_familiarity）時才會。
- 害羞收回：剛說出心裡話（想你、其實我…）幾秒內收回，改傳「沒事」「當我沒說」。只在私訊、有點熟但還不是很熟、
  個性偏害羞的角色。收回的那則在 messages 標上 deleted_at，之後的歷史裡角色看到「（你傳了又收回：…）」。
- 錯字的改法隨熟悉度變隨興：直接改字 / 收回重傳 / 補一則「*正確字」/ 很熟又無傷大雅就不改（見 typing.py）。

機率 = config 基礎值 × 角色個性（害羞、慢熱、焦慮型依附）× 當下狀態（焦慮、疲累）× 這一刻有多重（感動、尷尬、告白）。
對方難過（distress_level >= 0.5）時全部關掉，錯字一律直接改。沒有 rel（例如提醒）時完全照舊。
以 mixin 形式給 Pipeline 用；隨機一律走 ctx.rng，時間一律走 ctx.clock；全部盡力而為，出錯就退回原本的做法。
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field

from companion.behavior.postprocess import is_protected
from companion.behavior.rhythm import bounded_lognormal, tailed_delay
from companion.behavior.typing import (TYPO_STYLES, choose_typo_fix, star_fix, typo_fix_weights,
                                       typo_harmless)
from companion.types import Obj

log = logging.getLogger(__name__)

DEFAULT_HESITATE_RATE = 0.08     # behavior.hesitate_rate
DEFAULT_UNSEND_RATE = 0.06       # behavior.unsend_rate
DEFAULT_UNSEND_GAP_H = 12.0      # behavior.unsend_gap_h
DEFAULT_MIN_FAMILIARITY = 30.0   # behavior.hesitate_min_familiarity：幽靈輸入、害羞收回只對夠熟的人（跟陌生人做這些很怪）
DISTRESS_OFF = 0.5               # 對方難過到這個程度：所有「沒那麼貼心」的行為都關掉
GHOST_CAP, PAUSE_CAP, UNSEND_CAP = 0.4, 0.3, 0.35
PAUSE_SCALE = 0.6                # 打到一半停下來會拖慢回覆，比幽靈輸入再少一點
UNSEND_MIN_SHY = 0.3             # 個性夠害羞才會收回
UNSEND_MAX_FAMILIARITY = 75.0    # 已經很熟就不會害羞到收回
# Discord 的「正在輸入」最後一次觸發後約 10 秒才消失：停頓要夠長，對方才看得到「停下來了」
# 以前是 U(10, 22)，兩端是硬牆；現在是對數常態（中位數 16 秒），約 8 成落在 10–22 秒，
# 偶爾短一點（最短 6 秒）或拖久一點（最長 45 秒），範圍外重抽、不截斷
PAUSE_RANGE = (10.0, 22.0)
PAUSE_DIST = (16.0, 0.24, 6.0, 45.0)   # (中位數, 對數 σ, 重抽下限, 重抽上限)
GHOST_READ = (1.5, 5.0)          # 先看完訊息
GHOST_TYPE = (2.5, 6.0)          # 打了幾秒又停掉
UNSEND_AFTER = (2.0, 6.0)        # 送出後幾秒內收回
FIX_AFTER = (1.0, 3.0)           # 錯字送出後幾秒發現



def pause_seconds(rng) -> float:
    """打到一半停下來的秒數：長尾、沒有硬牆，中位數維持在原本 10–22 秒的中間。"""
    med, sig, lo, hi = PAUSE_DIST
    return bounded_lognormal(rng, med, sig, lo, hi, tries=50)


DEFAULT_UNSEND_PHRASES = ("沒事", "沒事沒事", "打錯了", "當我沒說", "欸沒事", "剛剛那個不算", "…沒事啦")
RETRACT_PREFIX = "（你傳了又收回："
RETRACT_HINT = ("對話裡「（你傳了又收回：…）」是你自己剛傳出去又馬上收回的話，對方不一定有看到。不用主動解釋；"
                "被問到就害羞地帶過或承認都可以。回覆裡不要用這種括號寫法。")

# 心裡話：說出口會害羞、想收回的那種
FEEL_RE = re.compile(
    r"想你了|好想你|有點想你|想你[喔啦欸耶呢～~。!！…]|想你$|想見你|想抱(?:你|一下)|抱抱|其實我|老實說我|說真的我|"
    r"喜歡你|好喜歡(?:你|跟你|和你|聽你|看你)|愛你|在意你|在乎你|捨不得你|心動|有你真好|謝謝你一直|你對我(?:來說)?很重要|"
    r"只想跟你|想跟你待|陪我一下|好寂寞")
# 這一刻很重：感動、尷尬、告白、道歉
_MOMENT_RE = re.compile(
    r"謝謝你|有你真好|好感動|感動|想你|喜歡你|愛你|在乎你|在意你|陪我|抱抱|對不起|抱歉|其實我|老實說|說真的|秘密|"
    r"不知道該不該說|會不會討厭|討厭我|我是不是|是不是我|好丟臉|尷尬|告白|在一起|心動|你對我")
_MOMENT_EMO = ("touch", "grat", "love", "shy", "embarrass", "awkward", "感動", "感謝", "感激", "害羞", "尷尬",
               "不好意思", "告白", "曖昧", "心動", "愧疚", "抱歉")
_SHY_RE = re.compile(r"害羞|慢熱|內向|怕生|胡思亂想|不好意思|容易緊張|講話會卡|不知道怎麼回|彆扭|口是心非|嘴硬")
_BOLD_RE = re.compile(r"直爽|外向|活潑|話多|大方|不太會藏|帶氣氛|講話(?:很)?直")
_QUESTION_RE = re.compile(r"[?？]|[嗎呢][～~。!！…\s]*$|什麼|怎麼|為什麼|哪裡|幾點|要不要|好不好|可不可以|能不能")


# ---------------------------------------------------------------- 小工具
def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _dict(o) -> dict:
    return o.raw() if isinstance(o, Obj) else o if isinstance(o, dict) else {}


def _num(v, default: float) -> float:
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def _attr(state, key: str, default: float) -> float:
    try:
        return float(getattr(state, key))
    except (AttributeError, TypeError, ValueError):
        return default


def _over(x: float, th: float) -> float:
    return _clamp((x - th) / (1.0 - th))


def feels(text: str) -> bool:
    """這個氣泡是不是在說心裡話（危機資源/誠實回答等受保護內容不算）。"""
    return bool(text and FEEL_RE.search(text) and not is_protected(text))


def is_question(text: str) -> bool:
    return bool(text and _QUESTION_RE.search(text.strip()))


def retracted_text(content: str) -> str:
    return f"{RETRACT_PREFIX}{content or ''}）"


def retract_hints(history: list[dict]) -> list[str]:
    """歷史裡有角色自己收回的話 → 一句提示（沒有就空）。"""
    for h in history or []:
        if h.get("role") == "assistant" and str(h.get("content") or "").startswith(RETRACT_PREFIX):
            return [RETRACT_HINT]
    return []


async def retracted_view(db, rows: list[dict]) -> list[dict]:
    """歷史列裡角色自己收回的氣泡 → 內容換成「（你傳了又收回：…）」。查不到就原樣回傳。"""
    ids = [r["id"] for r in rows if r.get("role") == "assistant" and r.get("id") is not None]
    if not ids:
        return rows
    try:
        got = await db.fetchall(
            f"SELECT id FROM messages WHERE id IN ({','.join('?' * len(ids))}) AND deleted_at IS NOT NULL", ids)
    except Exception:
        log.debug("retracted lookup failed", exc_info=True)
        return rows
    gone = {g["id"] for g in got}
    if not gone:
        return rows
    return [dict(r, content=retracted_text(r.get("content") or ""), retracted=True) if r.get("id") in gone else r
            for r in rows]


# ---------------------------------------------------------------- 機率（純函式）
def shyness(char) -> float:
    """個性上有多容易猶豫、害羞（0..1）。角色 yaml 的 texting_habits.hesitate 有填就直接用。"""
    own = _dict(char.get("texting_habits") if char is not None else None).get("hesitate")
    if own is not None:
        return _clamp(_num(own, 0.15))
    t = _dict(char.get("temperament") if char is not None else None)
    s = _num(t.get("shyness"), 0.15)
    text = str((char.get("personality") if char is not None else "") or "")
    s += 0.15 * min(2, len(set(_SHY_RE.findall(text))))
    s -= 0.1 * min(2, len(set(_BOLD_RE.findall(text))))
    if t.get("attachment") == "anxious":
        s += 0.1
    s += 0.3 * max(0.0, _num(t.get("insecurity"), 0.15) - 0.15)
    s += 0.3 * max(0.0, 0.5 - _num(t.get("sociability"), 0.5))
    return _clamp(s)


def state_factor(state) -> float:
    """當下狀態的倍率（1 = 平常）：焦慮、害羞、沒安全感、很睏、很累都會更猶豫。"""
    return (1.0 + 1.0 * _over(_attr(state, "anxiety", 0.1), 0.3) + 0.6 * _over(_attr(state, "shy", 0.15), 0.3)
            + 0.5 * _over(_attr(state, "insecure", 0.15), 0.3) + 0.6 * _over(_attr(state, "sleepiness", 0.2), 0.5)
            + 0.5 * _clamp((0.35 - _attr(state, "energy", 0.7)) / 0.35))


def moment_weight(appraisal, batch_text: str = "") -> float:
    """對方這句話有多「重」（0..1）：感動、尷尬、告白、道歉、很強烈的情緒。"""
    w = 0.0
    if batch_text and _MOMENT_RE.search(batch_text):
        w += 0.45
    if appraisal is not None:
        emo = str(getattr(appraisal, "user_emotion", "") or "").lower()
        if any(k in emo for k in _MOMENT_EMO):
            w += 0.3
        w += 0.35 * _clamp(_num(getattr(appraisal, "intensity", 0.0), 0.0))
        if _num(getattr(appraisal, "affection_delta", 0.0), 0.0) >= 1.0:
            w += 0.2
    return _clamp(w)


def _base(rate: float, shy: float, st: float, weight: float) -> float:
    return max(0.0, rate) * (0.4 + 1.6 * _clamp(shy)) * max(0.0, st) * (1.0 + 1.5 * _clamp(weight))


def ghost_probability(rate: float, shy: float, st: float, weight: float, in_guild: bool) -> float:
    """幽靈輸入只在私訊：群組裡打了又不傳，大家只會覺得怪。"""
    if in_guild:
        return 0.0
    return min(GHOST_CAP, _base(rate, shy, st, weight))


def pause_probability(rate: float, shy: float, st: float, weight: float, in_guild: bool) -> float:
    return min(PAUSE_CAP, PAUSE_SCALE * _base(rate, shy, st, weight) * (0.5 if in_guild else 1.0))


def unsend_probability(rate: float, shy: float, st: float, familiarity: float, stage: str) -> float:
    """害羞收回：個性夠害羞、還不是很熟才會；越不熟越容易。"""
    if rate <= 0 or shy < UNSEND_MIN_SHY or stage == "close" or familiarity >= UNSEND_MAX_FAMILIARITY:
        return 0.0
    far = 1.0 - _clamp(familiarity / UNSEND_MAX_FAMILIARITY)
    return min(UNSEND_CAP, rate * (shy / 0.5) * min(2.0, max(1.0, st)) * (0.3 + 0.7 * far))


@dataclass
class HesitatePlan:
    """一次 _send_bubbles 的猶豫計畫。預設值 = 完全照舊（錯字直接改）。"""
    pause_at: int | None = None      # 在第幾個氣泡打到一半停下來
    pause_s: float = 0.0
    pause_frac: float = 0.4          # 停下來之前先打了多少
    unsend_at: int | None = None     # 第幾個氣泡送出後害羞收回
    familiarity: float | None = None  # None = 錯字一律直接改
    casual: float = 1.0
    can_delete: bool = False
    force_fix: str = ""              # 開發者指定的錯字改法（下一次錯字時用）
    probs: dict = field(default_factory=dict)


def plan_hesitation(bubbles: list[str], *, shy: float, st: float, weight: float, familiarity: float, stage: str,
                    distress: float, in_guild: bool, can_delete: bool, rate: float, unsend_rate: float,
                    unsend_ready: bool, rng, force: str = "", min_familiarity: float = 0.0) -> HesitatePlan:
    """→ HesitatePlan。只在條件成立時才抽亂數（盡量不打亂其他行為的亂數序列）。"""
    plan = HesitatePlan(familiarity=familiarity, can_delete=can_delete)
    if not bubbles:
        return plan
    if distress >= DISTRESS_OFF:          # 對方難過：不停頓、不收回、錯字直接改
        plan.familiarity = None
        return plan
    feel_idx = [i for i, b in enumerate(bubbles) if feels(b)]
    p = pause_probability(rate, shy, st, max(weight, 0.6 if feel_idx else 0.0), in_guild)
    plan.probs["pause"] = round(p, 4)
    if force == "pause" or (p > 0 and rng.random() < p):
        plan.pause_at = feel_idx[0] if feel_idx else 0
        plan.pause_s = pause_seconds(rng)
        plan.pause_frac = rng.uniform(0.25, 0.6)
    if in_guild or not can_delete:
        return plan
    if force == "unsend":                  # 開發者觸發：跳過個性/熟悉度/冷卻，安全條件照舊
        plan.unsend_at = feel_idx[-1] if feel_idx else len(bubbles) - 1
    elif feel_idx and unsend_ready and familiarity >= min_familiarity:   # 還不夠熟：不會演這種害羞
        pu = unsend_probability(unsend_rate, shy, st, familiarity, stage)
        plan.probs["unsend"] = round(pu, 4)
        if pu > 0 and rng.random() < pu:
            plan.unsend_at = feel_idx[-1]  # 只收最後一則心裡話：後面不會再冒出一樣的話
    return plan


def unsend_phrase(char, rng) -> str:
    phrases = _dict(char.get("texting_habits") if char is not None else None).get("unsend_phrases") or []
    if isinstance(phrases, str):
        phrases = [phrases]
    phrases = [str(x) for x in phrases if str(x).strip()] or list(DEFAULT_UNSEND_PHRASES)
    return str(rng.choice(phrases))


@dataclass
class Delivery:
    """_deliver_bubble 的結果。rows 依序寫進 messages：(內容, discord 訊息 id, 是否已收回)。"""
    rows: list[tuple[str, int, bool]] = field(default_factory=list)
    said: list[str] = field(default_factory=list)   # 加進 _send_bubbles 回傳的 sent（收回的那則不算，換成替代的話）
    interrupted: bool = False                        # 停頓時對方又傳了訊息 → 呼叫端記 send_aborted 並停止


# ---------------------------------------------------------------- mixin
class HesitateMixin:
    def _hes_num(self, key: str, default: float) -> float:
        try:
            return float(self._b(key, default))
        except (TypeError, ValueError):
            return default

    def force_hesitate(self, char_id: str, uid: int, kind: str) -> None:
        """開發者指令：下一次有機會時一定觸發（ghost / pause / unsend / edit / resend / star / leave）。
        跳過機率與冷卻；安全條件（對方難過、只在私訊收回、sender 要能刪訊息）照舊。"""
        self.__dict__.setdefault("_hes_force", {})[(char_id, int(uid))] = kind

    def _peek_force(self, char_id: str, uid: int, kinds: tuple[str, ...]) -> str:
        k = self.__dict__.get("_hes_force", {}).get((char_id, int(uid)), "")
        return k if k in kinds else ""

    def _take_force(self, char_id: str, uid: int, kinds: tuple[str, ...]) -> str:
        """真的做了才清掉（安全條件擋下來時留到下一次）。"""
        k = self._peek_force(char_id, uid, kinds)
        if k:
            self.__dict__.get("_hes_force", {}).pop((char_id, int(uid)), None)
        return k

    async def _hes_wait(self, seconds: float, sender) -> bool:
        """不顯示輸入中、靜靜等 seconds 秒。對方這時候又傳了訊息 → True。"""
        clock = self.ctx.clock
        end = clock.now() + max(0.0, seconds)
        while True:
            if sender.interrupted():
                return True
            left = end - clock.now()
            if left <= 0:
                return False
            await clock.sleep(min(left, 2.0))

    async def _unsend_ready(self, char, uid: int) -> bool:
        try:
            raw = await self._kv_get(f"unsend:{char.id}:{uid}")
            gap = self._hes_num("unsend_gap_h", DEFAULT_UNSEND_GAP_H) * 3600.0
            return not raw or self.ctx.clock.now() - float(raw) >= gap
        except Exception:
            return False

    async def _mark_retracted(self, row_id) -> None:
        """角色自己收回的氣泡：messages 標上 deleted_at（內容保留，歷史裡顯示成「你傳了又收回」）。"""
        if not row_id:
            return
        try:
            await self.ctx.db.execute("UPDATE messages SET deleted_at=? WHERE id=?", (self.ctx.clock.now(), row_id))
        except Exception:
            log.debug("mark retracted failed", exc_info=True)

    # ------------------------------------------------------------------ 幽靈輸入（none / react 路徑）
    async def _ghost_typing(self, char, uid: int, rel, state, activity, appraisal, batch_text: str, sender, *,
                            in_guild: bool, mode: str) -> bool:
        """已經決定不用文字回時，偶爾打了幾秒字又停掉、什麼都沒傳。回傳有沒有做。"""
        ctx = self.ctx
        try:
            if mode == "chime" or appraisal is None or getattr(appraisal, "reply_need", "") not in ("none", "react"):
                return False
            forced = self._peek_force(char.id, uid, ("ghost",))
            rate = self._hes_num("hesitate_rate", DEFAULT_HESITATE_RATE)
            if rate <= 0 and not forced:
                return False
            if _num(getattr(appraisal, "distress_level", 0.0), 0.0) >= DISTRESS_OFF:
                return False
            if in_guild:                                 # 只在私訊（開發者觸發也一樣，留到下一次）
                return False
            if is_question(batch_text):                  # 對方在問東西：要嘛回、要嘛不回，別吊人胃口
                return False
            fam = _num(getattr(rel, "familiarity", 0.0), 0.0) if rel is not None else 0.0
            if not forced and fam < self._hes_num("hesitate_min_familiarity", DEFAULT_MIN_FAMILIARITY):
                return False                             # 還不熟：不會打了又不傳
            if activity is not None and (getattr(activity, "name", "") == "sleep"
                                         or _num(getattr(activity, "availability", 1.0), 1.0) < 0.3):
                return False
            if (getattr(appraisal, "reply_need", "") == "react" and mode == "normal" and activity is not None
                    and getattr(activity, "name", "") != "free"):
                # 忙碌中按表情會照 availability 延後（_react_when_available）：先「正在輸入」幾秒、
                # 過了十幾分鐘才按表情很不自然，這種時候就不做幽靈輸入
                return False
            if sender.interrupted():
                return False
            p = ghost_probability(rate, shyness(char), state_factor(state), moment_weight(appraisal, batch_text),
                                  in_guild)
            if not forced and (p <= 0 or ctx.rng.random() >= p):
                return False
            if await self._hes_wait(ctx.rng.uniform(*GHOST_READ), sender):
                return False
            self._take_force(char.id, uid, ("ghost",))
            secs = ctx.rng.uniform(*GHOST_TYPE)
            await asyncio.gather(sender.show_typing(secs), ctx.clock.sleep(secs))
            await self._decision(char, uid, "ghost_typing", seconds=round(secs, 1), p=round(p, 4),
                                 need=appraisal.reply_need, forced=bool(forced))
            return True
        except Exception:
            log.debug("ghost typing failed", exc_info=True)
            return False

    # ------------------------------------------------------------------ 每次送出前的計畫
    async def _hesitate_plan(self, char, bubbles: list[str], sender, state, rel, appraisal, batch_text: str, *,
                             guild_id, user_id: int) -> HesitatePlan:
        if rel is None or not bubbles:
            return HesitatePlan()             # 提醒等沒有關係資料的路徑：完全照舊
        try:
            in_guild = guild_id is not None
            can_delete = callable(getattr(sender, "delete", None))
            distress = _num(getattr(appraisal, "distress_level", 0.0), 0.0) if appraisal is not None else 0.0
            force = self._peek_force(char.id, user_id, ("pause", "unsend")) if distress < DISTRESS_OFF else ""
            if force == "unsend" and (in_guild or not can_delete):
                force = ""                    # 收回只在私訊：留到下一次
            elif force == "pause":
                self._take_force(char.id, user_id, ("pause",))
            ready = (not in_guild and can_delete and any(feels(b) for b in bubbles)
                     and await self._unsend_ready(char, user_id))
            plan = plan_hesitation(
                bubbles, shy=shyness(char), st=state_factor(state), weight=moment_weight(appraisal, batch_text),
                familiarity=_num(getattr(rel, "familiarity", 0.0), 0.0), stage=str(getattr(rel, "stage", "") or ""),
                distress=distress, in_guild=in_guild, can_delete=can_delete,
                rate=self._hes_num("hesitate_rate", DEFAULT_HESITATE_RATE),
                unsend_rate=self._hes_num("unsend_rate", DEFAULT_UNSEND_RATE), unsend_ready=ready, rng=self.ctx.rng,
                force=force, min_familiarity=self._hes_num("hesitate_min_familiarity", DEFAULT_MIN_FAMILIARITY))
            plan.casual = self._hes_num("typo_fix_casual", 1.0)
            if plan.familiarity is not None:
                plan.force_fix = self._peek_force(char.id, user_id, TYPO_STYLES)
            return plan
        except Exception:
            log.debug("hesitate plan failed", exc_info=True)
            return HesitatePlan()

    def _typo_style(self, char, user_id: int, plan: HesitatePlan, wrong: str, right: str) -> str:
        if plan is None or plan.familiarity is None:
            return "edit"
        if plan.force_fix:
            style = plan.force_fix
            plan.force_fix = ""
            self._take_force(char.id, user_id, (style,))
            return "edit" if style == "resend" and not plan.can_delete else style
        w = typo_fix_weights(plan.familiarity, harmless=typo_harmless(wrong, right), can_delete=plan.can_delete,
                             casual=plan.casual)
        return choose_typo_fix(w, self.ctx.rng)

    # ------------------------------------------------------------------ 送出一個氣泡
    async def _deliver_bubble(self, char, b: str, sender, *, d: float, typo, reply_to, plan: HesitatePlan | None,
                              index: int, user_id: int) -> Delivery:
        """打字（可能打到一半停下來）→ 送出（錯字依熟悉度改）→ 可能害羞收回。不寫 messages，交給呼叫端。"""
        ctx, rng = self.ctx, self.ctx.rng
        plan = plan or HesitatePlan()
        out = Delivery()
        # 1) 打字；可能打到一半停下來（停的時候不顯示輸入中）
        if plan.pause_at == index and plan.pause_s > 0:
            first = max(1.2, d * plan.pause_frac)
            await asyncio.gather(sender.show_typing(first), ctx.clock.sleep(first))
            await self._decision(char, user_id, "hesitate_pause", at=index, seconds=round(plan.pause_s, 1),
                                 p=plan.probs.get("pause"))
            if await self._hes_wait(plan.pause_s, sender):
                out.interrupted = True
                return out
            rest = max(0.8, d - first + 1.0)
            await asyncio.gather(sender.show_typing(rest), ctx.clock.sleep(rest))
        else:
            await asyncio.gather(sender.show_typing(d), ctx.clock.sleep(d))
        shy_unsend = plan.unsend_at == index and plan.can_delete
        # 2) 送出；有錯字就依熟悉度決定怎麼改（要收回的那則就不管錯字了）
        if typo and not shy_unsend:
            wrong, right = typo
            style = self._typo_style(char, user_id, plan, wrong, right)
            mid = await sender.send(wrong, reply_to=reply_to)
            if style != "leave":
                await ctx.clock.sleep(tailed_delay(rng, *FIX_AFTER))   # 有尾巴：偶爾隔久一點才發現
            mid = await self._fix_typo(char, user_id, sender, style, mid, wrong, right, reply_to=reply_to,
                                       logged=plan.familiarity is not None)
            out.rows.append((b, mid, False))
            out.said.append(b)
            return out
        mid = await sender.send(b, reply_to=reply_to)
        out.rows.append((b, mid, False))
        if not shy_unsend:
            out.said.append(b)
            return out
        # 3) 害羞收回：幾秒內刪掉，改說「沒事」
        await ctx.clock.sleep(rng.uniform(*UNSEND_AFTER))
        try:
            await sender.delete(mid)
        except Exception:
            log.warning("unsend delete failed", exc_info=True)
            await self._decision(char, user_id, "unsend_failed", at=index)
            out.said.append(b)
            return out
        phrase = unsend_phrase(char, rng)
        t = rng.uniform(0.8, 2.0)
        await asyncio.gather(sender.show_typing(t), ctx.clock.sleep(t))
        mid2 = await sender.send(phrase)
        out.rows[-1] = (b, mid, True)
        out.rows.append((phrase, mid2, False))
        out.said.append(phrase)
        try:
            await self._kv_set(f"unsend:{char.id}:{user_id}", str(ctx.clock.now()))
        except Exception:
            log.debug("unsend cooldown write failed", exc_info=True)
        self._take_force(char.id, user_id, ("unsend",))
        await self._decision(char, user_id, "unsend", kind="shy", at=index, phrase=phrase, p=plan.probs.get("unsend"))
        return out

    async def _fix_typo(self, char, user_id: int, sender, style: str, mid, wrong: str, right: str, *, reply_to,
                        logged: bool):
        """依 style 改錯字，回傳最後留在畫面上的那則訊息 id。改不成就算了，但不能害後面的話不見。"""
        ctx = self.ctx
        if style == "resend":
            fn = getattr(sender, "delete", None)
            try:
                if fn is None:
                    raise AttributeError("delete")
                await fn(mid)
            except Exception:
                log.warning("typo resend delete failed; falling back to edit", exc_info=True)
                style = "edit"
            else:
                t = ctx.rng.uniform(0.6, 1.5)
                await asyncio.gather(sender.show_typing(t), ctx.clock.sleep(t))
                mid = await sender.send(right, reply_to=reply_to)
        if style == "edit":
            try:
                await sender.edit(mid, right)
            except Exception:             # 錯字沒改成無所謂，但不能害後面的話不見
                log.warning("typo edit failed", exc_info=True)
        elif style == "star":
            try:
                await sender.send(star_fix(wrong, right, ctx.rng))
            except Exception:
                log.warning("typo star fix failed", exc_info=True)
        if logged:                        # rel=None（提醒）時照舊、不多寫決策紀錄
            await self._decision(char, user_id, "typo_fix", style=style)
        return mid

    # ------------------------------------------------------------------ /debug
    async def hesitate_report(self, char, uid: int) -> str:
        """給 /debug hesitate：這個角色對這個人現在的猶豫/收回/錯字改法機率。"""
        ctx = self.ctx
        try:
            state = await ctx.state.get(char)
            rel = await ctx.rel.get(char.id, uid)
        except Exception:
            return "讀不到狀態或關係。"
        rate = self._hes_num("hesitate_rate", DEFAULT_HESITATE_RATE)
        urate = self._hes_num("unsend_rate", DEFAULT_UNSEND_RATE)
        shy, st = shyness(char), state_factor(state)
        fam = _num(getattr(rel, "familiarity", 0.0), 0.0)
        stage = str(getattr(rel, "stage", "") or "")
        w = typo_fix_weights(fam, harmless=True, can_delete=True, casual=self._hes_num("typo_fix_casual", 1.0))
        tot = sum(w.values()) or 1.0
        ready = await self._unsend_ready(char, uid)
        force = self.__dict__.get("_hes_force", {}).get((char.id, int(uid)), "")
        lines = [
            f"個性猶豫度 {shy:.2f}、狀態倍率 {st:.2f}、熟悉度 {fam:.0f}（{stage or '?'}）",
            f"幽靈輸入（不回/只按表情時）：平常 {ghost_probability(rate, shy, st, 0.0, False):.1%}、"
            f"很重的話 {ghost_probability(rate, shy, st, 1.0, False):.1%}",
            f"打到一半停下來：平常 {pause_probability(rate, shy, st, 0.0, False):.1%}、"
            f"有心裡話 {pause_probability(rate, shy, st, 0.6, False):.1%}",
            f"害羞收回（私訊、有心裡話時）：{unsend_probability(urate, shy, st, fam, stage):.1%}"
            + ("" if ready else "（冷卻中）"),
            "錯字改法：" + "、".join(f"{k} {v / tot:.0%}" for k, v in w.items()),
        ]
        if force:
            lines.append(f"下一次強制：{force}")
        return "\n".join(lines)
