"""打字延遲、錯字（與錯字的改法）、補一句的延遲。"""
from __future__ import annotations

import logging
import math
import re

from companion.behavior.rhythm import bounded_lognormal, lognormal, soft_cap
from companion.types import Obj

log = logging.getLogger(__name__)


# 真人用手機打中文（注音/倉頡/手寫 + 選字）大約每秒 1–2.5 字；這是「純打字」的速度，
# 打一打停下來想、按送出前的零碎時間另外加（見 typing_delay），所以實際平均每秒字數會再低一些。
_DEFAULT_CPS = (1.6, 2.4)


def _parse_cps(v) -> tuple[float, float] | None:
    """typing_cps 可為數字、[lo, hi]、或字串（"4.5" → 單值；"3-6"、"3,6"、"3~6" → 區間）。解析不了回 None。"""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        lo = hi = float(v)
    elif isinstance(v, str):
        t = v.strip()
        try:
            lo = hi = float(t)
        except ValueError:
            parts = [p for p in re.split(r"\s*(?:-|,|，|~|～|、|to)\s*", t) if p]
            if len(parts) != 2:
                return None
            try:
                lo, hi = float(parts[0]), float(parts[1])
            except ValueError:
                return None
    else:
        try:
            if isinstance(v, Obj):
                v = v.raw()
            seq = list(v)
            if len(seq) == 1:
                lo = hi = float(seq[0])
            else:
                lo, hi = float(seq[0]), float(seq[1])
        except Exception:
            return None
    if not (math.isfinite(lo) and math.isfinite(hi)) or min(lo, hi) <= 0:
        return None
    return (min(lo, hi), max(lo, hi))


def _cps_range(char: Obj) -> tuple[float, float]:
    ss = char.get("speech_style")
    v = ss.get("typing_cps", list(_DEFAULT_CPS)) if ss is not None else list(_DEFAULT_CPS)
    r = _parse_cps(v)
    if r is None:
        log.warning("typing_cps 無法解析（%r），改用預設 %s", v, _DEFAULT_CPS)
        return _DEFAULT_CPS
    return r


def _habit(char: Obj, key: str, default):
    th = char.get("texting_habits")
    if isinstance(th, Obj):
        th = th.raw()
    if isinstance(th, dict):
        return th.get(key, default)
    return default


TYPING_SOFT_CAP = 24.0      # 超過後增長遞減
TYPING_ROOM = 16.0          # 軟上限之上最多再多幾秒 → 單則最長約 40 秒（熱聊時長訊息也不會拖太久）

# 打一打停下來想：每則訊息有機率整段卡一下（跟字數無關），另外每打一段字可能停一下（短停頓）。
# 這讓打字時間跟字數的關係鬆一點（真人不是等速打字機）。相關係數約 0.6–0.75 的前提：
# 字數是聊天氣泡常見的分佈（對數常態、中位數約 10 字、最多 60 字）、精力 0.3–0.9；
# 字數範圍越寬（例如 1–120 字）r 會更高，全是短句時 r 會更低。
THINK_STALL_P = 0.45        # 整則卡一下（想怎麼講、找字、選字選錯）的機率
THINK_STALL_P_HOT = 0.15    # 同一對話連續聊天中：話題在腦中、想法是現成的，比較少整則卡住
THINK_STALL = (4.5, 0.7, 1.0, 18.0)    # 卡住秒數：對數常態（中位數, sigma, 下限, 上限）
THINK_PAUSE_PER = 25.0      # 平均每幾個字停一下
THINK_PAUSE = (1.2, 0.6, 0.3, 6.0)      # 短停頓秒數


def _energy(state) -> float:
    try:
        return max(0.0, min(1.0, float(state.energy)))
    except (AttributeError, TypeError, ValueError):
        return 0.6


def _poisson(rng, lam: float) -> int:
    """小 λ 的 Poisson 抽樣（Knuth）；λ 太大時用常態近似，避免迴圈太久。"""
    if lam <= 0:
        return 0
    if lam > 30:
        return max(0, int(round(rng.gauss(lam, math.sqrt(lam)))))
    L, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1


def think_pauses(n: int, rng, stall_p: float = THINK_STALL_P) -> float:
    """打字途中停下來想的總秒數（不含純打字時間）。stall_p = 整則卡一下的機率（0 = 不抽）。"""
    t = 0.0
    if stall_p > 0 and rng.random() < stall_p:
        t += bounded_lognormal(rng, *THINK_STALL)
    for _ in range(_poisson(rng, n / THINK_PAUSE_PER)):
        t += bounded_lognormal(rng, *THINK_PAUSE)
    return t


def typing_delay(text: str, char: Obj, state, rng, *, hot: bool = False, first: bool = True) -> float:
    """打一則氣泡的秒數。typing_cps 可為單一數字或區間 [lo, hi]；每次抽樣再乘對數常態雜訊，
    再加上打一打停下來想的停頓、按送出前的零碎時間；超過軟上限後增長遞減（最長約 40 秒）。
    hot = 同一對話連續聊天中（整則卡住的機率降到 THINK_STALL_P_HOT）；
    first = 這一輪的第一則。第二則以後是同一段想法的延續，不再抽「整則卡一下」（短停頓照舊）。"""
    lo, hi = _cps_range(char)
    cps = (lo + (hi - lo) * rng.random()) * lognormal(rng, 1.0, 0.3)
    cps *= 0.6 + 0.6 * _energy(state)
    cps = max(0.3, cps)
    n = len(text)
    stall_p = 0.0 if not first else (THINK_STALL_P_HOT if hot else THINK_STALL_P)
    d = n / cps + think_pauses(n, rng, stall_p) + bounded_lognormal(rng, 0.7, 0.45, 0.25, 3.0)   # 按下送出前的零碎時間
    return max(0.6, soft_cap(d, TYPING_SOFT_CAP, TYPING_ROOM, rng))   # 漸近值帶小隨機，長訊息不會擠在上限


# 整輪打字總時間上限（只算「正在輸入」的時間，不含構思與氣泡間停頓）：超過時後面的氣泡打快一點。
# 真人熱聊回三句大約 20–60 秒；危機時另有每則 CRISIS_TYPING_MAX，比這個更嚴。
ROUND_TYPING_CAP = 60.0
ROUND_TYPING_CAP_HOT = 30.0     # 同一對話連續聊天中
FAST_CPS = 5.0                  # 壓縮時最快打到每秒幾字（再快就不像人）


def round_typing_cap(hot: bool) -> float:
    return ROUND_TYPING_CAP_HOT if hot else ROUND_TYPING_CAP


def fit_round_budget(d: float, n_chars: int, used: float, remaining: int, cap: float) -> float:
    """把這則的打字秒數壓進整輪預算。used = 這輪前面幾則已花的打字秒數，remaining = 含這則還剩幾則。
    這則分到的額度 = 剩餘預算平分；沒超過就原樣，超過了用軟上限壓（漸近於額度，不會全擠在同一個值）。
    最快不會快過 FAST_CPS 字/秒（下限 0.6 秒），所以極端情況下整輪仍可能略超過上限。"""
    share = max(0.0, cap - used) / max(1, remaining)
    floor = max(0.6, n_chars / FAST_CPS)
    if d <= share:
        return d
    return max(floor, min(d, soft_cap(d, 0.7 * share, 0.3 * share)))


COMPOSE_MAX = 8.0
CRISIS_TYPING_MAX = 6.0   # 危機時每則氣泡打字最多幾秒（安全優先於擬真）
CRISIS_GAP_MAX = 1.5      # 危機時氣泡之間、補話（對了／欸）前的停頓最多幾秒：不走分心長尾、不等 20–60 秒


def crisis_gap(rng) -> float:
    """危機時氣泡之間的停頓：有形狀的分佈（中位數約 0.6 秒），落在 [0.15, CRISIS_GAP_MAX]。
    不用「一般停頓再截到上限」：那樣會有一大坨剛好等於 1.5 秒，很像機器。"""
    return bounded_lognormal(rng, 0.6, 0.5, 0.15, CRISIS_GAP_MAX)


def compose_delay(text: str, char: Obj, state, rng) -> float:
    """開始打第一個氣泡前的「構思時間」（不顯示正在輸入）：多半一兩秒，跟回覆長度只是弱相關（真人想好大概就開始打，
    長句是邊打邊想，打字時間已另外算）；越累越久，偶爾卡一下（長尾）。text = 整段回覆。最長約 8 秒。
    同一對話連續聊天時呼叫端會再減半。"""
    n = len(text or "")
    e = _energy(state)
    med = (0.9 + 0.006 * min(n, 200)) * (1.0 + 0.5 * (1.0 - e))
    d = lognormal(rng, med, 0.5)
    if rng.random() < 0.06:          # 偶爾卡住、想一下要怎麼講
        d *= 1.8 + 1.5 * rng.random()
    return max(0.3, min(COMPOSE_MAX, soft_cap(d, 4.5, COMPOSE_MAX - 4.5, rng)))


def bubble_gap(rng) -> float:
    """氣泡與氣泡之間的短停頓（送出 → 開始打下一則）：多半不到一秒，偶爾停久一點。"""
    d = bounded_lognormal(rng, 0.7, 0.6, 0.15, 8.0)
    if rng.random() < 0.05:          # 偶爾分心一下
        d += bounded_lognormal(rng, 4.0, 0.5, 1.5, 15.0)
    return d


# 雙向同音/近形字對照。會改到意思、讓人誤會的（他/她、像/想、是/事）不放進來。
_PAIRS = [("在", "再"), ("的", "得"), ("那", "哪"), ("做", "作"),
          ("已", "以"), ("吧", "把"), ("嗎", "麻"), ("到", "道"), ("好", "號")]
_SUBST: dict[str, list[str]] = {}
for a, b in _PAIRS:
    _SUBST.setdefault(a, []).append(b)
    _SUBST.setdefault(b, []).append(a)
# 容易誤傷的字只在少數情況替換，避免變成亂碼
_RARE = {"嗎", "好", "到"}

# 刻意打錯字預設關閉（behavior.typo_enabled；runtime 啟動時依 config 設定）。關閉時不抽亂數。
_TYPO_ENABLED = False


def set_typo_enabled(on) -> None:
    global _TYPO_ENABLED
    _TYPO_ENABLED = bool(on)


def typo_enabled() -> bool:
    return _TYPO_ENABLED


def maybe_typo(text: str, char: Obj, state, rng, *, enabled: bool | None = None):
    """偶爾打錯一個同音/近形字 → (錯的, 對的)；沒打錯 → None。enabled=None 時照 behavior.typo_enabled。"""
    if not (_TYPO_ENABLED if enabled is None else enabled):
        return None
    p = float(_habit(char, "typo", 0.03))
    p *= 1.0 + 2.0 * (1.0 - max(0.0, min(1.0, state.energy)))
    if rng.random() >= p:
        return None
    cands = [i for i, c in enumerate(text) if c in _SUBST and c not in _RARE]
    if not cands:
        cands = [i for i, c in enumerate(text) if c in _SUBST]
    if not cands:
        return None
    i = rng.choice(cands)
    wrong = rng.choice(_SUBST[text[i]])
    return text[:i] + wrong + text[i + 1:], text


ADDENDUM = (34.0, 0.4, 10.0, 200.0)     # 「對了…」補話前的停頓：對數常態（中位數, sigma, 下限, 上限）
ADDENDUM_SOFT = (65.0, 35.0)            # 超過 65 秒後增長遞減，最多約 100 秒（漸近值帶隨機）


def addendum_delay(rng) -> float:
    """送出主要內容後，隔一下又想到「對了…」：多半 20–60 秒，偶爾很快或拖久一點。
    舊版是均勻的 20–60 秒，兩端是硬邊界、中間平的，統計上一眼就看得出來。"""
    d = bounded_lognormal(rng, *ADDENDUM)
    return soft_cap(d, ADDENDUM_SOFT[0], ADDENDUM_SOFT[1], rng)


# ---------------------------------------------------------------- 錯字的改法
# edit = 直接編輯改掉（原本的做法）；resend = 收回重傳；star = 補一則「*正確字」（台灣聊天很常見）；
# leave = 不改（很熟、又是無傷大雅的錯字才會）。越熟越隨興。
TYPO_STYLES = ("edit", "resend", "star", "leave")
# 改了也不會誤會意思的常見錯字（吧/把、嗎/麻 這類看起來比較怪的不算）
_HARMLESS = {frozenset(p) for p in (("在", "再"), ("的", "得"), ("那", "哪"), ("做", "作"), ("已", "以"), ("到", "道"))}


def typo_index(wrong: str, right: str) -> int | None:
    """錯字在第幾個字；長度不同或找不到 → None。"""
    if len(wrong) != len(right):
        return None
    for i, (a, b) in enumerate(zip(wrong, right)):
        if a != b:
            return i
    return None


def typo_harmless(wrong: str, right: str) -> bool:
    i = typo_index(wrong, right)
    return i is not None and frozenset((wrong[i], right[i])) in _HARMLESS


def star_fix(wrong: str, right: str, rng) -> str:
    """補一則更正：多半是「*在」，偶爾寫成「在*」。"""
    i = typo_index(wrong, right)
    ch = right[i] if i is not None else right[-1:]
    return f"*{ch}" if rng.random() < 0.75 else f"{ch}*"


def typo_fix_weights(familiarity: float, *, harmless: bool, can_delete: bool, casual: float = 1.0) -> dict[str, float]:
    """熟悉度（0..100）越高，越常用「*正確字」或乾脆不改；casual = config 倍率，0 = 一律直接改字。"""
    try:
        casual = float(casual)
    except (TypeError, ValueError):
        casual = 1.0
    if casual <= 0:
        return {"edit": 1.0}
    f = max(0.0, min(1.0, float(familiarity or 0.0) / 100.0 * casual))
    w = {"edit": 0.72 - 0.5 * f,
         "resend": (0.18 - 0.08 * f) if can_delete else 0.0,
         "star": 0.1 + 0.4 * f,
         "leave": 0.3 * max(0.0, f - 0.4) / 0.6 if harmless else 0.0}
    return {k: v for k, v in w.items() if v > 0}


def choose_typo_fix(weights: dict[str, float], rng) -> str:
    total = sum(weights.values())
    if total <= 0:
        return "edit"
    x = rng.random() * total
    for k in TYPO_STYLES:
        x -= weights.get(k, 0.0)
        if x < 0:
            return k
    return "edit"
