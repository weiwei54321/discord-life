"""打字延遲、錯字（與錯字的改法）、補一句的延遲。"""
from __future__ import annotations

from companion.types import Obj


def _cps_range(char: Obj) -> tuple[float, float]:
    ss = char.get("speech_style")
    v = ss.get("typing_cps", [3.0, 6.0]) if ss is not None else [3.0, 6.0]
    if isinstance(v, (int, float)):
        return float(v), float(v)
    try:
        lo, hi = float(v[0]), float(v[1])
    except Exception:
        return 3.0, 6.0
    return (min(lo, hi), max(lo, hi))


def _habit(char: Obj, key: str, default):
    th = char.get("texting_habits")
    if isinstance(th, Obj):
        th = th.raw()
    if isinstance(th, dict):
        return th.get(key, default)
    return default


def typing_delay(text: str, char: Obj, state, rng) -> float:
    lo, hi = _cps_range(char)
    cps = lo + (hi - lo) * rng.random()
    cps *= 0.6 + 0.6 * max(0.0, min(1.0, state.energy))
    cps = max(0.5, cps)
    d = len(text) / cps + rng.uniform(0.3, 1.2)
    return max(0.6, min(15.0, d))


# 雙向同音/近形字對照
_PAIRS = [("在", "再"), ("的", "得"), ("那", "哪"), ("做", "作"), ("他", "她"), ("像", "想"),
          ("已", "以"), ("是", "事"), ("吧", "把"), ("嗎", "麻"), ("到", "道"), ("好", "號")]
_SUBST: dict[str, list[str]] = {}
for a, b in _PAIRS:
    _SUBST.setdefault(a, []).append(b)
    _SUBST.setdefault(b, []).append(a)
# 容易誤傷的字只在少數情況替換，避免變成亂碼
_RARE = {"嗎", "好", "到", "是"}


def maybe_typo(text: str, char: Obj, state, rng):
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


def addendum_delay(rng) -> float:
    return rng.uniform(20.0, 60.0)


# ---------------------------------------------------------------- 錯字的改法
# edit = 直接編輯改掉（原本的做法）；resend = 收回重傳；star = 補一則「*正確字」（台灣聊天很常見）；
# leave = 不改（很熟、又是無傷大雅的錯字才會）。越熟越隨興。
TYPO_STYLES = ("edit", "resend", "star", "leave")
# 改了也不會誤會意思的常見錯字（他/她、像/想、是/事 這類會改到意思的不算）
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
