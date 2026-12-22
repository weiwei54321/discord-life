"""打字延遲、錯字、補一句的延遲。"""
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
