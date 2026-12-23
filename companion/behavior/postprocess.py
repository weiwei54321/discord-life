"""後處理：四項確定性處理 + 機率式打字習慣（越熟打得越隨便）。"""
from __future__ import annotations

import re

from companion.types import Obj

PLAN_LIMITS = {"short": (1, 15), "normal": (2, 25), "deep": (4, 100),
               "letter": (5, 160)}   # (氣泡數, 每泡字數；deep/letter 為總字數)。letter 只用在共同回憶

_cc = None


def _opencc():
    global _cc
    if _cc is None:
        import opencc
        _cc = opencc.OpenCC("s2twp")
    return _cc


# 誠實回答自己是 AI、危機資源 等內容：不裁、不刪
_PROTECTED = re.compile(r"AI|人工智慧|語言模型|1925|1995|安心專線|生命線|不是真人|不是人類")
_SENT_END = "。！？!?～~…\n"
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*")
_NUMBERED = re.compile(r"^\s*\d{1,2}(?:[.．)）]\s+|、\s*)")
_BULLET = re.compile(r"^\s*[-*•·]\s+")
_EXCL = re.compile(r"[！!]{2,}")
_HAHA = re.compile(r"哈{2,}")
_END_PUNCT = "。！？!?～~…，,、；;」』）)"
_SPLIT_PUNCT = "，,、；;。！？!?"
_INNER_PERIOD = re.compile(r"。(?=[^\s。！？!?～~…])")
CASUAL_FROM, CASUAL_FULL = 25.0, 75.0   # 熟悉度從多少開始打得比較隨便、到多少算完全放開（可用 config 覆蓋）


def is_protected(s: str) -> bool:
    return bool(_PROTECTED.search(s))


def _habit(char: Obj, key: str, default):
    th = char.get("texting_habits")
    if isinstance(th, Obj):
        th = th.raw()
    if isinstance(th, dict):
        return th.get(key, default)
    return default


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _cfg_mult(cfg) -> float:
    try:
        b = cfg.get("behavior")
        return float(b.get("safe_cap_mult", 2.0)) if b is not None else 2.0
    except Exception:
        return 2.0


def _cfg_b(cfg, key, default):
    try:
        b = cfg.get("behavior")
        v = b.get(key, default) if b is not None else default
        return default if v is None else v
    except Exception:
        return default


def casualness(rel, *, lo: float = CASUAL_FROM, hi: float = CASUAL_FULL, mult: float = 1.0) -> float:
    """越熟越隨便的程度 0~1：熟悉度 lo 以下 = 0、hi 以上 = 1，中間平滑漸變（smoothstep）；吵架中會收回來。"""
    try:
        fam = float(getattr(rel, "familiarity", 0.0) or 0.0)
        tension = float(getattr(rel, "tension", 0.0) or 0.0)
        mult = float(mult)
    except (TypeError, ValueError):
        return 0.0
    if hi <= lo:
        hi = lo + 1.0
    x = _clamp((fam - lo) / (hi - lo))
    return _clamp(x * x * (3.0 - 2.0 * x) * max(0.0, 1.0 - 2.0 * tension) * max(0.0, mult))


def casual_level(cfg, char, rel) -> float:
    """依設定（behavior.casual_*）與角色（texting_habits.casual，預設 1）算這段關係打字有多隨便。"""
    try:
        if not _cfg_b(cfg, "casual_enabled", True):
            return 0.0
        return casualness(rel, lo=float(_cfg_b(cfg, "casual_from", CASUAL_FROM)),
                          hi=float(_cfg_b(cfg, "casual_full", CASUAL_FULL)), mult=float(_habit(char, "casual", 1.0)))
    except Exception:
        return 0.0


def _trim_to_sentence(text: str) -> str:
    idx = max((text.rfind(c) for c in _SENT_END), default=-1)
    if idx < 0:
        return text
    if _PROTECTED.search(text[idx + 1:]):
        return text
    return text[: idx + 1]


def _rewrite_layout(text: str) -> str:
    out = []
    for line in text.split("\n"):
        line = _HEADING.sub("", line)
        line = _NUMBERED.sub("", line)
        line = _BULLET.sub("", line)
        out.append(line)
    return "\n".join(out)


def _split_bubble(b: str, rng) -> list[str]:
    n = len(b)
    best = None
    for i, c in enumerate(b):
        if c in _SPLIT_PUNCT and 3 <= i + 1 <= n - 3:
            d = abs(i - n / 2)
            if best is None or d < best[0]:
                best = (d, i)
    if best is None:
        return [b]
    i = best[1]
    first, second = b[: i + 1], b[i + 1:].strip()
    if b[i] in "，,、；;。":
        first = first[:-1]
    if not first.strip() or not second:
        return [b]
    return [first.strip(), second]


def _cap(bubbles: list[str], plan: str, mult: float) -> list[str]:
    nb, nchar = PLAN_LIMITS.get(plan, PLAN_LIMITS["normal"])
    max_b = max(1, int(nb * mult))
    out: list[str] = []
    if plan in ("deep", "letter"):
        budget = int(nchar * mult)
        used = 0
        for b in bubbles[:max_b]:
            if is_protected(b):
                out.append(b)
                used += len(b)
                continue
            room = budget - used
            if room <= 0:
                break
            if len(b) > room:
                b = _cut(b, room)
            if b:
                out.append(b)
                used += len(b)
        return out
    per = max(1, int(nchar * mult))
    for b in bubbles[:max_b]:
        if len(b) > per and not is_protected(b):
            b = _cut(b, per)
        if b:
            out.append(b)
    return out


def _cut(b: str, limit: int) -> str:
    head = b[:limit]
    idx = max((head.rfind(c) for c in "。！？!?～~…，,、"), default=-1)
    if idx >= limit * 0.4:
        head = head[: idx + 1]
    return head.rstrip("，,、")


def postprocess(text: str, *, plan: str, char: Obj, state, rel, rng, cfg: Obj, truncated: bool = False,
                casual: float | None = None, habits: dict | None = None) -> list[str]:
    """casual：越熟越隨便的程度 0~1（None = 依 rel.familiarity 自己算；對方難過時傳 0）。
    habits：蓋過角色 texting_habits 的值（例如學到對方笑很長 → {"haha_len": [3, 7]}）。"""
    text = (text or "").strip()
    if not text:
        return []
    # --- 確定性 1：OpenCC
    text = _opencc().convert(text)
    # --- 確定性 2：截斷裁到完整句
    if truncated:
        text = _trim_to_sentence(text)
    # --- 確定性 4：標題與清單改寫
    text = _rewrite_layout(text)
    bubbles = [b.strip() for b in text.split("\n") if b.strip()]

    mood = float(state.mood)
    energy = _clamp(float(state.energy))
    affection = _clamp(float(rel.affection), 0, 100)
    arousal = _clamp(energy * (0.4 + 0.6 * max(mood, 0.0)))

    ov = habits if isinstance(habits, dict) else {}

    def hab(key: str, default):
        return ov[key] if key in ov else _habit(char, key, default)

    # 越熟越隨便：句號更常省略、更常拆成好幾則、句中的句號變空白。casual = 0（不熟）時跟原本完全一樣
    try:
        c = casual_level(cfg, char, rel) if casual is None else _clamp(float(casual))
    except (TypeError, ValueError):
        c = 0.0
    pd = float(hab("period_drop", 0.85))
    period_drop = (pd + (1.0 - pd) * 0.7 * c) * (1.0 - 0.5 * max(0.0, -mood))
    exclaim = float(hab("exclaim_collapse", 0.6)) * (1.0 - 0.6 * arousal)
    tilde = float(hab("tilde", 0.15)) * (1.0 + 0.5 * max(mood, 0.0) + affection / 200.0)
    split_p = float(hab("bubble_split", 0.5)) * (0.6 + 0.8 * energy) * (1.0 + 0.4 * c)
    haha = hab("haha_len", [2, 5])
    try:
        h_lo, h_hi = int(haha[0]), int(haha[1])
    except Exception:
        h_lo, h_hi = 2, 5
    if h_hi < h_lo:
        h_lo, h_hi = h_hi, h_lo

    # --- 機率式習慣（逐氣泡各抽一次）
    stage1: list[str] = []
    for b in bubbles:
        if b.endswith(("。", ".")) and rng.random() < period_drop:
            b = b[:-1].rstrip()
        if _EXCL.search(b) and rng.random() < exclaim:
            b = _EXCL.sub(lambda m: m.group(0)[0], b)
        if "哈哈" in b:
            b = _HAHA.sub(lambda m: "哈" * rng.randint(h_lo, h_hi), b)
        if len(b) >= 10 and rng.random() < split_p:
            stage1.extend(_split_bubble(b, rng))
        else:
            stage1.append(b)
    stage2: list[str] = []
    for b in stage1:
        if c > 0 and "。" in b[:-1] and not is_protected(b) and rng.random() < 0.5 * c:
            b = _INNER_PERIOD.sub(" ", b)
        if b and b[-1] not in _END_PUNCT and rng.random() < tilde:
            b += "～"
        if b:
            stage2.append(b)

    # --- 確定性 3：安全上限
    return _cap(stage2, plan, _cfg_mult(cfg))
