"""後處理：四項確定性處理 + 機率式打字習慣（越熟打得越隨便）。"""
from __future__ import annotations

import re
import time
from collections import OrderedDict

from companion.behavior.rhythm import SOFT_LIMIT_FROM, soft_char_limit
from companion.types import Obj

PLAN_LIMITS = {"short": (1, 15), "normal": (2, 25), "deep": (4, 100),
               "letter": (5, 160)}   # (氣泡數, 每泡字數；deep/letter 為總字數)。letter 只用在共同回憶

_cc = None


_s2t = None


# 台灣繁中本來就會這樣寫、但 OpenCC s2t 會改成另一個字的字（台→臺、吃→喫、唇→脣…）。
# 判斷「有沒有簡體字」時忽略它們，否則一句「去台北 我支持你」會被當成簡體，
# 接著 s2twp 把「支持」改成「支援」
_TW_OK_CHARS = frozenset("台吃唇凶托伙")
# 真的含簡體字、要轉換時也原樣保留的字詞：台灣口語寫「台」不寫「臺」；s2twp 的詞彙表把「支持」換成「支援」是錯的
_KEEP_AS_IS = ("支持", "台")
_SENTINEL_BASE = 0xE000   # 私用區字元當佔位符，OpenCC 不會動它們


def has_simplified(text: str, s2t=None) -> bool:
    """文字裡是否真的有簡體字（台灣也常用的字不算）。"""
    conv = (s2t or _s2t).convert(text)
    if len(conv) != len(text):
        return True
    return any(a != b and a not in _TW_OK_CHARS for a, b in zip(text, conv))


class _ToTW:
    """簡轉台灣繁體＋台灣用語。只在文字真的含簡體字時才做詞彙轉換：
    s2twp 會把已經是繁體的「支持」改成「支援」、「信息」改「資訊」，對正常繁中回覆反而改錯。"""

    def convert(self, text: str) -> str:
        global _cc, _s2t
        if _cc is None:
            import opencc
            _cc, _s2t = opencc.OpenCC("s2twp"), opencc.OpenCC("s2t")
        if not has_simplified(text, _s2t):      # 已經是繁體：不動
            return text
        marks = {}
        for i, w in enumerate(_KEEP_AS_IS):
            if w in text:
                m = chr(_SENTINEL_BASE + i)
                marks[m] = w
                text = text.replace(w, m)
        out = _cc.convert(text)
        for m, w in marks.items():
            out = out.replace(m, w)
        return out


def _opencc():
    return _ToTW()


# 誠實回答自己是 AI、危機資源 等內容：不裁、不刪
_PROTECTED = re.compile(r"(?<![A-Za-z])[Aa][Ii](?![A-Za-z])|人工智慧|語言模型|機器人|(?<![A-Za-z])[Bb]ot(?![A-Za-z])|"
                        r"是(一個|個)?程式|程式(做|寫)的|扮演的(角色)?|1925|1995|安心專線|生命線|不是真人|不是人類|不是真的人")
_SENT_END = "。！？!?～~…\n"
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*")
_NUMBERED = re.compile(r"^\s*\d{1,2}(?:[.．)）]\s+|、\s*)")
_BULLET = re.compile(r"^\s*[-*•·]\s+")
_EXCL = re.compile(r"[！!]{2,}")
_HAHA = re.compile(r"哈{2,}")
_END_PUNCT = "。！？!?～~…，,、；;」』）)"
_SPLIT_PUNCT = "，,、；;。！？!?"
_INNER_PERIOD = re.compile(r"。(?=[^\s。！？!?～~…])")
# AI 腔：高信心、真人朋友幾乎不會這樣講的片語（命中就刪掉那一小句）。
# 「辛苦了」「聽起來你真的很累」是日常口語，不列
_AI_TONE = re.compile(
    r"你已經很棒了|妳已經很棒了|你已經做得很好了|妳已經做得很好了"
    r"|我(?:能|可以|完全)?理解你的感受|我(?:能|可以|完全)?理解妳的感受|你的感受(?:是)?(?:很)?(?:重要|正常|合理)"
    r"|我(?:會)?(?:一直)?在這裡陪(?:著)?(?:你|妳)|我會一直在這裡|希望(?:這|以上)?(?:些)?(?:對你|對妳)?有(?:所)?幫助"
    r"|如果(?:你|妳)需要任何(?:幫助|協助)")
# 總結腔的連接詞：只刪詞本身（連同後面的逗號），後面的內容照留
_AI_SUMMARY = re.compile(r"(?:總而言之|總的來說|綜上所述|總結來說)[，,、]?\s*")
# 小句切分：開頭的標點（例如「…好啦」的「…」）自成一段，刪小句時不會被吃掉
_CLAUSE = re.compile(r"[^，,。！？!?～~…；;]+[，,。！？!?～~…；;]*|[，,。！？!?～~…；;]+")
# 表情符號（不含顏文字、～ 之類）。U+2600–27BF 只挑真的會顯示成 emoji 的字，
# ★☆♡♥♪♫✓ 這類顏文字/裝飾常用符號不算
_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\u2600-\u2604\u260E\u2611\u2614\u2615\u2618\u261D\u2620\u2622\u2623"
    "\u2626\u262A\u262E\u262F\u2638-\u263A\u2648-\u2653\u267B\u267F\u2693\u26A0\u26A1\u26AA\u26AB"
    "\u26BD\u26BE\u26C4\u26C5\u26CE\u26D4\u26EA\u26F2-\u26F5\u26FA\u26FD\u2702\u2705\u2708-\u270D"
    "\u270F\u2714\u2716\u2728\u2744\u2747\u274C\u274E\u2753-\u2755\u2757\u2763\u2764\u2795-\u2797"
    "\u27A1\u27B0\u27BF\u2B50\u2B55\uFE0F\u200D]+")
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
        return float(b.get("safe_cap_mult", 1.3)) if b is not None else 1.3
    except Exception:
        return 1.3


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


def _strip_ai_tone(text: str) -> str:
    """刪掉 AI 腔的小句（逗號/句號切）。承認 AI、危機資源的行整行不動；全部刪光就保留原文。"""
    if not _AI_TONE.search(text) and not _AI_SUMMARY.search(text):
        return text
    out = []
    for line in text.split("\n"):
        if is_protected(line):
            out.append(line)
            continue
        line = _AI_SUMMARY.sub("", line)
        if not _AI_TONE.search(line):
            out.append(line)
            continue
        kept = "".join(c for c in _CLAUSE.findall(line) if not _AI_TONE.search(c)).strip()
        kept = kept.lstrip("，,、；;").rstrip("，,、；;")
        out.append(kept)
    res = "\n".join(out)
    return res if res.strip() else text


# ---------- 同一段對話裡，同一種安慰話不重複 ----------
# 「慢慢來」「抱抱」「辛苦了」這些台灣朋友之間本來就常講，不禁用；
# 只是同一段對話（約 6 小時內、同一個角色對同一個人）講過一次之後，再出現就刪掉那一小句。
_COMFORT = (
    ("慢慢來", re.compile(r"慢慢來")),
    ("抱抱", re.compile(r"抱抱|秀秀|拍拍")),
    ("不是一個人", re.compile(r"(?:你|妳)?不是一個人")),
    ("別給自己壓力", re.compile(r"(?:別|不要|不用|不必)(?:再)?給自己(?:太大|太多|那麼大|這麼大|那麼多|這麼多)?(?:的)?壓力")),
    ("辛苦了", re.compile(r"辛苦(?:了|啦|囉|惹|你了|妳了)")),
    ("沒事的", re.compile(r"會沒事的|一切都會(?:好起來|沒事)|會好起來的")),
)
# 「我在」只在整個小句就是這個意思時才算（「我在吃飯」「我在想」不算）
_IM_HERE = re.compile(r"^我(?:都|一直|會)?在(?:這|這裡|這邊|你身邊|妳身邊|喔|啊|呀|啦|呢|唷|哦|欸|啊啊)*$")
_CLAUSE_STRIP = "，,。！？!?～~…；; \t"
# 安慰詞用的小句切法：空白也算分隔（「抱抱 沒事啦」只刪「抱抱」）
_C_CLAUSE = re.compile(r"[^，,。！？!?～~…；;\s]+[，,。！？!?～~…；;\s]*|[，,。！？!?～~…；;\s]+")
COMFORT_TTL = 6 * 3600.0        # 多久以內算同一段對話
COMFORT_MAX_KEYS = 512          # 最多記幾組 (角色, 使用者)
_comfort_mem: "OrderedDict[tuple, dict[str, float]]" = OrderedDict()


def reset_comfort_memory() -> None:
    """清掉安慰詞紀錄（測試用）。"""
    _comfort_mem.clear()


def _comfort_keys(clause: str) -> set[str]:
    keys = {k for k, rx in _COMFORT if rx.search(clause)}
    if _IM_HERE.match(clause.strip(_CLAUSE_STRIP)):
        keys.add("我在")
    return keys


def _comfort_key(rel) -> tuple | None:
    cid, uid = getattr(rel, "character_id", None), getattr(rel, "user_id", None)
    if cid is None or uid is None:
        return None
    return (str(cid), str(uid))


def _dedupe_comfort(text: str, key: tuple | None, now: float | None = None) -> str:
    """同一段對話已經說過的安慰詞再出現 → 刪掉那一小句（同一則回覆裡重複的也刪）。
    含危機資源/承認 AI 等受保護內容的回覆整則不動、也不記；刪完整則變空就保留原樣。"""
    if key is None or not text:
        return text
    if any(is_protected(line) for line in text.split("\n")):
        return text
    now = time.time() if now is None else now
    mem = {k: t for k, t in (_comfort_mem.get(key) or {}).items() if now - t < COMFORT_TTL}
    used = set(mem)
    out = []
    for line in text.split("\n"):
        kept = []
        for c in _C_CLAUSE.findall(line):
            ks = _comfort_keys(c)
            if ks & used:
                continue
            used |= ks
            kept.append(c)
        nl = "".join(kept)
        if nl != line:
            nl = nl.strip().lstrip("，,、；;").rstrip("，,、；; ")
        out.append(nl)
    res = "\n".join(out)
    if not res.strip() or not any(x.strip(_CLAUSE_STRIP) for x in out):
        res = text                      # 全刪光了：保留原樣
    for line in res.split("\n"):
        for c in _C_CLAUSE.findall(line):
            for k in _comfort_keys(c):
                mem[k] = now
    if mem:
        _comfort_mem[key] = mem
        _comfort_mem.move_to_end(key)
        while len(_comfort_mem) > COMFORT_MAX_KEYS:
            _comfort_mem.popitem(last=False)
    return res


# ---------- 對方請角色照打／複述一段文字 ----------
_VERBATIM_ASK = re.compile(
    r"照打|照抄|照念|照唸|打一遍|打一次|再打一次|重打一次|複製|复制|念給我聽|唸給我聽|念出來|唸出來|念一遍|唸一遍"
    r"|重複一次|重複一遍|再重複|複述|一字不漏|原封不動|貼(?:一段|一下|給我|上來|出來)")
VERBATIM_MULT = 2.5             # 照打時每則上限 = 平常 × 2.5（至少 VERBATIM_MIN 字）
VERBATIM_MIN = 80


def asked_verbatim(user_text: str | None) -> bool:
    """使用者最後一則訊息是不是在請角色照打、複述、念、貼一段文字。"""
    if not user_text:
        return False
    lines = [x for x in str(user_text).split("\n") if x.strip()]
    return bool(lines) and bool(_VERBATIM_ASK.search(lines[-1]))


def _char_num(char: Obj, key: str):
    """speech_style 裡的數值設定；沒有或不合法 → None。"""
    try:
        ss = char.get("speech_style")
        v = ss.get(key) if ss is not None else None
        return None if v is None else float(v)
    except (AttributeError, TypeError, ValueError):
        return None


def _thin_emoji(bubbles: list[str], rate: float | None, rng) -> list[str]:
    """依角色 emoji_rate 稀釋表情：含表情的氣泡以 min(1, rate×3) 的機率保留表情，否則拿掉
    （模型本身已經挑過位置，留點餘裕）。拿掉後變空的氣泡保留原樣；沒設定 emoji_rate 不處理。"""
    if rate is None:
        return bubbles
    keep_p = _clamp(rate * 3.0)
    out = []
    for b in bubbles:
        if _EMOJI.search(b) and not is_protected(b) and rng.random() >= keep_p:
            nb = re.sub(r"[ \t]{2,}", " ", _EMOJI.sub("", b)).strip()
            b = nb or b
        out.append(b)
    return out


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


def _max_bubbles(plan: str, mult: float, char_max: int | None = None) -> int:
    """這次最多幾則氣泡：plan × mult，再用角色 max_bubbles 收緊（letter 共同回憶不受限）。"""
    nb, _ = PLAN_LIMITS.get(plan, PLAN_LIMITS["normal"])
    max_b = max(1, int(nb * mult))
    if char_max and plan != "letter":
        max_b = max(1, min(max_b, int(char_max)))
    return max_b


def _cap(bubbles: list[str], plan: str, mult: float, char_max: int | None = None, rng=None,
         verbatim: bool = False) -> list[str]:
    """char_max：角色 speech_style.max_bubbles，再收緊氣泡數（letter 共同回憶不受限）。
    超過氣泡數時，多出來的併進最後一則（內容不丟；危機專線、承認 AI 等保護行一定留著）。
    有給 rng 時，short/normal 每則字數上限是帶隨機的軟上限（rhythm.soft_char_limit），不會一堆回覆剛好卡在同一個字數。
    verbatim：對方請角色照打/複述 → short/normal 每則上限放寬到 2.5 倍（至少 80 字），只在句末切。"""
    _, nchar = PLAN_LIMITS.get(plan, PLAN_LIMITS["normal"])
    max_b = _max_bubbles(plan, mult, char_max)
    out: list[str] = []
    per = max(1, int(nchar * mult))
    if verbatim and plan not in ("deep", "letter"):
        per = max(int(per * VERBATIM_MULT), VERBATIM_MIN)
    merged = False                    # 最後一則是不是好幾則併成的
    if len(bubbles) > max_b:
        merged = True
        tail = bubbles[max_b - 1:]
        if plan in ("deep", "letter"):
            joined = " ".join(tail)   # deep/letter 後面還有總字數預算把關
        else:
            joined = _merge_tail(tail, per * MERGE_CAP_MULT)
        bubbles = bubbles[: max_b - 1] + [joined]
    if plan in ("deep", "letter"):
        budget = int(nchar * mult)
        used = 0
        for b in bubbles:
            if is_protected(b):
                out.append(b)
                used += len(b)
                continue
            room = budget - used
            if room <= 0:
                continue              # 不 break：後面可能還有保護行
            if len(b) > room:
                b = _cut(b, room)
            if b:
                out.append(b)
                used += len(b)
        return out
    for i, b in enumerate(bubbles):
        tail_merged = merged and i == len(bubbles) - 1
        lim = per * (MERGE_CAP_MULT if tail_merged else 1)
        # 快碰到上限才抽亂數（短句不多擲骰）；合併的那則已經照整句裁過，不再套
        if rng is not None and not tail_merged and not verbatim and len(b) > SOFT_LIMIT_FROM * lim:
            lim = soft_char_limit(lim, rng)
        if len(b) > lim and not is_protected(b):
            b = _cut_sentence(b, lim) if verbatim else _cut(b, lim)
        if b:
            out.append(b)
    return out


MERGE_CAP_MULT = 2                    # short/normal 合併那則的字數上限 = 每則上限 × 2（避免變字牆）
_SENT = re.compile(r"[^。！？!?～~…]+[。！？!?～~…]*|[。！？!?～~…]+")


def _merge_tail(parts: list[str], budget: int) -> str:
    """把超出氣泡數的幾則併成一則，非保護內容總長（含空白）不超過 budget。
    超出就從尾端整句捨棄；保護行（危機專線、承認 AI）一律保留、不佔預算。"""
    kept: list[str] = []
    used = 0
    full = False
    for p in parts:
        if is_protected(p):
            kept.append(p)
            continue
        if full:
            continue                  # 不 break：後面可能還有保護行
        sep = 1 if used else 0
        if used + sep + len(p) <= budget:
            kept.append(p)
            used += sep + len(p)
            continue
        full = True
        room = budget - used - sep
        piece = ""
        for sent in _SENT.findall(p):
            if len(piece) + len(sent) > room:
                break
            piece += sent
        if not piece and not used:
            piece = _cut(p, budget)   # 第一段自己就超長：才退回字數切
        piece = piece.strip()
        if piece:
            kept.append(piece)
            used += sep + len(piece)
    return " ".join(kept)


CUT_OVERFLOW = 0.15                 # 一般截斷時，為了停在句末最多可以多留幾成（上限 × 1.15）
_SENT_STOP = "。！？!?～~…"


def _cut(b: str, limit: int) -> str:
    """裁到 limit 字左右，盡量不在句子中間斷：
    先找上限內後半段的句末標點；沒有就往後最多多留 15% 找句末；再沒有才退到逗號；都沒有才硬切。"""
    head = b[:limit]
    idx = max((head.rfind(c) for c in _SENT_STOP), default=-1)
    if idx >= limit * 0.5:
        return head[: idx + 1]
    ext = b[limit: int(limit * (1 + CUT_OVERFLOW))]
    nxt = min((i for i in (ext.find(c) for c in _SENT_STOP) if i >= 0), default=-1)
    if nxt >= 0:
        return b[: limit + nxt + 1]
    idx = max(idx, max((head.rfind(c) for c in "，,、"), default=-1))
    if idx >= limit * 0.4:
        head = head[: idx + 1]
    return head.rstrip("，,、")


def _cut_sentence(b: str, limit: int) -> str:
    """照打模式：只在句末切；上限內找不到句末，就往後找到下一個句末（最多 1.5 倍），再不行才用一般切法。"""
    head = b[:limit]
    idx = max((head.rfind(c) for c in _SENT_STOP), default=-1)
    if idx >= limit * 0.3:
        return head[: idx + 1]
    ext = b[limit: int(limit * 1.5)]
    nxt = min((i for i in (ext.find(c) for c in _SENT_STOP) if i >= 0), default=-1)
    if nxt >= 0:
        return b[: limit + nxt + 1]
    return _cut(b, limit)


DISCORD_SAFE_LEN = 1900               # Discord 單則上限 2000 字；留一點餘裕（群組標註 <@id> 會再加字）
_HARD_SPLIT = "。！？!?～~…\n"
_SOFT_SPLIT = "，,、；;：: "


_NO_CUT = re.compile(r"\d+")    # 數字串（電話號碼）中間不能切


def _safe_cut(text: str, cut: int, limit: int) -> int:
    """切點如果落在數字串或保護片段（專線名稱、號碼…）中間 → 往前挪到那段開頭；
    那段從頭就開始（挪不動）→ 往後挪到那段結尾（略超過 limit 也比把「1925」切成「1｜925」好，
    Discord 上限 2000、limit 預設留了 100 字餘裕）。"""
    spans = [m.span() for m in _NO_CUT.finditer(text)] + [m.span() for m in _PROTECTED.finditer(text)]
    for _ in range(4):        # 挪過之後可能落進另一段，最多再檢查幾次
        hit = next(((a, b) for a, b in spans if a < cut < b), None)
        if hit is None:
            return cut
        a, b = hit
        if a > 0:
            cut = a
        elif b - limit <= 100:
            cut = b
        else:
            return cut         # 超長的一串數字：只好硬切
    return cut


def split_overlong(bubbles: list[str], limit: int = DISCORD_SAFE_LEN) -> list[str]:
    """把超過 limit 字的氣泡切成好幾則（保護句不受字數上限，可能很長）。
    優先在句末標點切，其次逗號類，都沒有才硬切；內容一個字都不丟。
    硬切不會切在數字中間或保護片段中間（「1925」不會變成「1｜925」）。"""
    out: list[str] = []
    for b in bubbles:
        rest = str(b)
        while len(rest) > limit:
            head = rest[:limit]
            idx = max(head.rfind(c) for c in _HARD_SPLIT)
            if idx < limit * 0.5:
                idx = max(idx, max(head.rfind(c) for c in _SOFT_SPLIT))
            cut = idx + 1 if idx >= limit * 0.3 else limit
            cut = _safe_cut(rest, cut, limit)
            piece, rest = rest[:cut].strip(), rest[cut:].strip()
            if piece:
                out.append(piece)
        if rest:
            out.append(rest)
    return out


def single_period_end(t: str) -> bool:
    """結尾是單一句號才算（「好吧...」「嗯。。」「欸…」這種刪節號不動，砍掉一個會變「好吧..」）。"""
    return t.endswith(("。", ".")) and not (len(t) >= 2 and t[-2] in "。.．…")


def postprocess(text: str, *, plan: str, char: Obj, state, rel, rng, cfg: Obj, truncated: bool = False,
                casual: float | None = None, habits: dict | None = None,
                user_text: str | None = None) -> list[str]:
    """casual：越熟越隨便的程度 0~1（None = 依 rel.familiarity 自己算；對方難過時傳 0）。
    habits：蓋過角色 texting_habits 的值（例如學到對方笑很長 → {"haha_len": [3, 7]}）。
    user_text：使用者最後的訊息（選填）。請角色照打/複述時字數上限放寬、只在句末切；
    沒給時只做「盡量不在句子中間截斷」。"""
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
    # --- 確定性 5：AI 腔片語刪句
    text = _strip_ai_tone(text)
    verbatim = asked_verbatim(user_text)
    # --- 確定性 6：同一段對話裡同一種安慰話不重複（照打時原文照留）
    if not verbatim:
        text = _dedupe_comfort(text, _comfort_key(rel))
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
        if single_period_end(b) and rng.random() < period_drop:
            b = b[:-1].rstrip()
        if _EXCL.search(b) and rng.random() < exclaim:
            b = _EXCL.sub(lambda m: m.group(0)[0], b)
        if "哈哈" in b:
            b = _HAHA.sub(lambda m: "哈" * rng.randint(h_lo, h_hi), b)
        # 先只決定「想不想拆」，真的拆要等知道氣泡上限之後（拆出來超過上限就不拆，內容不丟）
        stage1.append((b, len(b) >= 10 and rng.random() < split_p))
    stage2: list[tuple[str, bool]] = []
    for b, want_split in stage1:
        if c > 0 and "。" in b[:-1] and not is_protected(b) and rng.random() < 0.5 * c:
            b = _INNER_PERIOD.sub(" ", b)
        if b and b[-1] not in _END_PUNCT and rng.random() < tilde:
            b += "～"
        if b:
            stage2.append((b, want_split))

    # --- 角色自己用表情的頻率（emoji_rate；學到對方的習慣可用 habits 蓋過）
    rate = ov.get("emoji_rate") if "emoji_rate" in ov else _char_num(char, "emoji_rate")
    try:
        rate = None if rate is None else float(rate)
    except (TypeError, ValueError):
        rate = None
    thinned = _thin_emoji([b for b, _ in stage2], rate, rng)

    # --- 確定性 3：安全上限（再加角色 max_bubbles）
    mb = _char_num(char, "max_bubbles")
    char_max = int(mb) if mb and mb >= 1 else None
    mult = _cfg_mult(cfg)
    # 拆氣泡：只在拆完不超過上限時才拆（例如 short 上限 1 則 → 不拆，免得後半句被截掉）
    room = _max_bubbles(plan, mult, char_max) - len(thinned)
    bubbles = []
    for b, (_, want_split) in zip(thinned, stage2):
        parts = _split_bubble(b, rng) if want_split and room > 0 else [b]
        if len(parts) > 1:
            room -= len(parts) - 1
        bubbles.extend(parts)
    return split_overlong(_cap(bubbles, plan, mult, char_max, rng, verbatim=verbatim))
