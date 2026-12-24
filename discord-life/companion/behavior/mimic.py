"""學對方的說話習慣（口頭禪、笑法、標點、表情）＋越熟打字越隨便。

以 mixin 形式給 Pipeline 用；全部只是多給模型一句提示（加上 postprocess 的兩個參數），不多呼叫模型。
- 對方的習慣只從「對方自己打的字」統計：messages 表裡這個角色看過、這個人傳的訊息（私訊＋伺服器），
  最近 30 天、最多約 200 則。掃描結果放在記憶體快取一段時間，不會每輪都掃資料庫。
- 只看口頭禪/網路用語、句尾語氣詞、笑法、標點、表情符號和顏文字這類「說話方式」，不碰內容：
  網址、@、名字、髒話一律不算，只出現一兩次（或只在同一天出現）的也不算；角色本來就有的習慣不用再學。
- 學到的習慣記在 kv（mimic:<角色>:<使用者>）：要夠熟、而且距離上次學新的有幾天真的有聊，才學一個；
  最多三個左右。學會就會一直用（角色前後一致）；對方很久沒用了才慢慢忘掉。
- 學得快慢看角色的 temperament.mimicry（0~1，預設 0.5；0 = 不會學）。
- 對方難過（distress >= 0.5）時全部不做；伺服器裡只用正在回的那個人的習慣。
隨機走 ctx.rng，時間走 ctx.clock。
"""
from __future__ import annotations

import json
import logging
import math
import re
from datetime import datetime
from zoneinfo import ZoneInfo

from companion.behavior.postprocess import CASUAL_FROM, CASUAL_FULL, _habit, casualness
from companion.types import Obj

log = logging.getLogger(__name__)

_HAN = "\u4e00-\u9fff"
HAHA_LONG = "哈哈哈哈哈"          # 「笑很長」這個習慣的 key
LONG_HAHA = 5                     # 一次笑到幾個「哈」算長
KIND_WEIGHT = {"word": 1.0, "phrase": 0.9, "laugh_long": 1.0, "laugh_w": 1.0, "kaomoji": 1.0, "emoji": 0.8,
               "particle": 0.6, "punct": 0.6}

# 先拿掉不算「說話方式」的東西：程式碼、網址、伺服器表情、@人/頻道、[圖片] 這類佔位
_STRIP = (
    re.compile(r"```.*?```", re.S),
    re.compile(r"`[^`\n]*`"),
    re.compile(r"(?i)(?:https?://|www\.)\S+"),
    re.compile(r"(?i)[\w.-]+\.(?:com|net|org|tw|io|jp|cc|me|gg|tv|co|ly)(?:/\S*)?"),
    re.compile(r"<a?:\w+:\d+>"),
    re.compile(r"<[@#][!&]?\d+>"),
    re.compile(r"@\S+"),
    re.compile(r"\[[^\]\n]{1,12}\]"),
)
_COMMAND = re.compile(r"^\s*[/!][A-Za-z]")

# 髒話、歧視字眼：不管多常講都不學
PROFANE = re.compile(r"(?i)幹|靠北|靠杯|靠腰|靠邀|機掰|雞掰|機八|雞巴|屌|操你|肏|媽的|他媽|三小|殺小|北七|白癡|白痴|智障|"
                     r"低能|腦殘|婊|賤|娘炮|死gay|支那|黑鬼|去死|fuck|shit|bitch|wtf|stfu|cunt|nigg")


def _w(tok: str, pat: str | None = None, kind: str = "word"):
    return tok, kind, re.compile(pat or re.escape(tok))


# 台灣常見的口頭禪、網路用語、句尾語氣詞
_VOCAB = (
    _w("笑死"), _w("好扯"), _w("太扯"), _w("真假", r"真假(?![設裝牙鈔髮])"), _w("真的假的"), _w("確實"), _w("傻眼"),
    _w("是在哈囉"), _w("母湯"), _w("484", r"(?<!\d)484(?!\d)"), _w("不意外"), _w("欸不是"), _w("真的會謝"),
    _w("太神"), _w("超派"), _w("好der"), _w("酷欸"), _w("讚啦"), _w("沒差"), _w("有夠"), _w("救命"), _w("破防"),
    _w("尊嘟假嘟"), _w("有點東西"), _w("很可以"), _w("森77"), _w("啾咪"), _w("安安"), _w("天啊"), _w("好喔"),
    _w("喔喔"), _w("欸"), _w("蛤", r"蛤(?![蜊蠣蟆])"), _w("噗", r"噗(?![浪通哧])"), _w("嘿嘿"), _w("呵呵"), _w("嘻嘻"),
    _w("ㄏㄏ"), _w("ㄎㄎ"),
    _w("XD", r"(?<![A-Za-z])[xX]D+(?![A-Za-z])"),
    _w("草", rf"(?<![{_HAN}])草+(?![{_HAN}])"),
    _w("lol", r"(?i)(?<![a-z])lol+(?![a-z])"),
    *[_w(p, rf"(?<=[{_HAN}]){p}+(?=$|[^{_HAN}A-Za-z0-9])", "particle") for p in "啦齁喔耶捏咧嘛唷吼"],
)
_VOCAB_KEYS = {k for k, _kind, _rx in _VOCAB}

_HAHA_RUN = re.compile(r"哈{2,}")
_WWW = re.compile(r"(?<![A-Za-z.])[wｗ]{2,}(?![A-Za-z.])")
_EMOJI = re.compile("[\U0001F300-\U0001F5FF\U0001F600-\U0001F64F\U0001F680-\U0001F6FF\U0001F900-\U0001F9FF"
                    "\U0001FA70-\U0001FAFF\u2600-\u27BF\u2B50\u2B55]\uFE0F?")
_EMOJI_SKIP = {chr(c) for c in range(0x1F3FB, 0x1F400)} | {"\u2640", "\u2642"}   # 膚色、性別符號（組合用）
_KAO_FIXED = tuple((k, re.compile(p)) for k, p in (
    ("QQ", r"(?<![A-Za-z])QQ+(?![A-Za-z])"), ("QAQ", r"QAQ"), ("QwQ", r"QwQ"),
    ("TAT", r"(?<![A-Za-z])TAT(?![A-Za-z])"), ("T_T", r"T_T"),
    ("orz", r"(?<![A-Za-z])[oO][rR][zZ](?![A-Za-z])"), ("OTZ", r"(?<![A-Za-z])OTZ(?![A-Za-z])"),
    ("=w=", r"=w="), ("owo", r"(?<![A-Za-z])[oO]w[oO](?![A-Za-z])"), ("uwu", r"(?<![A-Za-z])[uU]w[uU](?![A-Za-z])"),
    ("^^", r"(?<![\^_])\^\^(?![\^_])"), ("^_^", r"\^_\^"), (">_<", r">_<"), ("><", r"(?<![>_])><(?![<_])"),
    ("._.", r"(?<!\.)\._\.(?!\.)"), (":)", r"(?<![:\w]):\)"), (":D", r"(?<![:\w]):D(?![A-Za-z])"),
    ("（笑）", r"[（(]笑[)）]"), ("¯\\_(ツ)_/¯", r"¯\\_\(ツ\)_/¯"),
))
_KAO_GENERIC = re.compile(r"[(（][^()（）\n]{1,12}[)）]")
_KAO_CHARS = set("ω▽∀ㅂ・゜°ｰ´`дﾟ＾◕‿◡ᴗ⊙≧≦≖ᐛ눈ﾉ╯╰□︶︿ε〃∩ノ≡ˇ")
_KAO_BAD = re.compile(rf"[{_HAN}]|[A-Za-z]{{2,}}")
# (key, 樣式, 角色描述裡出現這些字就代表他本來就有/刻意不用這種標點)
_PUNCT = (
    ("！！！", re.compile(r"[!！]{3,}"), ("驚嘆號", "！", "!")),
    ("？？？", re.compile(r"[?？]{3,}"), ("問號",)),
    ("？！", re.compile(r"[?？][!！]|[!！][?？]"), ("問號", "驚嘆號")),
    ("…", re.compile(r"\.{3,}|…|。{3,}"), ("省略號", "…")),
    ("～～", re.compile(r"[~～]{2,}"), ("～", "~")),
)
_PUNCT_WORDS = {k: words for k, _rx, words in _PUNCT}

# 整則只有語氣詞的短訊息（「好喔」「是喔」「嘿嘿」「唉唷」）：字全部要在這張表裡，名字和內容自然進不來
_PARTICLE_CHARS = set("欸誒耶喔哦噢啦齁吼厚呵嘿嘻嗯恩蛤啊阿吧嘛捏咧唷呦哇哼唉嗚噗呃ㄅㄆㄇㄈㄉㄊㄋㄌㄍㄎㄏ")
_PHRASE_CHARS = _PARTICLE_CHARS | set("好對是真假扯笑死酷讚帥爽")
_PHRASE_DROP = re.compile(r"[\s，,。.!！?？~～…、:：;；\"'「」『』()（）\-—_]+")
_REPEAT = re.compile(r"(.)\1{2,}")


def _d(o) -> dict:
    return o.raw() if isinstance(o, Obj) else o if isinstance(o, dict) else {}


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


# ---------------------------------------------------------------- 純函式：掃描
def clean(text: str) -> str:
    t = text or ""
    for rx in _STRIP:
        t = rx.sub(" ", t)
    return t.strip()


def _phrase(text: str) -> str:
    s = _PHRASE_DROP.sub("", _EMOJI.sub("", text))
    s = _REPEAT.sub(r"\1\1", s)
    if not 2 <= len(s) <= 4 or not all(c in _PHRASE_CHARS for c in s) or not any(c in _PARTICLE_CHARS for c in s):
        return ""
    return s


def tokens(text: str) -> dict[str, tuple[str, dict]]:
    """一則（已 clean 過的）訊息裡出現的習慣 → {key: (kind, meta)}。哈哈的長度放在 "_haha"。"""
    out: dict[str, tuple[str, dict]] = {}
    for key, kind, rx in _VOCAB:
        if rx.search(text):
            out[key] = (kind, {})
    runs = [len(m.group(0)) for m in _HAHA_RUN.finditer(text)]
    if runs:
        out["_haha"] = ("haha", {"len": max(runs)})
    if _WWW.search(text):
        out["www"] = ("laugh_w", {})
    for m in _EMOJI.finditer(text):
        e = m.group(0).replace("\uFE0F", "")
        if e not in _EMOJI_SKIP:
            out[e] = ("emoji", {})
    for key, rx in _KAO_FIXED:
        if rx.search(text):
            out[key] = ("kaomoji", {})
    for m in _KAO_GENERIC.finditer(text):
        k = re.sub(r"\s+", "", m.group(0))
        inner = k[1:-1]
        if any(c in _KAO_CHARS for c in inner) and not _KAO_BAD.search(inner):
            out.setdefault(k, ("kaomoji", {}))
    for key, rx, _words in _PUNCT:
        if rx.search(text):
            out[key] = ("punct", {})
    ph = _phrase(text)
    if ph and ph not in out and ph not in _VOCAB_KEYS:
        out[ph] = ("phrase", {})
    return out


def scan(rows, *, day_offset: float = 8 * 3600.0) -> dict:
    """rows = [(created_at, content)] → {"n": 算進去的訊息數, "stats": {key: {kind, n, days, last, meta}}}。
    n = 幾則訊息有用到（不是出現幾次），days = 分佈在幾天（依 day_offset 的當地日期）。"""
    stats: dict[str, dict] = {}
    lens: list[int] = []
    n = 0
    for ts, raw in rows:
        if not raw or _COMMAND.match(raw):
            continue
        text = clean(raw)
        if not text:
            continue
        n += 1
        ts = float(ts or 0.0)
        day = int((ts + day_offset) // 86400)
        found = tokens(text)
        h = found.pop("_haha", None)
        if h:
            lens.append(int(h[1]["len"]))
            if h[1]["len"] >= LONG_HAHA:
                found[HAHA_LONG] = ("laugh_long", {})
        for k, (kind, _m) in found.items():
            s = stats.setdefault(k, {"kind": kind, "n": 0, "days": set(), "last": 0.0})
            s["n"] += 1
            s["days"].add(day)
            s["last"] = max(s["last"], ts)
    out = {k: {**v, "days": len(v["days"]), "meta": {}} for k, v in stats.items()}
    if HAHA_LONG in out and lens:
        srt = sorted(lens)
        out[HAHA_LONG]["meta"] = {"len": srt[len(srt) // 2], "share": round(out[HAHA_LONG]["n"] / len(lens), 2)}
    return {"n": n, "stats": out}


# ---------------------------------------------------------------- 純函式：哪些可以學
def own_style(char) -> tuple[str, list[str], list[str]]:
    """(角色自己的說話方式描述, 口頭禪, texting_habits.mimic_avoid 明講不學的)。
    mimic_avoid 的值可以是習慣本身（「笑死」「哈哈哈哈哈」「！！！」），也可以是一整類：
    word / particle / phrase / laugh_long / laugh_w / emoji / kaomoji / punct。"""
    ss, th = _d(char.get("speech_style")), _d(char.get("texting_habits"))
    cps = [str(x) for x in (ss.get("catchphrases") or []) if str(x)]
    avoid = [str(x) for x in (th.get("mimic_avoid") or []) if str(x)]
    text = " ".join([*cps, str(ss.get("tone") or ""), str(th.get("description") or "")])
    return text, cps, avoid


def excluded(key: str, kind: str, char, names=()) -> bool:
    """角色本來就有（或明講不學）、髒話、像名字的 → True。"""
    text, cps, avoid = own_style(char)
    if key in avoid or kind in avoid or PROFANE.search(key):   # mimic_avoid 可以寫 key，也可以寫整類（例如 kaomoji）
        return True
    if any(n and len(n) >= 2 and (n in key or (len(key) >= 2 and key in n)) for n in names):
        return True
    if kind == "laugh_long":
        try:
            hi = int((_d(char.get("texting_habits")).get("haha_len") or [2, 5])[1])
        except (TypeError, ValueError, IndexError):
            hi = 5
        return hi >= LONG_HAHA or "哈哈哈" in text or "一長串" in text
    if kind == "laugh_w":
        return "ww" in text.lower()
    if kind == "punct":
        return any(w in text for w in _PUNCT_WORDS.get(key, ()))
    if kind == "emoji":
        try:
            rate = float(_d(char.get("speech_style")).get("emoji_rate", 0.1))
        except (TypeError, ValueError):
            rate = 0.1
        return key in text or rate < 0.04          # 幾乎不用表情的角色不學表情
    return key in text or any(cp in key for cp in cps)


def frequent(sc: dict, *, min_count: int = 3, min_rate: float = 0.03) -> list[tuple[str, dict]]:
    """夠常用的（至少 min_count 則、分佈在兩天以上、佔一定比例）。"""
    n = max(1, int(sc.get("n") or 0))
    out = []
    for k, s in (sc.get("stats") or {}).items():
        if s["n"] < min_count or s["days"] < 2 or s["n"] / n < min_rate:
            continue
        if s["kind"] == "laugh_long" and float((s.get("meta") or {}).get("share", 0)) < 0.5:
            continue                                 # 偶爾笑很長不算，要「通常都笑很長」
        out.append((k, s))
    return out


def candidates(sc: dict, char, *, min_count: int = 3, min_rate: float = 0.03, names=()) -> list[dict]:
    """可以學的習慣，最像對方招牌的排前面。"""
    n = max(1, int(sc.get("n") or 0))
    out = []
    for k, s in frequent(sc, min_count=min_count, min_rate=min_rate):
        if excluded(k, s["kind"], char, names):
            continue
        rate = s["n"] / n
        out.append({"k": k, "kind": s["kind"], "n": s["n"], "days": s["days"], "rate": round(rate, 3),
                    "meta": dict(s.get("meta") or {}), "score": rate * KIND_WEIGHT.get(s["kind"], 0.8)})
    out.sort(key=lambda c: (-c["score"], -c["n"], c["k"]))
    return out


def _overlap(a: str, b: str) -> bool:
    return a in b or b in a


def evolve(state: dict, sc: dict | None, cands: list[dict], *, now: float, can_adopt: bool, max_habits: int,
           fade_s: float) -> tuple[dict, str, list[str]]:
    """→ (新狀態, 這次學會的 key 或 "", 忘掉的 keys)。一次最多學一個；對方超過 fade_s 沒用就忘掉。"""
    stats = (sc or {}).get("stats") or {}
    kept: list[dict] = []
    faded: list[str] = []
    for h in state.get("habits") or []:
        if not isinstance(h, dict) or not h.get("k"):
            continue
        h = dict(h)
        s = stats.get(h["k"])
        if s:
            h["last"] = max(float(h.get("last") or 0.0), float(s["last"]))
            if s.get("meta"):
                h["meta"] = dict(s["meta"])          # 例如笑的長度跟著對方最近的樣子走
        if now - float(h.get("last") or h.get("at") or 0.0) > fade_s:
            faded.append(h["k"])
        else:
            kept.append(h)
    new = {"habits": kept, "adopt_at": float(state.get("adopt_at") or 0.0)}
    adopted = ""
    if can_adopt and len(kept) < max_habits:
        for c in cands:
            if any(_overlap(c["k"], h["k"]) for h in kept):
                continue
            last = float((stats.get(c["k"]) or {}).get("last") or now)
            kept.append({"k": c["k"], "kind": c["kind"], "at": now, "last": last, "meta": dict(c.get("meta") or {})})
            new["adopt_at"] = now
            adopted = c["k"]
            break
    return new, adopted, faded


def usable(state: dict, char) -> list[dict]:
    """學會的習慣裡，現在還能用的（角色設定改過、變成本來就有的就不再提示）。"""
    return [h for h in (state or {}).get("habits") or []
            if isinstance(h, dict) and h.get("k") and not excluded(h["k"], h.get("kind", "word"), char)]


def habit_in(text: str, habit: dict) -> bool:
    t = clean(text)
    if habit.get("kind") == "laugh_long":
        return any(len(m.group(0)) >= LONG_HAHA for m in _HAHA_RUN.finditer(t))
    return habit["k"] in tokens(t)


def _emoji_show(k: str) -> str:
    return k + "\uFE0F" if len(k) == 1 and ord(k) < 0x1F000 else k


def mimic_hint(habit: dict, *, in_guild: bool = False) -> str:
    k, kind = habit["k"], habit.get("kind", "word")
    who, who2 = ("正在回的這個人", "這個人") if in_guild else ("對方", "對方")
    if kind == "particle":
        body = f"會像{who2}一樣在句尾帶個「{k}」。偶爾自然地用一下，不要每句都加"
    elif kind == "laugh_long":
        body = f"會像{who2}一樣，笑的時候打一長串「哈哈哈哈哈」。真的覺得好笑再用，不用硬笑"
    elif kind == "laugh_w":
        body = f"會像{who2}一樣用「www」來笑。偶爾用一下就好"
    elif kind == "emoji":
        body = f"會用{who2}常用的 {_emoji_show(k)}。一則最多一個，不要每則都放"
    elif kind == "kaomoji":
        body = f"會學{who2}打「{k}」這個顏文字。偶爾用一下就好，不要每句都放"
    elif kind == "punct":
        body = f"會像{who2}一樣打「{k}」。偶爾就好"
    else:
        body = f"會用{who2}常講的「{k}」。這次接得上的話可以自然地用一下，不要每句都用，也不要刻意"
    return f"你跟{who}聊久了，不知不覺也{body}。"


def post_overrides(habits: list[dict], char) -> dict:
    """學到的習慣裡會影響後處理的部分 → postprocess(habits=...)。"""
    out: dict = {}
    for h in habits:
        if h.get("kind") == "laugh_long":
            try:
                lo, hi = (int(x) for x in (_habit(char, "haha_len", [2, 5]) or [2, 5])[:2])
            except (TypeError, ValueError):
                lo, hi = 2, 5
            lo, hi = min(lo, hi), max(lo, hi)
            length = int((h.get("meta") or {}).get("len") or 6)
            new_hi = min(10, max(hi, (hi + length + 1) // 2 + 1))   # 往對方的長度靠，但不會一模一樣
            out["haha_len"] = [min(new_hi, lo + 1), new_hi]
        elif h.get("kind") == "punct" and h.get("k") == "！！！":
            try:
                base = float(_habit(char, "exclaim_collapse", 0.6))
            except (TypeError, ValueError):
                base = 0.6
            out["exclaim_collapse"] = round(base * 0.5, 3)    # 比較常留著連打的驚嘆號
        elif h.get("kind") == "emoji":   # 學到對方愛用表情 → 後處理別把表情稀釋掉太多
            try:
                base = float(_d(char.get("speech_style")).get("emoji_rate", 0.1))
            except (TypeError, ValueError):
                base = 0.1
            out["emoji_rate"] = max(base, 0.34)
    return out


# ---------------------------------------------------------------- 純函式：越熟越隨便
def casual_hint(char, rel, *, lo: float = CASUAL_FROM, hi: float = CASUAL_FULL) -> str:
    """熟了以後的打字方式提示（不熟 → 空字串）。暱稱本身和「很親近」已經在 RelationshipStore.describe 裡，這裡只講打字。"""
    try:
        c = casualness(rel, lo=lo, hi=hi, mult=float(_habit(char, "casual", 1.0)))
    except (TypeError, ValueError):
        return ""
    stage = getattr(rel, "stage", "stranger") or "stranger"
    if c < 0.35 or stage == "stranger":
        return ""
    if c < 0.75 or stage != "close":
        return "你跟對方越來越熟了，打字可以隨意一點：少一點客套，句子短一點也沒關係。"
    tail = "想叫對方的暱稱就直接叫，或乾脆省略稱呼。" if getattr(rel, "nickname", "") else "可以省略稱呼，直接講重點。"
    return "你跟對方已經熟到不用客氣了：打字可以更隨便，句子更短、少客套，不用每次都打招呼或道謝；" + tail


def mimicry_of(char) -> float:
    temp = char.get("temperament") if char is not None else None
    try:
        return _clamp(float(temp.get("mimicry", 0.5))) if temp is not None else 0.5
    except (TypeError, ValueError):
        return 0.5


def _norm(state: dict) -> str:
    return json.dumps({"habits": state.get("habits") or [], "adopt_at": float(state.get("adopt_at") or 0.0)},
                      sort_keys=True)


def _ago(now: float, ts: float) -> str:
    d = max(0.0, now - float(ts or 0.0)) / 86400.0
    return "今天" if d < 1 else f"{int(d)} 天前"


# ---------------------------------------------------------------- mixin
class MimicMixin:
    def _mimic_need(self, m: float) -> tuple[float, float, int]:
        """(熟悉度要多少, 距離上次學新的要有幾天有聊, 最多學幾個)，依 mimicry 調整。"""
        fam = float(self._b("mimic_min_familiarity", 30)) * (1.3 - 0.6 * m)
        days = float(self._b("mimic_adopt_days", 5)) / (0.5 + m) if m > 0 else math.inf
        cap = int(self._b("mimic_max_habits", 3))
        mx = max(1, min(cap, round(cap * (0.4 + 1.2 * m)))) if cap > 0 and m > 0 else 0
        return fam, days, mx

    def _mimic_offset(self, char, now: float) -> float:
        try:
            tz = ZoneInfo(self._tz(char))
        except Exception:
            tz = ZoneInfo("Asia/Taipei")
        off = datetime.fromtimestamp(now, tz).utcoffset()
        return off.total_seconds() if off is not None else 8 * 3600.0

    async def _mimic_load(self, key: str) -> dict:
        try:
            d = json.loads(await self._kv_get(key) or "{}")
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    async def _mimic_names(self, char, uid: int, rel) -> tuple[str, ...]:
        names = [str(char.get("name", "") or ""), str(getattr(rel, "nickname", "") or "")]
        for c in (getattr(self.ctx, "characters", None) or {}).values():
            try:
                names.append(str(c.get("name", "") or ""))
            except Exception:
                pass
        try:
            names.append(str((await self._user_settings(uid)).get("call_me") or ""))
        except Exception:
            pass
        return tuple(n for n in names if n)

    async def _mimic_rows(self, char, uid: int, now: float) -> list[tuple[float, str]]:
        since = now - float(self._b("mimic_window_days", 30)) * 86400.0
        limit = int(self._b("mimic_scan_limit", 200))
        base = ("SELECT content, created_at FROM messages WHERE character_id=? AND author_id=? AND role='user' "
                "AND created_at>=?")
        try:
            rows = await self.ctx.db.fetchall(base + " AND deleted_at IS NULL ORDER BY id DESC LIMIT ?",
                                              (char.id, uid, since, limit))
        except Exception:          # 舊資料庫沒有 deleted_at
            rows = await self.ctx.db.fetchall(base + " ORDER BY id DESC LIMIT ?", (char.id, uid, since, limit))
        return [(float(r["created_at"] or 0.0), r["content"] or "") for r in rows]

    async def _mimic_days(self, char, uid: int, since: float, off: float) -> int:
        """since 之後，對方跟這個角色有說話的天數（私訊＋伺服器，依角色時區算日期）。"""
        row = await self.ctx.db.fetchone(
            "SELECT COUNT(DISTINCT CAST((created_at + ?) / 86400 AS INTEGER)) AS d FROM messages "
            "WHERE character_id=? AND author_id=? AND role='user' AND created_at>?", (off, char.id, uid, since))
        return int((row or {}).get("d") or 0)

    async def _mimic_compute(self, char, uid: int, rel) -> dict:
        """掃描＋決定要不要學/忘（不寫入）。"""
        now = self.ctx.clock.now()
        st = await self._mimic_load(f"mimic:{char.id}:{uid}")
        m = mimicry_of(char)
        fam_need, days_need, mx = self._mimic_need(m)
        out = {"ts": now, "state": st, "new": st, "adopted": "", "faded": [], "scan": None, "cands": [],
               "days": None, "m": m, "need": (fam_need, days_need, mx)}
        fam = float(getattr(rel, "familiarity", 0.0) or 0.0)
        if not st.get("habits") and (mx <= 0 or fam < fam_need):
            return out                          # 還不夠熟、也沒學過：不用掃
        off = self._mimic_offset(char, now)
        sc = scan(await self._mimic_rows(char, uid, now), day_offset=off)
        cands = candidates(sc, char, min_count=int(self._b("mimic_min_count", 3)),
                           names=await self._mimic_names(char, uid, rel))
        can = mx > 0 and fam >= fam_need and bool(cands)
        days = None
        if can:
            days = await self._mimic_days(char, uid, float(st.get("adopt_at") or 0.0), off)
            can = days >= days_need
        new, adopted, faded = evolve(st, sc, cands, now=now, can_adopt=can, max_habits=mx,
                                     fade_s=float(self._b("mimic_fade_days", 30)) * 86400.0)
        out.update(new=new, adopted=adopted, faded=faded, scan=sc, cands=cands, days=days)
        return out

    async def _mimic_state(self, char, uid: int, rel, *, fresh: bool = False) -> dict:
        """快取（mimic_scan_ttl_min）；過期才重掃、學新的或忘掉舊的，並寫回 kv。"""
        cache = self.__dict__.setdefault("_mimic_cache", {})
        key = (char.id, int(uid))
        now = self.ctx.clock.now()
        hit = cache.get(key)
        if hit and not fresh and now - hit["ts"] < float(self._b("mimic_scan_ttl_min", 60)) * 60.0:
            return hit
        res = await self._mimic_compute(char, uid, rel)
        if _norm(res["new"]) != _norm(res["state"]):          # 沒學、沒忘、對方也沒再用到 → 不用寫
            await self._kv_set(f"mimic:{char.id}:{uid}", json.dumps(res["new"], ensure_ascii=False))
        if res["adopted"]:
            await self._decision(char, uid, "mimic_adopt", habit=res["adopted"], days=res["days"],
                                 familiarity=round(float(rel.familiarity), 1))
        if res["faded"]:
            await self._decision(char, uid, "mimic_fade", habits=res["faded"])
        entry = {**res, "state": res["new"]}
        cache[key] = entry
        return entry

    async def _mimic_used_recently(self, char, uid: int, habit: dict, in_guild: bool) -> bool:
        """角色最近幾則已經用過這個習慣 → 這輪先別提示（避免變成每句都用）。"""
        now = self.ctx.clock.now()
        if in_guild:
            rows = await self.ctx.db.fetchall(
                "SELECT content FROM messages WHERE character_id=? AND role='assistant' AND created_at>=? "
                "ORDER BY id DESC LIMIT 6", (char.id, now - 1800.0))
        else:
            rows = await self.ctx.db.fetchall(
                "SELECT content FROM messages WHERE character_id=? AND scope_key=? AND role='assistant' "
                "ORDER BY id DESC LIMIT 6", (char.id, f"dm:{uid}"))
        return any(habit_in(r["content"] or "", habit) for r in rows)

    async def _mimic_hints(self, char, uid: int, rel, appraisal, mode: str, in_guild: bool) -> list[str]:
        """每輪：越熟越隨便的打字提示＋偶爾用一下學來的習慣。對方難過時全部不做。"""
        if appraisal is not None and float(getattr(appraisal, "distress_level", 0.0) or 0.0) >= 0.5:
            return []
        hints: list[str] = []
        if self._flag("casual_enabled") and mode != "chime":
            try:
                h = casual_hint(char, rel, lo=float(self._b("casual_from", CASUAL_FROM)),
                                hi=float(self._b("casual_full", CASUAL_FULL)))
                if h:
                    hints.append(h)
            except Exception:
                log.debug("casual hint failed", exc_info=True)
        if not self._flag("mimic_enabled"):
            return hints
        try:
            entry = await self._mimic_state(char, uid, rel)
            habits = usable(entry["state"], char)
            if not habits or float(getattr(rel, "tension", 0.0) or 0.0) >= 0.35:
                return hints
            p = float(self._b("mimic_hint_rate", 0.25)) * (0.6 + 0.8 * entry["m"])
            if self.ctx.rng.random() >= p:
                return hints
            h = self.ctx.rng.choice(habits) if len(habits) > 1 else habits[0]
            if await self._mimic_used_recently(char, uid, h, in_guild):
                return hints
            hints.append(mimic_hint(h, in_guild=in_guild))
        except Exception:
            log.exception("mimic hints failed")
        return hints

    def _mimic_post(self, char, uid: int, rel, appraisal=None) -> dict:
        """postprocess 的額外參數（同步，只讀快取）：對方難過 → 不要打得太隨便；學到的笑法/驚嘆號 → 後處理跟著改。"""
        try:
            if appraisal is not None and float(getattr(appraisal, "distress_level", 0.0) or 0.0) >= 0.5:
                return {"casual": 0.0}
            if not self._flag("mimic_enabled"):
                return {}
            hit = self.__dict__.get("_mimic_cache", {}).get((char.id, int(uid)))
            ov = post_overrides(usable(hit["state"], char), char) if hit else {}
            return {"habits": ov} if ov else {}
        except Exception:
            log.debug("mimic post failed", exc_info=True)
            return {}

    async def mimic_describe(self, char, uid: int) -> str:
        """給 /debug mimic：學了什麼、對方有哪些習慣、下一個多久會學（重新掃描，但不寫入）。"""
        try:
            rel = await self.ctx.rel.get(char.id, uid)
            res = await self._mimic_compute(char, uid, rel)
        except Exception as e:  # noqa: BLE001
            return f"讀取失敗：{e}"
        now = res["ts"]
        fam_need, days_need, mx = res["need"]
        lo, hi = float(self._b("casual_from", CASUAL_FROM)), float(self._b("casual_full", CASUAL_FULL))
        try:
            cas = casualness(rel, lo=lo, hi=hi, mult=float(_habit(char, "casual", 1.0)))
        except (TypeError, ValueError):
            cas = 0.0
        lines = [f"【模仿】{char.get('name', char.id)} × {uid}",
                 f"- 開關：mimic {'開' if self._flag('mimic_enabled') else '關'}、casual "
                 f"{'開' if self._flag('casual_enabled') else '關'}",
                 f"- mimicry {res['m']:.2f}；熟悉度 {float(rel.familiarity):.1f}（≥ {fam_need:.1f} 才會學）；最多學 {mx} 個",
                 f"- 越熟越隨便：{cas:.2f}（熟悉度 {lo:g} → {hi:g} 漸變；階段 {rel.stage}）"
                 + (f"；提示：{casual_hint(char, rel, lo=lo, hi=hi)}" if casual_hint(char, rel, lo=lo, hi=hi) else "")]
        have = res["state"].get("habits") or []
        if have:
            lines.append("- 已學會：" + "、".join(
                f"「{h['k']}」（{h.get('kind')}，{_ago(now, h.get('at'))}學的，對方最近一次用：{_ago(now, h.get('last'))}）"
                for h in have))
        else:
            lines.append("- 已學會：（還沒有）")
        sc = res["scan"]
        if sc is None:
            lines.append("- 還不夠熟，沒有掃描對方的訊息")
            return "\n".join(lines)
        freq = frequent(sc, min_count=int(self._b("mimic_min_count", 3)))
        lines.append(f"- 對方最近 {int(self._b('mimic_window_days', 30))} 天的 {sc['n']} 則訊息裡，常用的："
                     + ("、".join(f"{k}（{s['n']} 則/{s['days']} 天）" for k, s in
                                  sorted(freq, key=lambda x: -x[1]["n"])[:12]) or "（沒有）"))
        names = await self._mimic_names(char, uid, rel)
        skip = [k for k, s in freq if excluded(k, s["kind"], char, names)]
        if skip:
            lines.append("- 角色本來就有或不學：" + "、".join(skip))
        if res["cands"]:
            nxt = next((c["k"] for c in res["cands"] if not any(_overlap(c["k"], h["k"]) for h in have)), "")
            lines.append(f"- 下一個候選：{nxt or '（都學過了）'}")
        if res["days"] is not None:
            lines.append(f"- 上次學新的之後有聊 {res['days']} 天（要 {days_need:.1f} 天）")
        if res["adopted"]:
            lines.append(f"- 下次重掃時會學會：「{res['adopted']}」")
        if res["faded"]:
            lines.append("- 下次重掃時會忘掉：" + "、".join(res["faded"]))
        return "\n".join(lines)
