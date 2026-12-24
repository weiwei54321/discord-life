"""防重複：找出角色最近常用的開頭／句型、已經講過的事，以及幾乎一樣的回覆。純函式，不呼叫模型。

只看「同一個對話範圍」（同一個私訊或同一個頻道）的角色訊息，不會把跟別人的對話內容帶進來。
"""
from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher

_MARK_RE = re.compile(r"\[\[[^\]]*\]\]|\[[^\]]*\]")          # 傳圖標記與 [貼圖：…] 標籤
_PUNCT_RE = re.compile(r"[\s，。！？、,.!?~～…:：;；「」『』()（）\-—\"'*_`]+")
_SPLIT_RE = re.compile(r"[\s，。！？、,.!?~～…]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ASK_AGAIN_RE = re.compile(r"再說一[次遍]|再講一[次遍]|重複一[次遍]|剛剛說什麼|剛剛說啥|你說什麼")

_INTERJ = tuple("欸誒哎唉啊喔哦嗯哈嘿哇蛤齁")

# 太常見、不能代表「某件事」的雙字詞
_COMMON = {"今天", "昨天", "昨晚", "早上", "下午", "晚上", "半夜", "剛剛", "所以", "因為", "一直", "突然", "結果",
           "還是", "有點", "覺得", "真的", "心情", "開心", "很好", "好多", "一個", "一堆", "現在", "超好", "只好",
           "什麼", "自己", "起來", "一下", "可以", "沒有", "不想", "想要", "時候"}

# 狀態 → 說過這些字就算「已經提過」
STATE_WORDS: dict[str, tuple[str, ...]] = {
    "hunger": ("餓", "想吃"), "sleepiness": ("睏", "想睡", "愛睏"), "sickness": ("不舒服", "頭痛", "感冒", "生病"),
    "soreness": ("痠痛", "好痠", "很痠"), "chilly": ("好冷", "很冷", "冷死"), "sweaty": ("好熱", "很熱", "熱死"),
    "stress": ("壓力",), "anxiety": ("焦慮",), "irritability": ("好煩", "很煩", "煩死", "煩躁"),
    "loneliness": ("寂寞", "孤單"), "boredom": ("無聊",),
}
STATE_ZH = {"hunger": "餓", "sleepiness": "睏", "sickness": "不舒服", "soreness": "痠痛", "chilly": "冷",
            "sweaty": "熱", "stress": "壓力大", "anxiety": "焦慮", "irritability": "煩", "loneliness": "寂寞",
            "boredom": "無聊"}


def clean(text: str) -> str:
    return _MARK_RE.sub("", text or "").strip()


def norm(text: str) -> str:
    return _PUNCT_RE.sub("", clean(text)).lower()


def lines_of(messages: list[str]) -> list[str]:
    """訊息 → 氣泡（一行一則），去掉空的。"""
    return [ln.strip() for m in messages for ln in clean(m).split("\n") if ln.strip()]


def _opener(line: str) -> str:
    head = next((p for p in _SPLIT_RE.split(line) if p), "")
    if head[:1] in _INTERJ:
        return head[0]
    return head if 0 < len(head) <= 4 else head[:2]


def common_openers(lines: list[str], *, last: int = 14, min_count: int = 3) -> list[str]:
    recent = lines[-last:]
    if len(recent) < 5:
        return []
    c = Counter(o for o in (_opener(x) for x in recent) if o)
    return [o for o, n in c.most_common(3) if n >= min_count and n / len(recent) >= 0.25]


def common_phrases(lines: list[str], *, ignore: tuple[str, ...] = (), min_count: int = 3,
                   nmin: int = 4, nmax: int = 8, limit: int = 3) -> list[str]:
    """在至少 min_count 則訊息裡出現過的片語（取最長的）。ignore：對方剛說的話、名字、口頭禪。"""
    c: Counter = Counter()
    for ln in lines:
        grams = set()
        for seg in _SPLIT_RE.split(ln):
            for n in range(nmin, nmax + 1):
                grams.update(seg[i:i + n] for i in range(len(seg) - n + 1))
        c.update(grams)
    cand = [(g, n) for g, n in c.items()
            if n >= min_count and _CJK_RE.search(g) and not any(g in s or (s and s in g) for s in ignore if s)]
    cand.sort(key=lambda x: (-len(x[0]), -x[1], x[0]))
    out: list[str] = []
    for g, _n in cand:
        if any(_overlap(g, o) for o in out):
            continue
        out.append(g)
        if len(out) >= limit:
            break
    return out


def _overlap(a: str, b: str) -> bool:
    return SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b)).size >= 3


def style_hint(messages: list[str], *, ignore: tuple[str, ...] = ()) -> str:
    """給提示詞的一句提醒；沒有重複的習慣就回空字串。"""
    lines = lines_of(messages)
    openers = [o for o in common_openers(lines) if o not in ignore]
    phrases = common_phrases(lines, ignore=ignore)
    parts = []
    if openers:
        parts.append("一直用「" + "」「".join(openers) + "」開頭")
    if phrases:
        parts.append("常說「" + "」「".join(phrases) + "」")
    if not parts:
        return ""
    return "你最近" + "，也".join(parts) + "。這次換個開頭、換個說法。"


def _bigrams(text: str) -> set[str]:
    out = set()
    for seg in re.findall(r"[\u4e00-\u9fff]+", text or ""):
        out.update(seg[i:i + 2] for i in range(len(seg) - 1))
    return out - _COMMON


def already_told(event_text: str, messages: list[str]) -> bool:
    """這件事是不是已經跟對方講過（同一則或相鄰兩則氣泡裡出現兩個以上的關鍵雙字詞）。"""
    key = _bigrams(event_text)
    if not key:
        return False
    lines = lines_of(messages)
    return any(len(key & _bigrams(" ".join(lines[i:i + 2]))) >= 2 for i in range(len(lines)))


def mark_told(events: list[str], messages: list[str]) -> list[str]:
    return [f"{e}（這件你已經跟他說過了，他沒問就別再提）" if already_told(e, messages) else e for e in events]


def told_states(dims: list[str], messages: list[str]) -> list[str]:
    """目前明顯的狀態裡，哪些最近已經說過 → 中文名稱。"""
    blob = "\n".join(lines_of(messages))
    return [STATE_ZH[d] for d in dims if d in STATE_WORDS and any(w in blob for w in STATE_WORDS[d])]


def asked_to_repeat(text: str) -> bool:
    return bool(_ASK_AGAIN_RE.search(text or ""))


def is_repeat(reply: str, messages: list[str], *, threshold: float = 0.82, min_len: int = 8) -> bool:
    """回覆整體或其中一則氣泡，跟最近說過的幾乎一樣。太短的（晚安、哈哈）不算。"""
    old_full = [n for n in (norm(m) for m in messages) if len(n) >= min_len]
    old_lines = [n for n in (norm(x) for x in lines_of(messages)) if len(n) >= min_len]
    full = norm(reply)
    if len(full) >= min_len and any(_ratio(full, o) >= threshold for o in old_full):
        return True
    strict = max(threshold, 0.9)
    return any(len(n) >= min_len and any(_ratio(n, o) >= strict for o in old_lines)
               for n in (norm(x) for x in lines_of([reply])))


def _ratio(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if min(len(a), len(b)) / max(len(a), len(b)) < 0.6:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()
