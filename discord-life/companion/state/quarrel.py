"""吵架與和好：relationships.tension（0..1）。

- 上升：使用者對「角色本人」明顯敵意/輕蔑（appraisal.directed_hostility 高且 valence 很負）；
  角色的難過/重要訊息被晾了好幾小時（`check_neglect`，proactive tick 呼叫）；承諾落空（`check_broken_promises`）；
  角色認真分享或問了一件事，對方只回「嗯」「喔」敷衍（`check_brushoff`，只有一點點失落，上限很低）。
- 下降：隨時間指數衰減（半衰期 = 4 + 44*grudge 小時，grudge 來自角色 yaml `temperament.grudge`，預設 0.4）；
  道歉/關心訊息（appraisal.apology 或關鍵字 + affection_delta>0）分段消氣：誠心道歉一次降一大段但不歸零，
  餘氣照時間衰減；短時間內連著道歉，後面幾次效果打折（不會「連說兩次對不起」就馬上沒事）。
- 道歉效果看記仇程度：同一句道歉，記仇高的角色剩下的氣比較多（`apology_keep`；grudge 0.4 時維持原本比例）。
- 角色自己的錯（`check_own_fault`，proactive tick 呼叫）：角色忘了關心對方之前提過、該追問的事（followup 過期很久
  沒問）。這不是對方的錯，所以 tension 不上升，而是記一筆「待道歉」，下一輪由角色主動道歉（`own_fault_hint`）。
  頻率很低（機率 + 每人至少隔 OWN_FAULT_GAP_DAYS 天）；對方難過或還在吵架時先不說，放太久就算了。
- 其他小失誤（讓角色犯的錯不只一種）：被糾正記錯的細節 → 自然承認（`slip_reaction`/`correction_hint`）；
  被說誤會意思 → 先確認對方的意思（`misread_hint`）；這兩種是回應對方，不限頻率。狀態很差時回得比較短，
  之後真的查得到那輪回得很敷衍，才低機率補一句解釋（`note_low_mood`/`take_curt_explain`，同一人 14 天最多一次）。
  主動失誤（忘了追問 + 冷淡後補解釋）加總 30 天最多 SLIP_MONTH_CAP 次（`slip_room`/`note_slip`）；
  說法輪流換（`next_variant`），不會每次同一套。危機中、關係太淺時不主動犯錯（呼叫端 human.py 把關）。
- 和好（event=cleared 且這次真的吵過）：TensionUpdate.reconciled 帶著起因，呼叫端據此讓信任暫時打折、
  記一條低重要度的事件記憶（見 behavior/human.py）。
- 安全：distress_level >= 0.5 時完全忽略 tension（角色保持溫暖），且不會上升；每日上升有上限；
  好感度有下限（見 relationship.AFFECTION_FLOOR），所以再怎麼吵也不會變成冷酷無情。
資料存在 relationships.tension / tension_at（schema v5）。對 prompt 一律用自然語言，不露數字。
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from .schedule import _raw, _tz

APOLOGY_RE = re.compile(r"對不起|抱歉|我錯了|是我不好|道歉|對不住|不該那樣|sorry", re.I)
CARING_RE = re.compile(r"別生氣|不要生氣|不氣|你還好嗎|還好嗎|抱抱|辛苦了|我在乎|很在意你|想你|愛你|謝謝你|乖")
SAD_RE = re.compile(r"難過|不開心|心情不好|好累|好煩|想哭|低落|不舒服|擔心|害怕|好怕|睡不著|拜託|"
                    r"想跟你說|有件事|聽我說|可以聊聊|壓力")

DAILY_RISE_CAP = 0.6
NEGLECT_HOURS = 4.0
NEGLECT_RISE = 0.12
NEGLECT_CEILING = 0.5       # 單靠被晾不會超過這個值
PROMISE_RISE = 0.10
PROMISE_GRACE_H = 36.0
DISTRESS_IGNORE = 0.5       # 安全：distress >= 此值 → 忽略 tension

# ---- 分段消氣 ----
SINCERE_KEEP = 0.3          # 誠心道歉：剩下原本的三成
CURT_KEEP = 0.6             # 敷衍的道歉：剩六成
REPEAT_WINDOW_S = 15 * 60   # 這段時間內又道歉 → 效果打折
REPEAT_SINCERE_KEEP = 0.6
REPEAT_CURT_KEEP = 0.85
CALM_AT = 0.15              # 低於這個值就算「氣消了」（style_hint 也不再有彆扭）
ZERO_AT = 0.05              # 道歉後剩這麼一點點就直接歸零
RECONCILE_MIN_PEAK = 0.3    # 這次氣到這個程度以上，和好才算一件值得記住的事
CAUSE_TEXT = {
    "hostile": "他說話很衝",
    "neglect": "你難過時傳的訊息被他晾了很久",
    "promise": "他答應你的事沒做到",
    "own_forgot": "你忘了關心他之前跟你說過的事",     # 角色自己的錯（不會讓 tension 上升，見 check_own_fault）
}

# ---- 角色自己的錯：忘了追問對方之前提過的事 ----
OWN_FAULT_GRACE_H = 48.0     # followup 過期超過這麼久還沒問 → 算是忘了
OWN_FAULT_MAX_AGE_D = 10.0   # 太久以前的就不翻舊帳了
OWN_FAULT_P = 0.25           # 每次發現時真的「想起來」的機率
OWN_FAULT_GAP_DAYS = 10.0    # 同一個人至少隔這麼久才會再有一次
OWN_FAULT_TTL_H = 72.0       # 待道歉放太久（對方一直在難過/吵架中）就算了

# ---- 被敷衍：角色認真分享/問了一件事，對方只回「嗯」「喔」 ----
BRUSHOFF_RISE = 0.05        # 一次的基礎上升量（再乘 0.5+grudge；連續兩次或角色講了一大段 ×1.8）
BRUSHOFF_CEILING = 0.25     # 單靠被敷衍不會超過這個值：只是有點失落，不是吵架
BRUSHOFF_MAX_AGE_H = 3.0    # 角色那句話已經超過這麼久 → 對方大概只是剛看到，不算
BRUSHOFF_BUSY_H = 2.0       # 對方這段時間內說過在忙/要睡 → 不算
BRUSHOFF_STRONG = 1.8

_MINIMAL_RE = re.compile(r"^(?:嗯|恩|喔|哦|噢|歐|好|ok|okay|k|kk|是喔|是哦|喔是喔|哦是哦|👍|👌|🆗)"
                         r"[\s。．.、，,～~！!…]*$", re.I)
_WARM_EMOJI = set("😂🤣😆😹😍🥰😘😻❤💕💖💗💞🧡💛💚💙💜🤍🥺😭🥹🤩👏🎉🙏😳🤭😮😱")
_CUSTOM_EMOJI_RE = re.compile(r"<a?:\w+:\d+>|\[表情[^\]]*\]")
CLOSING_RE = re.compile(r"晚安|掰|拜拜|bye|886|先睡|去睡|睡了|先去|先忙|去忙|再聊|明天見|下次聊|先這樣|回頭聊|晚點聊|等等聊",
                        re.I)
_QMARK_RE = re.compile(r"[?？]|嗎|呢")
_OPEN_Q_RE = re.compile(r"什麼|甚麼|怎麼|怎樣|為什麼|為啥|哪|幾|多少|如何|誰|啥|咋")
_REQUEST_RE = re.compile(r"記得|別忘|不要忘|早點|小心|快去|你先|幫我|一起|好不好|要不要|可以嗎|去吃|去睡|多喝|吃飯|休息")
_HEARTFELT_RE = re.compile(r"跟你說|告訴你|你看|終於|好開心|超開心|好難過|其實我|我一直|分享|想給你看|第一次|好想")
BUSY_RE = re.compile(r"在忙|很忙|好忙|忙死|上班|開會|上課|考試|在外面|開車|騎車|在路上|等等|晚點|待會|先睡|要睡|想睡|好睏|睏了|"
                     r"好累|累了|晚安|洗澡|掰")


def _clamp(x, lo=0.0, hi=1.0):
    return lo if x < lo else hi if x > hi else x


def _emoji_only(s: str) -> bool:
    """只有表情符號（含 Discord 自訂表情）；笑哭、愛心、感動這類有情緒的表情不算敷衍。"""
    s = (s or "").strip()
    if not s:
        return False
    rest = _CUSTOM_EMOJI_RE.sub("", s).strip()
    if not rest:
        return True
    if any(ch in _WARM_EMOJI for ch in rest):
        return False
    return all(unicodedata.category(ch) in ("So", "Sk", "Mn", "Cf", "Zs") for ch in rest)


def is_minimal_reply(text: str) -> bool:
    """整批訊息都是「嗯」「喔」「好」「ok」「👍」或單純表情這種極短回覆。"""
    lines = [x.strip() for x in (text or "").split("\n") if x.strip()]
    return bool(lines) and all(_MINIMAL_RE.match(x) or _emoji_only(x) for x in lines)


def brushoff_weight(char_turn: str) -> float:
    """角色上一輪說的話 → 被回「嗯」算不算敷衍：0 = 不算；1 = 一般；BRUSHOFF_STRONG = 角色講了一大段心裡話。

    - 太短、是道別（晚安/掰/先去忙）→ 不算
    - 是非題（「你吃飽了嗎」「要看嗎」）→「嗯」「好」就是答案，不算
    - 叮嚀/提議（「記得帶傘」「要不要一起」）→「好」是答應，不算
    - 分享一件事、或問開放式問題（「你今天過得怎樣」）→ 算
    """
    t = (char_turn or "").strip()
    if len(t) < 8 or CLOSING_RE.search(t):
        return 0.0
    bubbles = [b for b in t.split("\n") if b.strip()]
    q = next((b for b in reversed(bubbles) if _QMARK_RE.search(b)), "")
    if q:
        if not _OPEN_Q_RE.search(q):
            return 0.0
    else:
        if _REQUEST_RE.search(t) or len(t) < 12:
            return 0.0
    return BRUSHOFF_STRONG if (len(t) >= 40 or SAD_RE.search(t) or _HEARTFELT_RE.search(t)) else 1.0


@dataclass
class TensionUpdate:
    before: float = 0.0
    after: float = 0.0
    event: str = ""          # "" | rise | softened | cleared | ignored_distress | brushoff
    effective: float = 0.0   # 這一輪實際用於風格/時機的值（安全規則套用後）
    brushoff: int = 0        # 這輪被敷衍的程度：0 = 沒有；1 = 一般；2 = 連續兩次或角色講了一大段
    reconciled: str = ""     # 這輪和好了、而且之前真的吵過：起因（自然語言，給記憶用）；否則空字串
    peak: float = 0.0        # 和好時：這次吵架最高到多少（決定信任打折多少）


@dataclass
class BrushOff:
    level: int = 0           # 0 = 不算；1 = 一般；2 = 比較受傷
    streak: bool = False     # 連續兩次都被這樣回
    heartfelt: bool = False  # 角色上一輪講了一大段 / 心裡話
    before: float = 0.0
    after: float = 0.0
    why: str = ""            # level 0 時的原因（除錯用）


def grudge_of(char) -> float:
    t = _raw(_raw(char).get("temperament"))
    try:
        return _clamp(float(t.get("grudge", 0.4)))
    except (TypeError, ValueError):
        return 0.4


def half_life_hours(grudge: float) -> float:
    return 4.0 + 44.0 * _clamp(grudge)


def apology_keep(keep: float, grudge: float) -> float:
    """道歉後剩下的比例，依記仇程度調整：grudge 0.4 維持原值，0.9 約 1.5 倍（消得慢），0 約 0.6 倍。"""
    return _clamp(keep * (0.6 + _clamp(grudge)), 0.0, 0.95)


def effective(tension: float, distress: float = 0.0) -> float:
    """安全規則：對方狀態不好（distress >= 0.5）時完全忽略張力。"""
    return 0.0 if distress >= DISTRESS_IGNORE else _clamp(tension)


def describe_tension(t: float) -> str:
    """給關係描述（自然語言，無數字）。"""
    if t >= 0.6:
        return "你們剛吵過架，你還在氣頭上"
    if t >= 0.35:
        return "你們之前有點不愉快，你還在生他的氣"
    if t >= 0.15:
        return "你心裡還留著一點剛剛的小不爽"
    return ""


def style_hint(t: float) -> str:
    """給本輪回覆的風格提醒。"""
    if t >= 0.6:
        return ("你還在生對方的氣：只簡短、偏冷淡地回（像「嗯」「喔」「隨便你」這種程度），不主動找話題、不撒嬌、不用可愛語氣；"
                "但不要罵人、不要人身攻擊、不要說傷人的話。如果對方真心道歉或關心，可以慢慢軟化。")
    if t >= 0.35:
        return ("你還有點不開心：回得比平常短、比較冷淡，不主動延伸話題，也先不撒嬌；"
                "不要惡言相向，對方示好時可以給個台階。")
    if t >= 0.15:
        return "你心裡還有一點小彆扭，語氣比平常淡一點點就好，不用特別提。"
    return ""


_NO_SELF_PITY = "一兩句就好；不要過度自責，也不要讓對方反過來安慰你或跟你道歉。"
# 忘了追問的道歉：四種說法輪流用（同一個人連續兩次不會一樣），避免被認出套路
OWN_FAULT_HINTS = (
    "你突然想起來：{what}。這是你自己的疏忽，不是對方的錯。先回應對方說的，再自然地跟對方說聲抱歉、"
    "補問一下後續，" + _NO_SELF_PITY,
    "你剛好想到：{what}。這是你自己的疏忽。這次不用正式道歉：先回應對方說的，再很隨口地補問，"
    "像「欸對了 上次那個後來怎樣？我居然忘了問」，自嘲一下帶過，" + _NO_SELF_PITY,
    "{what}。這是你自己的疏忽，你有點在意。先回應對方說的，然後直接關心後續，"
    "最後輕輕補一句像「這麼晚才問 歹勢」就好，" + _NO_SELF_PITY,
    "{what}，這是你自己的疏忽。如果對方現在聊的接得上，就順著話題帶過去，像「說到這個 我才想到你上次那個…後來呢？"
    "之前忘了問」；接不上就等回應完對方再問，" + _NO_SELF_PITY,
)
OWN_FAULT_HINT = OWN_FAULT_HINTS[0]      # 相容舊名稱


# 太日常的關鍵詞：單獨出現不代表在聊那件事（判斷 followup 是不是已經聊過時用）
_FOLLOWUP_WEAK_KW = frozenset("工作 上班 下班 今天 明天 昨天 心情 生活 事情 問題 東西 朋友 家人 吃飯 休息 睡覺 天氣 最近 時間".split())


def followup_mentioned(mem: dict, text: str) -> bool:
    """這則訊息是不是在聊這條 followup 的事。沿用記憶的 mentioned_in 啟發式，再放寬一點：
    對方自己報告結果時常常只講一個詞（「面試上了！」），所以不太籠統的關鍵詞單獨命中也算。
    寧可多判成「聊過了」：誤判的代價只是少道歉一次。"""
    from companion.memory.retrieve import mentioned_in
    from companion.memory.store import parse_keywords
    t = str(text or "").lower()
    if not t.strip():
        return False
    kws = [k.strip().lower() for k in parse_keywords(mem.get("keywords")) if k.strip()]
    if any(len(k) >= 2 and k not in _FOLLOWUP_WEAK_KW and k in t for k in kws):
        return True
    content = " ".join(str(mem.get(k) or "") for k in ("content", "followup_question"))
    return mentioned_in({"content": content, "keywords": kws}, t)


def own_fault_hint(what: str, variant: int = 0) -> str:
    if not what:
        return ""
    return OWN_FAULT_HINTS[variant % len(OWN_FAULT_HINTS)].format(what=what)


# ---------------------------------------------------------------- 其他小失誤
# 1) 記錯細節被糾正、2) 誤會意思：都是「回應對方」，不受主動失誤的頻率上限限制。
_MISREAD_RE = re.compile(
    r"不是(?:那個|這個|那種|這種|這樣的)意思|你誤會(?:了|我|啦)?|誤會我(?:的意思)?|你(?:會錯意|想歪|理解錯)|"
    r"你搞錯我的意思|我沒有那個意思")
_CORRECTION_RE = re.compile(
    r"你(?:記|搞|弄|講|說|聽|看)錯|(?:記|搞|弄)錯了?(?:啦|吧|喔|欸|耶|哦)|"
    r"不是啦[，,\s~～]*(?:是|叫)(?!因為|說|我太)|"
    r"是[^，。,！!?？\s]{1,10}才對|"
    r"我是說[^，。,]{1,12}不是|"
    r"^(?:不是|沒有)[^，。,！!?？\s]{1,10}[，,\s]+(?:是|叫)(?!因為)[^，。,]{1,10}|"
    r"(?:我)?(?:沒有|沒)(?:說過?|講過?)[^，。,]{0,10}(?:啦|欸|耶|喔)?[，,\s]+我是說")


def slip_reaction(text: str) -> str:
    """對方這句話是不是在糾正角色：'misread'（你誤會我的意思了）、'correction'（不是啦 是週四）、''（都不是）。
    誤會優先：「我不是那個意思」也會被當成句型裡的「不是…」。"""
    t = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not t or len(t) > 120:          # 太長的段落多半是在講別的事，不硬套
        return ""
    if _MISREAD_RE.search(t):
        return "misread"
    if _CORRECTION_RE.search(t):
        return "correction"
    return ""


CORRECTION_EXAMPLES = ("啊對 我記錯了", "喔對 是你說的那個才對", "欸對耶 我搞混了", "啊 我記成別的了")
CORRECTION_HINT = ("對方好像在糾正你剛剛講錯或記錯的細節（例如日期、人、地方）。如果真的是你弄錯：自然承認，"
                   "像「{ex}」，一句帶過就接著聊，之後以對方說的為準；不要過度道歉，也不要裝作沒記錯或硬拗。"
                   "如果其實不是在糾正你，就照平常回。")
MISREAD_EXAMPLES = ("喔喔 所以你是說…？", "啊 我理解錯了 你是指…嗎", "欸 那你的意思是？", "喔 我想歪了 你是說…對吧")
MISREAD_HINT = ("對方說你誤會他的意思了。先用一句話確認他真正想說的，像「{ex}」（把你理解的新版本講出來給他確認，"
                "或直接問），然後接著聊；不要辯解自己為什麼會誤會，也不要道歉一大串。")


def correction_hint(variant: int = 0) -> str:
    return CORRECTION_HINT.format(ex=CORRECTION_EXAMPLES[variant % len(CORRECTION_EXAMPLES)])


def correction_variety_hint(variant: int = 0) -> str:
    """已經有別的「承認記錯」提示時，只補一句讓說法有變化。"""
    return f"承認記錯時換個說法就好，像「{CORRECTION_EXAMPLES[variant % len(CORRECTION_EXAMPLES)]}」，不用每次都一樣。"


def misread_hint(variant: int = 0) -> str:
    return MISREAD_HINT.format(ex=MISREAD_EXAMPLES[variant % len(MISREAD_EXAMPLES)])


# 3) 心情不好時回得比較冷淡，之後補解釋
LOW_MOOD_WHY = {"sick": "身體不太舒服", "tired": "有點累", "irritable": "心情有點煩"}


def low_mood_reason(state) -> str:
    """角色現在狀態很差的原因（'sick'/'tired'/'irritable'），沒有 → ''。門檻刻意設高：只有真的很差才算。"""
    if state is None:
        return ""
    g = lambda k, d: float(getattr(state, k, d) if getattr(state, k, None) is not None else d)   # noqa: E731
    if g("sickness", 0.0) >= 0.5:
        return "sick"
    if g("energy", 0.7) < 0.2 or g("sleepiness", 0.2) >= 0.75:
        return "tired"
    if g("irritability", 0.1) >= 0.6 or g("stress", 0.2) >= 0.8:
        return "irritable"
    return ""


LOW_MOOD_HINT = ("你現在{why}，這輪回得比平常短一點、沒那麼有精神也沒關係；但不要兇對方，也不要把情緒丟給他。")
CURT_EXAMPLES = ("欸剛剛{why} 回得很敷衍 不是針對你", "剛剛回得好隨便 那時候{why}啦", "欸我剛剛是不是有點冷淡 {why} 不是你的問題",
                 "剛剛{why} 腦袋沒在線 回得很短")
CURT_EXPLAIN_HINT = ("你稍早回對方的時候{why}，回得很短、有點敷衍（你回的是「{reply}」）。這輪先回應對方現在說的，"
                     "再順口補一句解釋，像「{ex}」，輕描淡寫一句就好；不要過度道歉或自責，不要討安慰，"
                     "也不要讓對方反過來安慰你或跟你道歉。")


def low_mood_hint(why: str) -> str:
    return LOW_MOOD_HINT.format(why=LOW_MOOD_WHY.get(why, "有點累")) if why else ""


def curt_explain_hint(why: str, reply: str, variant: int = 0) -> str:
    w = LOW_MOOD_WHY.get(why, "有點累")
    ex = CURT_EXAMPLES[variant % len(CURT_EXAMPLES)].format(why=w)
    return CURT_EXPLAIN_HINT.format(why=w, reply=str(reply or "")[:30], ex=ex)


# 主動失誤（忘了追問、冷淡後補解釋）加總的頻率上限：30 天內最多 SLIP_MONTH_CAP 次，兩次至少隔 SLIP_MIN_GAP_D 天
SLIP_WINDOW_D = 30.0
SLIP_MONTH_CAP = 2
SLIP_MIN_GAP_D = 7.0
CURT_GAP_D = 14.0              # 冷淡後補解釋：同一個人每 14 天最多一次
CURT_EXPLAIN_P = 0.3           # 真的回得很敷衍之後，會補解釋的機率
CURT_MAX_CHARS = 20            # 一整輪加起來不超過這麼多字才算「回得很短」
CURT_MIN_USER_CHARS = 6        # 對方那句要有點內容（對方只回「嗯」，角色回短很正常）
CURT_WINDOW_H = 24.0           # 超過這麼久就不提了


MAKEUP_HINT = "對方剛剛誠心道歉/示好，你的氣消了：用自己的方式自然地軟化，像「好啦原諒你」這種感覺，簡短就好，不要長篇大論。"
SOFTEN_HINT = "對方有表達善意，你的氣消了一些：語氣稍微軟下來，但還沒完全釋懷也沒關係。"
BRUSHOFF_HINT = ("你剛剛很認真跟對方分享（或問）了一件事，他只回了一個字，你心裡有一點點失落。"
                 "回短一點，或輕輕問一句「你在忙喔」；不要明講生氣，也不要討拍、質問或說教。")
BRUSHOFF_HINT_STRONG = ("你剛剛很用心跟對方講了一段（或他已經連著兩次都只回一個字），你有點受傷。"
                        "這次回得比平常短、淡一點，或輕輕問一句「你在忙喔」「是不是不想聊這個」；"
                        "不要明講生氣，也不要討拍、質問或說教。他之後認真回你，你就自然恢復。")


def brushoff_hint(level: int) -> str:
    """被敷衍的那一輪給的提醒（自然語言、不露數字）；level 0 → 空字串。"""
    if level <= 0:
        return ""
    return BRUSHOFF_HINT_STRONG if level >= 2 else BRUSHOFF_HINT


def plan_with_tension(plan: str, t: float, rng) -> str:
    """tension 高時回覆更短（deep→normal；normal→short 看機率）。t==0 不動 rng。"""
    if t < 0.35:
        return plan
    if plan == "deep":
        plan = "normal"
    if plan == "normal" and rng.random() < (0.6 if t >= 0.6 else 0.35):
        plan = "short"
    return plan


class TensionEngine:
    def __init__(self, db, clock, cfg=None, enabled: Optional[bool] = None):
        self.db = db
        self.clock = clock
        self.cfg = cfg
        if enabled is None:
            try:
                enabled = bool(cfg.behavior.get("quarrel_enabled", True))
            except Exception:
                enabled = True
        self.enabled = enabled

    # ---------- 存取 ----------
    async def _ensure(self, cid: str, uid: int) -> None:
        await self.db.execute(
            "INSERT OR IGNORE INTO relationships(character_id,user_id,affection,trust,familiarity,longing,stage,"
            "nickname,last_interaction_at,msg_count) VALUES (?,?,20,20,5,0,'stranger','',0,0)", (cid, uid))

    async def current(self, char, uid: int) -> float:
        """衰減後的 tension（會寫回）。沒啟用 → 0。"""
        if not self.enabled:
            return 0.0
        cid = _raw(char)["id"]
        row = await self.db.fetchone(
            "SELECT tension, tension_at FROM relationships WHERE character_id=? AND user_id=?", (cid, uid))
        if not row or not row.get("tension"):
            return 0.0
        now = self.clock.now()
        t = float(row["tension"])
        at = float(row["tension_at"] or now)
        dt_h = max(0.0, (now - at) / 3600.0)
        if dt_h > 0:
            t *= 0.5 ** (dt_h / half_life_hours(grudge_of(char)))
        if t < 0.02:
            t = 0.0
            await self.db.execute("DELETE FROM kv WHERE key=?", (f"tensioncause:{cid}:{uid}",))   # 自己淡掉了，不算和好
        if abs(t - float(row["tension"])) > 0.005 or t == 0.0:
            await self.db.execute(
                "UPDATE relationships SET tension=?, tension_at=? WHERE character_id=? AND user_id=?",
                (t, now, cid, uid))
        return t

    async def set(self, char, uid: int, value: float) -> float:
        cid = _raw(char)["id"]
        v = _clamp(float(value))
        await self._ensure(cid, uid)
        await self.db.execute("UPDATE relationships SET tension=?, tension_at=? WHERE character_id=? AND user_id=?",
                              (v, self.clock.now(), cid, uid))
        return v

    async def bump(self, char, uid: int, amount: float, *, ceiling: float = 1.0) -> float:
        cur = await self.current(char, uid)
        if cur >= ceiling and amount > 0:
            return cur
        return await self.set(char, uid, min(ceiling, cur + amount) if amount > 0 else max(0.0, cur + amount))

    async def _note_cause(self, cid: str, uid: int, cause: str, level: float) -> None:
        """記下這次為什麼不開心、最高到多少（和好時寫記憶用）。"""
        key = f"tensioncause:{cid}:{uid}"
        row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
        d = {}
        if row:
            try:
                d = json.loads(row["value"]) or {}
            except Exception:
                d = {}
        if level >= float(d.get("peak", 0.0)):
            d.update(cause=cause, peak=float(level))
        d["at"] = self.clock.now()
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (key, json.dumps(d)))

    async def _pop_cause(self, cid: str, uid: int) -> dict:
        key = f"tensioncause:{cid}:{uid}"
        row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
        if not row:
            return {}
        await self.db.execute("DELETE FROM kv WHERE key=?", (key,))
        try:
            d = json.loads(row["value"])
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    async def _apology_repeat(self, cid: str, uid: int) -> bool:
        """這次道歉是不是緊接著上一次（REPEAT_WINDOW_S 內）；順便記下這次的時間。"""
        key = f"tensionapol:{cid}:{uid}"
        now = self.clock.now()
        row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (key, str(now)))
        try:
            return bool(row) and now - float(row["value"]) < REPEAT_WINDOW_S
        except (TypeError, ValueError):
            return False

    async def _daily_room(self, cid: str, uid: int, want: float) -> float:
        """今日剩餘可上升量（DAILY_RISE_CAP）；回傳實際可加的量並記帳。"""
        today = datetime.fromtimestamp(self.clock.now(), _tz({})).date().isoformat()
        key = f"tensionrise:{cid}:{uid}"
        row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
        used = 0.0
        if row:
            try:
                d = json.loads(row["value"])
                if d.get("date") == today:
                    used = float(d.get("used", 0.0))
            except Exception:
                pass
        give = max(0.0, min(want, DAILY_RISE_CAP - used))
        if give > 0:
            await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)",
                                  (key, json.dumps({"date": today, "used": used + give})))
        return give

    # ---------- 每則訊息 ----------
    async def on_appraisal(self, char, uid: int, appraisal, text: str = "") -> TensionUpdate:
        if not self.enabled:
            return TensionUpdate()
        cid = _raw(char)["id"]
        before = await self.current(char, uid)
        distress = float(getattr(appraisal, "distress_level", 0.0) or 0.0)
        up = TensionUpdate(before=before, after=before)
        if distress >= DISTRESS_IGNORE:
            after = before * 0.7                         # 對方狀態不好：不上升、順便讓氣消一點
            if before > 0:
                await self.set(char, uid, after)
            up.after, up.event, up.effective = after, "ignored_distress", 0.0
            return up
        g = grudge_of(char)
        sens = 0.5 + g                                   # 0.5..1.5
        hostility = float(getattr(appraisal, "directed_hostility", 0.0) or 0.0)
        valence = float(getattr(appraisal, "valence_impact", 0.0) or 0.0)
        intensity = float(getattr(appraisal, "intensity", 0.0) or 0.0)
        aff = float(getattr(appraisal, "affection_delta", 0.0) or 0.0)
        hostile = hostility >= 0.3 and valence <= -0.3
        apol = bool(getattr(appraisal, "apology", False)) or bool(APOLOGY_RE.search(text or ""))
        caring = aff > 0 and (bool(CARING_RE.search(text or "")) or apol)
        after, event = before, ""
        if hostile:
            want = (0.15 + 0.35 * hostility) * sens * (0.5 + 0.5 * intensity)
            give = await self._daily_room(cid, uid, want)
            after = _clamp(before + give)
            event = "rise" if give > 0 else ""
            if give > 0:
                await self._note_cause(cid, uid, "hostile", after)
        elif apol and before > 0:
            sincere = (aff > 0 or intensity >= 0.3 or len((text or "").strip()) >= 10
                       or len(APOLOGY_RE.findall(text or "")) >= 2)
            repeat = await self._apology_repeat(cid, uid)
            if sincere:      # 分段消氣：一次降一大段，但不會一句話就歸零
                keep = REPEAT_SINCERE_KEEP if repeat else SINCERE_KEEP
            else:
                keep = REPEAT_CURT_KEEP if repeat else CURT_KEEP
            after = before * apology_keep(keep, g)      # 記仇的角色消得慢一點
            if after < ZERO_AT:
                after = 0.0
            if before >= CALM_AT:
                event = "cleared" if (sincere and after < CALM_AT) else "softened"
        elif caring and before > 0:
            after = max(before - 0.25, before * 0.4)
            if after < ZERO_AT:
                after = 0.0
            event = "softened" if before >= CALM_AT else ""
        if after != before:
            await self.set(char, uid, after)
        if event == "cleared":
            cause = await self._pop_cause(cid, uid)
            peak = max(float(cause.get("peak", 0.0) or 0.0), before)
            if peak >= RECONCILE_MIN_PEAK:
                up.reconciled = CAUSE_TEXT.get(str(cause.get("cause") or ""), "一些小事")
                up.peak = peak
        up.after, up.event = after, event
        up.effective = effective(after, distress)
        return up

    # ---------- proactive tick 的檢查 ----------
    async def check_neglect(self, char, uid: int) -> bool:
        """角色最後的 DM 訊息是難過/重要的內容，且對方好幾小時都沒回 → tension 小幅上升（每則只算一次）。"""
        if not self.enabled:
            return False
        cid = _raw(char)["id"]
        rows = await self.db.fetchall(
            "SELECT id, role, content, created_at FROM messages WHERE character_id=? AND scope_key=? "
            "ORDER BY id DESC LIMIT 6", (cid, f"dm:{uid}"))
        if not rows or rows[0]["role"] != "assistant":
            return False
        last = rows[0]
        if self.clock.now() - last["created_at"] < NEGLECT_HOURS * 3600.0:
            return False
        if not any(r["role"] == "user" for r in rows) or not SAD_RE.search(last["content"] or ""):
            return False
        key = f"tension_neglect:{cid}:{uid}"
        seen = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
        if seen and seen["value"] == str(last["id"]):
            return False
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (key, str(last["id"])))
        t = await self.bump(char, uid, NEGLECT_RISE * (0.5 + grudge_of(char)), ceiling=NEGLECT_CEILING)
        await self._note_cause(cid, uid, "neglect", t)
        return True

    async def check_broken_promises(self, char, uid: int) -> int:
        """承諾（category=promise、有 due_at）過期超過寬限期仍沒完成 → tension 小幅上升（每條只算一次）。"""
        if not self.enabled:
            return 0
        cid = _raw(char)["id"]
        try:
            rows = await self.db.fetchall(
                "SELECT id FROM memories WHERE character_id=? AND subject_user_id=? AND category='promise' "
                "AND superseded_by IS NULL AND due_at IS NOT NULL AND due_at<? AND COALESCE(followup_done,0)=0 "
                "ORDER BY due_at DESC LIMIT 3", (cid, uid, self.clock.now() - PROMISE_GRACE_H * 3600.0))
        except Exception:
            return 0
        n = 0
        for r in rows:
            key = f"tension_promise:{r['id']}"
            if await self.db.fetchone("SELECT 1 AS x FROM kv WHERE key=?", (key,)):
                continue
            await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (key, "1"))
            t = await self.bump(char, uid, PROMISE_RISE * (0.5 + grudge_of(char)), ceiling=NEGLECT_CEILING)
            await self._note_cause(cid, uid, "promise", t)
            n += 1
        return n

    async def check_own_fault(self, char, uid: int, rng) -> str:
        """角色自己忘了追問對方之前提過的事（followup 過期超過 OWN_FAULT_GRACE_H 小時沒問）→ 偶爾記一筆待道歉。
        回傳想起來的事（空字串 = 這次沒有）。不動 tension：這是角色的錯，不是對方的。"""
        if not self.enabled:
            return ""
        cid = _raw(char)["id"]
        now = self.clock.now()
        key = f"ownfault:{cid}:{uid}"
        try:
            row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
            d = json.loads(row["value"]) if row else {}
        except Exception:
            d = {}
        at = float(d.get("at") or 0)
        if (d.get("pending") and now - at <= OWN_FAULT_TTL_H * 3600.0) or now - at < OWN_FAULT_GAP_DAYS * 86400.0:
            return ""
        if not await self.slip_room(cid, uid):            # 所有主動失誤加總的上限
            return ""
        try:
            rows = await self.db.fetchall(
                "SELECT id, content, followup_question FROM memories WHERE character_id=? AND subject_user_id=? "
                "AND COALESCE(category,'')!='promise' AND superseded_by IS NULL AND due_at IS NOT NULL "
                "AND due_at<? AND due_at>? AND COALESCE(followup_done,0)=0 ORDER BY due_at DESC LIMIT 1",
                (cid, uid, now - OWN_FAULT_GRACE_H * 3600.0, now - OWN_FAULT_MAX_AGE_D * 86400.0))
        except Exception:
            return ""
        if not rows:
            return ""
        r = rows[0]
        if await self._followup_settled(cid, uid, r["id"]):      # 早就聊過這件事了：不算忘了
            return ""
        seen = f"ownfault_seen:{r['id']}"
        if await self.db.fetchone("SELECT 1 AS x FROM kv WHERE key=?", (seen,)):
            return ""
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (seen, "1"))   # 每條只擲一次
        if rng.random() >= OWN_FAULT_P:
            return ""
        what = f"對方之前跟你說過「{str(r['content'] or '')[:40]}」，你本來想問後續，結果忘了問"
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (key, json.dumps(
            {"pending": 1, "at": now, "what": what, "mid": r["id"]}, ensure_ascii=False)))
        await self.note_slip(cid, uid, "own_fault")      # 記下就先佔掉額度（沒說出口也算，寧可少不要多）
        return what

    async def _followup_settled(self, cid: str, uid: int, mid, extra_text: str = "") -> bool:
        """這條 followup 是不是已經不用道歉了：已標成問過、記憶被取代或刪掉，或建立之後雙方的訊息裡
        已經聊過這件事（關鍵詞或內容雙字比對，見 followup_mentioned）。查詢失敗時當作已解決（寧可不道歉）。"""
        try:
            m = await self.db.fetchone(
                "SELECT content, keywords, followup_question, followup_done, superseded_by, created_at "
                "FROM memories WHERE id=?", (mid,))
        except Exception:
            return True
        if not m or int(m.get("followup_done") or 0) or m.get("superseded_by") is not None:
            return True
        if extra_text and followup_mentioned(m, extra_text):       # 這輪對方正好在講這件事
            return True
        try:
            rows = await self.db.fetchall(
                "SELECT content FROM messages WHERE character_id=? AND created_at>? AND deleted_at IS NULL "
                "AND ((role='user' AND author_id=?) OR (role='assistant' AND scope_key=?)) "
                "ORDER BY id DESC LIMIT 300", (cid, float(m.get("created_at") or 0), uid, f"dm:{uid}"))
        except Exception:
            return True
        return any(followup_mentioned(m, r.get("content") or "") for r in rows)

    async def take_own_fault(self, char, uid: int, text: str = "") -> str:
        """下一輪要主動道歉的事（取出後清掉待道歉，並把那條 followup 當作問過了）；沒有 → 空字串。
        text = 這輪對方傳來的話（選填）：對方正好在講這件事也作廢。"""
        if not self.enabled:
            return ""
        cid = _raw(char)["id"]
        key = f"ownfault:{cid}:{uid}"
        row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
        if not row:
            return ""
        try:
            d = json.loads(row["value"]) or {}
        except Exception:
            return ""
        if not d.get("pending"):
            return ""
        now = self.clock.now()
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)",
                              (key, json.dumps({"at": now}, ensure_ascii=False)))   # 只留時間，算冷卻
        if now - float(d.get("at") or 0) > OWN_FAULT_TTL_H * 3600.0:
            return ""
        # 取出時重查：記下待道歉之後，可能已經主動追問過（followup_done），或對方自己講了結果、角色也回過了
        # → 作廢，不道歉（冷卻照樣算）
        if d.get("mid") is not None and await self._followup_settled(cid, uid, d["mid"], text):
            return ""
        if d.get("mid") is not None:
            try:
                await self.db.execute("UPDATE memories SET followup_done=1 WHERE id=?", (d["mid"],))
            except Exception:
                pass
        return str(d.get("what") or "")

    async def check_brushoff(self, char, uid: int, text: str) -> BrushOff:
        """對方用「嗯」「喔」「👍」回了角色剛剛認真分享/問的事 → tension 小幅上升（上限 BRUSHOFF_CEILING；
        每則角色訊息只算一次）。只看私訊。呼叫端負責：伺服器、distress、陌生人、深夜、功能開關。"""
        if not self.enabled:
            return BrushOff(why="disabled")
        if not is_minimal_reply(text):
            return BrushOff(why="not_minimal")
        cid = _raw(char)["id"]
        rows = await self.db.fetchall(
            "SELECT id, role, content, created_at FROM messages WHERE character_id=? AND scope_key=? "
            "ORDER BY id DESC LIMIT 24", (cid, f"dm:{uid}"))
        i, now_users = 0, []
        while i < len(rows) and rows[i]["role"] == "user":       # 這批（可能還有前面沒被回的幾則）
            now_users.append(rows[i])
            i += 1
        turn = []
        while i < len(rows) and rows[i]["role"] == "assistant":  # 角色上一輪（一個氣泡一列）
            turn.append(rows[i])
            i += 1
        prev_users = []
        while i < len(rows) and rows[i]["role"] == "user":       # 再上一批對方說的
            prev_users.append(rows[i])
            i += 1
        if not turn:
            return BrushOff(why="no_turn")
        if any(not is_minimal_reply(r["content"] or "") for r in now_users):
            return BrushOff(why="not_minimal")
        now = self.clock.now()
        if now - float(turn[0]["created_at"] or 0) > BRUSHOFF_MAX_AGE_H * 3600.0:
            return BrushOff(why="old")
        recent = [r for r in rows if r["role"] == "user" and now - float(r["created_at"] or 0) <= BRUSHOFF_BUSY_H * 3600]
        if any(BUSY_RE.search(r["content"] or "") for r in recent) or BUSY_RE.search(text or ""):
            return BrushOff(why="busy")
        weight = brushoff_weight("\n".join(r["content"] or "" for r in reversed(turn)))
        if weight <= 0:
            return BrushOff(why="not_a_share")
        key = f"tension_brushoff:{cid}:{uid}"
        seen = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
        if seen and seen["value"] == str(turn[0]["id"]):
            return BrushOff(why="seen")
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (key, str(turn[0]["id"])))
        streak = bool(prev_users) and all(is_minimal_reply(r["content"] or "") for r in prev_users)
        heartfelt = weight > 1.0
        level = 2 if (streak or heartfelt) else 1
        before = await self.current(char, uid)
        amount = BRUSHOFF_RISE * (0.5 + grudge_of(char)) * (BRUSHOFF_STRONG if level >= 2 else 1.0)
        after = await self.bump(char, uid, amount, ceiling=BRUSHOFF_CEILING)
        return BrushOff(level=level, streak=streak, heartfelt=heartfelt, before=before, after=after)

    # ---------- 其他小失誤 ----------
    async def _kv_json(self, key: str, default):
        try:
            row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
            return json.loads(row["value"]) if row else default
        except Exception:
            return default

    async def _slips(self, cid: str, uid: int) -> list:
        now = self.clock.now()
        d = await self._kv_json(f"slips:{cid}:{uid}", [])
        if not isinstance(d, list):
            return []
        return [x for x in d if isinstance(x, dict) and now - float(x.get("at") or 0) <= SLIP_WINDOW_D * 86400.0]

    async def slip_room(self, cid: str, uid: int, *, kind: str = "", gap_days: float = 0.0) -> bool:
        """還能不能再犯一次主動的小失誤：30 天內總數未滿、離上一次夠久、同一種也夠久。"""
        now = self.clock.now()
        xs = await self._slips(cid, uid)
        if len(xs) >= SLIP_MONTH_CAP:
            return False
        if any(now - float(x.get("at") or 0) < SLIP_MIN_GAP_D * 86400.0 for x in xs):
            return False
        if kind and gap_days and any(x.get("kind") == kind and now - float(x.get("at") or 0) < gap_days * 86400.0
                                     for x in xs):
            return False
        return True

    async def note_slip(self, cid: str, uid: int, kind: str) -> None:
        xs = await self._slips(cid, uid)
        xs.append({"at": self.clock.now(), "kind": kind})
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)",
                              (f"slips:{cid}:{uid}", json.dumps(xs[-10:], ensure_ascii=False)))

    async def next_variant(self, char, uid: int, kind: str) -> int:
        """同一種失誤的說法輪流換：每次 +1（不擲骰，所以連續兩次一定不一樣，也不會動到共用的 rng）。"""
        cid = _raw(char)["id"]
        key = f"slipvar:{kind}:{cid}:{uid}"
        try:
            row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
            n = int(row["value"]) if row else 0
        except Exception:
            n = 0
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (key, str(n + 1)))
        return n

    async def note_low_mood(self, char, uid: int, why: str) -> None:
        """角色現在狀態很差：記下開始的時間（已經有一筆還沒過期就不蓋掉，之後從最早那則回覆開始找）。"""
        if not self.enabled or not why:
            return
        cid = _raw(char)["id"]
        key = f"lowmood:{cid}:{uid}"
        now = self.clock.now()
        d = await self._kv_json(key, {})
        if isinstance(d, dict) and d.get("at") and now - float(d["at"]) <= CURT_WINDOW_H * 3600.0:
            return
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)",
                              (key, json.dumps({"at": now, "why": why}, ensure_ascii=False)))

    async def _curt_reply(self, cid: str, uid: int, since: float) -> str:
        """since 之後，角色有沒有哪一輪回得很短（整輪 <= CURT_MAX_CHARS 字），而對方那句其實有內容。
        有 → 回傳那輪的內容（可驗證：真的在訊息紀錄裡）；沒有 → ''。"""
        try:
            rows = await self.db.fetchall(
                "SELECT role, content FROM messages WHERE character_id=? AND scope_key=? AND created_at>=? "
                "AND deleted_at IS NULL ORDER BY id ASC LIMIT 60", (cid, f"dm:{uid}", since - 1800.0))
        except Exception:
            return ""
        i, user_text = 0, ""
        while i < len(rows):
            if rows[i]["role"] == "user":
                user_text = ""
                while i < len(rows) and rows[i]["role"] == "user":
                    user_text += str(rows[i]["content"] or "")
                    i += 1
                continue
            turn = []
            while i < len(rows) and rows[i]["role"] == "assistant":
                turn.append(str(rows[i]["content"] or ""))
                i += 1
            reply = " ".join(turn).strip()
            if (user_text and len(user_text.strip()) >= CURT_MIN_USER_CHARS and not is_minimal_reply(user_text)
                    and not CLOSING_RE.search(user_text) and 0 < len(reply.replace(" ", "")) <= CURT_MAX_CHARS):
                return reply
        return ""

    async def take_curt_explain(self, char, uid: int, rng) -> dict:
        """狀態變好之後：之前狀態差的時候真的有回得很敷衍 → 低機率補一句解釋。每筆紀錄只擲一次。
        回傳 {"why","reply"}（空 dict = 這次沒有）。呼叫端負責：私訊、危機、關係太淺、對方難過。"""
        if not self.enabled:
            return {}
        cid = _raw(char)["id"]
        key = f"lowmood:{cid}:{uid}"
        d = await self._kv_json(key, {})
        if not isinstance(d, dict) or not d.get("at"):
            return {}
        now = self.clock.now()
        at = float(d["at"])
        if now - at > CURT_WINDOW_H * 3600.0:
            await self.db.execute("DELETE FROM kv WHERE key=?", (key,))
            return {}
        reply = await self._curt_reply(cid, uid, at)
        await self.db.execute("DELETE FROM kv WHERE key=?", (key,))
        if not reply:
            return {}
        if not await self.slip_room(cid, uid, kind="curt", gap_days=CURT_GAP_D):
            return {}
        own = await self._kv_json(f"ownfault:{cid}:{uid}", {})
        if isinstance(own, dict) and own.get("pending"):       # 還有一筆忘了追問沒道歉：一次只犯一種錯
            return {}
        if rng.random() >= CURT_EXPLAIN_P:
            return {}
        await self.note_slip(cid, uid, "curt")
        return {"why": str(d.get("why") or "tired"), "reply": reply}
