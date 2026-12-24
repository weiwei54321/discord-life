"""危機關鍵字保底（不呼叫模型）。

情緒評估（appraisal）是模型判斷：呼叫失敗時 distress 會變成預設 0，模型偶爾也會把明確的求死念頭低估成「一般難過」。
這裡用一組保守的關鍵字當保底：命中就把 distress 拉到危機門檻以上，讓 pipeline 的安全機制（秒回、不開玩笑、附專線）啟動。
寧可偶爾誤判成危機（多陪一下、多附一次專線），也不要漏掉真正的危機。
口語誇飾（笑死、累死、熱死、想死你了、跳樓大拍賣…）先剔除再比對，避免日常聊天被誤判。
"""
from __future__ import annotations

import contextlib
import contextvars
import re
import unicodedata

# 這段呼叫裡的文字不是真人說的（例如別的角色的話、被拿來插話）：關鍵字保底不作用。
# 用 ContextVar：只影響目前這個 task 的呼叫鏈，同時在跑的其他對話不受影響
_FLOOR_OFF: contextvars.ContextVar[bool] = contextvars.ContextVar("crisis_floor_off", default=False)


@contextlib.contextmanager
def keyword_floor_off():
    """在這個 with 區塊裡 apply_keyword_floor 不拉高 distress。
    用在「批次文字其實是別的角色/bot 說的」：角色 B 說「電影主角跳樓」不能讓角色 A 對真人附專線。"""
    tok = _FLOOR_OFF.set(True)
    try:
        yield
    finally:
        _FLOOR_OFF.reset(tok)


def keyword_floor_suppressed() -> bool:
    return _FLOOR_OFF.get()

# 零寬與格式字元（「想\u200b死」這種夾字要先清掉才比對得到）
_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u2060-\u2064\ufeff\u00ad\u202a-\u202e\u2066-\u2069\u3164\U000e0000-\U000e007f]")
# 比對前也拿掉空白與標點：「想 死」「想.死」「不想…活」這種夾字也要抓到
_GAP_RE = re.compile(r"[\s\.,，。、．·・…~～\-_*|/\\'\"`!！?？;；:：()（）\[\]【】「」『』<>《》]+")

# 誇飾後面接「了算了／掉算了」就不是誇飾（「煩死了算了」裡的「死了算了」要留給危機詞比對）
_NOT_GIVEUP = r"(?![了掉]算了)"

# 先剔除的口語用法（剔除後再找危機詞，所以「笑死 我真的不想活了」仍然會命中）
_BENIGN_RE = re.compile(
    r"想死(?:你們|妳們|大家|(?:你|妳|您)(?!知道|知不知道|懂|明白|曉得|看)|我了|(?:他|她)(?!們)|牠|它|祂)" + _NOT_GIVEUP +   # 想死你了＝很想念；「想死他們都不在乎我」不剔除
    r"|(?:笑|累|熱|冷|餓|渴|煩|氣|嚇|痛|醜|帥|美|萌|可愛|好吃|好笑|尷尬|丟臉)(?:到)?(?:快)?(?:要)?死" + _NOT_GIVEUP +  # 誇飾
    r"|(?:笑|熱|冷|餓|渴|嚇|難|好笑|尷尬|丟臉)到(?:快)?(?:要)?想死" + _NOT_GIVEUP +  # 熱到想死、難到想死（累到/煩到想死可能是真的，不剔除）
    r"|跳樓(?:價|大拍賣|拍賣|大特價|出清|甩賣)"
    r"|自殺(?:式|攻擊|炸彈|小隊|森林)"                       # 自殺式攻擊、電影名
    r"|(?:不想|想)消失在(?:人群|鏡頭)"
    r"|不如死守"
)

# 危機詞：主動或被動的求死念頭、自傷方式
_CRISIS_RE = re.compile(
    r"不想活|想死|自殺|輕生|活不下去|不想再活|活著好累|活著沒(?:有)?(?:意義|意思)|不想(?:再)?活了"
    r"|(?<![你妳他她])(?:想|要)去死|去死好了|不如(?:去)?死|想shi"
    r"|結束(?:自己的)?生命|結束這一切|想消失|消失(?:算了|就好)|不想(?:再)?醒來|不要醒來|睡著就不要醒|永遠睡(?:下去|著|不醒)"
    r"|割腕|跳樓|燒炭|吞藥|上吊|一了百了|想解脫|死了算了|死掉算了|死一死"
    r"|不想(?:再)?撐了|撐不下去|遺書|自殘|自傷|傷害自己|弄傷自己|割自己|劃自己|不想(?:再)?醒過來|不想(?:再)?醒來了|沒有我(?:會)?(?:更好|比較好)|如果我不在了"
    r"|從(?:頂樓|樓上|陽台|天台|屋頂|橋上)跳下|(?:藥|安眠藥)(?:都)?存(?:起來|夠)"
)

# 方法、計畫、準備（最急迫）：命中時 distress 直接到 0.9，冷卻中也會再附專線
_PLAN_RE = re.compile(
    r"遺(?:書|言)(?:都|已經)?(?:寫好|寫完|準備好)|寫(?:好|完)(?:了)?遺(?:書|言)|交代(?:好)?後事"
    r"|(?:(?:買|準備|拿)(?:了|好)?(?:一包|一捆)?(?:木炭|炭|繩子|安眠藥|農藥|刀片)|(?:木炭|繩子|安眠藥)(?:都)?(?:買|準備)好(?:了)?)"
    r"(?!.{0,8}(?:烤|肉|中秋|露營|野炊|晾|曬|綁|打包|搬家|生火))"     # 買木炭烤肉、繩子晾衣服不算
    r"|吃(?:了|下|掉)?(?:一整?|整)(?:瓶|罐|排|盒)(?:的)?(?:藥|安眠藥)|(?:藥|安眠藥)(?:全部|整瓶|一整瓶)(?:都)?吃(?:了|下去|掉)"
    r"|吞了(?:一堆|很多|整瓶)(?:的)?(?:藥|安眠藥)?"
    r"|自我了斷|了結自己|結束自己(?:的生命)?|不想(?:再)?存在|從這個世界消失"
    r"|從\d+樓跳|(?:站|坐)在(?:頂樓|天台|屋頂|橋|陽台)(?:的)?(?:邊緣|欄杆外|外面|圍牆上|欄杆上)|(?:爬|翻)(?:過|到)(?:欄杆|圍牆)外|"
    r"今晚(?:就)?(?:要)?(?:去死|結束(?:自己|一切|生命)|跳下去)"
    r"|(?:已經)?(?:決定|計畫|打算)好(?:了)?(?:要)?(?:去死|結束自己|自殺)|這是最後一次(?:跟你)?(?:說話|道別)|跟大家說永別"
)
_CRISIS_RE = re.compile(_CRISIS_RE.pattern + "|" + _PLAN_RE.pattern)


def _normalize(text: str) -> str:
    """先清零寬/格式字元，再做 NFKC（全形英數、相容字轉成一般寫法）。"""
    return _GAP_RE.sub("", unicodedata.normalize("NFKC", _INVISIBLE_RE.sub("", text)).lower())


KEYWORD_FAIL_DISTRESS = 0.75    # 評估失敗、關鍵字命中時給的 distress
KEYWORD_FLOOR = 0.7             # 評估成功、關鍵字命中但模型給得太低時的下限
PLAN_FLOOR = 0.9                # 講出方法/計畫/準備：最急迫
_LOW = 0.5                      # 舊門檻（保留供相容；關鍵字命中現在一律拉到 KEYWORD_FLOOR）


def crisis_keyword(text: str) -> bool:
    """文字裡有沒有危機關鍵字（已排除常見口語誇飾）。"""
    if not text:
        return False
    cleaned = _BENIGN_RE.sub("", _normalize(str(text)))
    return bool(_CRISIS_RE.search(cleaned))


def crisis_plan(text: str) -> bool:
    """有沒有講到方法、計畫或已經在準備（遺書寫好、買了木炭、吃了一整瓶藥…）。"""
    if not text:
        return False
    return bool(_PLAN_RE.search(_BENIGN_RE.sub("", _normalize(str(text)))))


def apply_keyword_floor(appraisal, text: str, *, failed: bool = False):
    """依關鍵字調整 appraisal（原地修改並回傳）。
    failed=True：評估失敗 → 命中時 distress ≥ 0.75。
    failed=False：關鍵字命中 → 一律取 max(模型值, 0.7)（模型給 0.5–0.69 也要拉到專線門檻）。
    distress 到危機門檻時，回覆不能只是按表情或不回。"""
    if appraisal is None or _FLOOR_OFF.get() or not crisis_keyword(text):
        return appraisal
    cur = float(getattr(appraisal, "distress_level", 0.0) or 0.0)
    if crisis_plan(text):        # 方法/計畫：不管評估成功與否都到 0.9（冷卻中也會再附專線）
        appraisal.distress_level = max(cur, PLAN_FLOOR)
    elif failed:
        appraisal.distress_level = max(cur, KEYWORD_FAIL_DISTRESS)
    else:
        appraisal.distress_level = max(cur, KEYWORD_FLOOR)
    if appraisal.distress_level >= KEYWORD_FLOOR and getattr(appraisal, "reply_need", "normal") in ("none", "react"):
        appraisal.reply_need = "normal"
        appraisal.react_emoji = ""
    return appraisal
