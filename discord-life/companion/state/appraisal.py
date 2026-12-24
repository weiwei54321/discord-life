"""情緒評估：每輪一次 JSON 呼叫（module B）。失敗一律回預設 Appraisal(reply_need='normal')，
但危機關鍵字命中時 distress 會被保底拉高（crisis.py）。"""
from __future__ import annotations

import re

from companion.types import Appraisal

from .crisis import apply_keyword_floor
from .schedule import _raw

REPLY_NEEDS = ("none", "react", "short", "normal", "deep")
TOOL_KINDS = ("calc", "search", "fetch", "document")

import logging
_log = logging.getLogger(__name__)

SCHEMA = {
    "name": "appraisal",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "reply_need": {"type": "string", "enum": list(REPLY_NEEDS)},
            "react_emoji": {"type": "string"},
            "valence_impact": {"type": "number"},
            "intensity": {"type": "number"},
            "user_emotion": {"type": "string"},
            "distress_level": {"type": "number"},
            "affection_delta": {"type": "number"},
            "retrieval_query": {"type": "string"},
            "needs_tool": {"type": "boolean"},
            "tool_kinds": {"type": "array", "items": {"type": "string", "enum": list(TOOL_KINDS)}},
            "topics": {"type": "array", "items": {"type": "string"}},
            "memory_correction": {"type": "boolean"},
            "correction_hint": {"type": "string"},
            "directed_hostility": {"type": "number"},
            "apology": {"type": "boolean"},
            "seeks_agreement": {"type": "boolean"},
            "opinion_topic": {"type": "string"},
        },
        "required": ["reply_need", "react_emoji", "valence_impact", "intensity", "user_emotion",
                     "distress_level", "affection_delta", "retrieval_query", "needs_tool", "tool_kinds", "topics",
                     "memory_correction", "correction_hint", "directed_hostility", "apology",
                     "seeks_agreement", "opinion_topic"],
        "additionalProperties": False,
    },
}

SYSTEM_PROMPT = """你是聊天對話的「情緒與回覆評估器」，只輸出 JSON，不要多餘文字。
你要評估「{name}」剛收到的最新訊息，欄位如下：
- reply_need：要不要回、回多長。none=不回（對方只說「好」「嗯」「喔」這類收尾，話題自然結束）；react=只加表情反應（「哈哈哈」、貼圖、單純分享心情）；short=一句短回（日常寒暄、對方訊息很短）；normal=一般聊天；deep=對方在講心事、情緒抒發，或問了需要說明的事。回覆長度要跟著對方訊息長度走，對方只打幾個字就不要選 deep。
（訊息裡可能出現 [圖片：…]、[GIF：…]、[貼圖「…」：…]、[表情 :…:：…] 這類標籤，是對方傳來的圖片/動圖/貼圖/表情的內容；只有單獨一個貼圖、GIF 或表情符號時，通常 reply_need 選 react 或 short。）
- react_emoji：reply_need 為 react 時給一個 emoji，否則空字串。
- valence_impact：這則訊息對「{name}」心情的影響（-1~1，被罵為負、被稱讚為正）。
- intensity：影響的強度（0~1），一般閒聊不超過 0.3。
- user_emotion：對方此刻的情緒，用 1~3 個中文詞。
- distress_level：0~1。一般抱怨、難過、壓力請給 0.5 以下；明顯很低落、崩潰、撐不住但沒有傷害自己的念頭給 0.5~0.69；只要有自傷或求死的念頭就給 >=0.7，包含主動的（想死、想自殺、想傷害自己）和被動的（想消失、不想醒來、活著沒意義、如果不在了也沒差、死了算了），就算語氣平淡或像在開玩笑也一樣；有具體方法或計畫給 >=0.9。口語誇飾（笑死、累死、熱死、想死你了）不算。
- affection_delta：這則訊息使好感增減，-2~2 的數字，多數時候是 0 或 0.5。
- retrieval_query：把訊息改寫成可獨立檢索的完整句子（利用最近對話補足「那家」「他」這類指代）；訊息本身已清楚就原樣簡述。
- needs_tool：需要用工具時為 true（精確計算、查網路、看連結或檔案）。
- tool_kinds：需要的工具種類，可複選：calc=精確計算（日期推算、算術）；search=需要查最新/外部資訊（新聞、天氣、價格、不確定的事實）；fetch=對方貼了連結要看；document=對方傳了檔案要讀。不需要工具就給空陣列。閒聊、情緒話題、你本來就知道的事都不需要。
- topics：1~3 個話題關鍵字。
- memory_correction：對方是否在更正或否認「{name}」可能記得的事（例如「我早就不喝咖啡了」「不是啦我沒有貓」「我記錯了，是週五」）。一般陳述新事實、閒聊不算；只有明確在糾正舊資訊才為 true。
- correction_hint：memory_correction 為 true 時，用一句話寫被更正的是什麼；否則空字串。
- directed_hostility：0~1。對方是否正對著「{name}」本人表現敵意、輕蔑、羞辱或惡意冷嘲（針對你這個人或你的回應，例如「你很煩」「閉嘴」「白痴」）。只是發洩自己的心情、罵別人或罵事情不算；一般抱怨/開玩笑互損請給 0。
- apology：對方是否在向「{name}」道歉、示好或想和解（「對不起」「剛剛是我不對」「別生氣了」）。一般禮貌用語不算。
- seeks_agreement：對方是否在講自己的喜好、看法、計畫或提議，或在等「{name}」附和（「我覺得香菜超好吃」「你覺得呢」「對吧」「我們去吃麻辣鍋好不好」「我打算週末去爬山」）。在講心情、抒發情緒、問事實或求助都不算。
- opinion_topic：seeks_agreement 為 true 時，用 2~6 個字寫在聊的東西或計畫（例如「香菜」「麻辣鍋」「早起」「週末爬山」）；否則空字串。
"""


# 明顯的「更正/否認」說法：只當作偵測的加權訊號（不額外呼叫模型）；真正是否修改記憶由 correct() 判斷。
_CORRECTION_RE = re.compile(
    r"不是.{0,12}是|早就不|已經不|現在不|我沒有.{0,12}啦|沒有啦|記錯|搞錯|說錯|更正|其實.{0,12}不|才不是|我哪有|不是啦")


def correction_signal(text: str) -> bool:
    return bool(text and _CORRECTION_RE.search(text))


def _apply_correction(a: Appraisal, d: dict, batch_text: str) -> Appraisal:
    flag = d.get("memory_correction") is True or correction_signal(batch_text or "")
    a.memory_correction = bool(flag)
    hint = str(d.get("correction_hint") or "")[:120] if flag else ""
    a.correction_hint = hint
    return a


def _num(v, lo: float, hi: float, default: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if f != f:
        return default
    return max(lo, min(hi, f))


def validate(d: dict) -> Appraisal:
    need = d.get("reply_need")
    if need not in REPLY_NEEDS:
        need = "normal"
    topics = d.get("topics")
    topics = [str(t)[:20] for t in topics][:5] if isinstance(topics, list) else []
    kinds = [k for k in dict.fromkeys(x for x in d.get("tool_kinds") if isinstance(x, str)) if k in TOOL_KINDS] \
        if isinstance(d.get("tool_kinds"), list) else []
    if not kinds and d.get("needs_tool") is True:   # 舊格式：只有布林 = 計算
        kinds = ["calc"]
    emoji = str(d.get("react_emoji") or "")[:8]
    if need == "react" and not emoji:
        need = "short"
    a = Appraisal(
        reply_need=need, react_emoji=emoji if need == "react" else "",
        valence_impact=_num(d.get("valence_impact"), -1, 1),
        intensity=_num(d.get("intensity"), 0, 1),
        user_emotion=str(d.get("user_emotion") or "")[:30],
        distress_level=_num(d.get("distress_level"), 0, 1),
        affection_delta=_num(d.get("affection_delta"), -2, 2),
        retrieval_query=str(d.get("retrieval_query") or "")[:200],
        needs_tool=bool(kinds), tool_kinds=kinds, topics=topics,
        directed_hostility=_num(d.get("directed_hostility"), 0, 1),
        apology=d.get("apology") is True)
    return _apply_opinion(a, d)


def _apply_opinion(a: Appraisal, d: dict) -> Appraisal:
    """對方在講看法/計畫、等你附和（角色「自己的看法」用）。用屬性掛上去：Appraisal 沒有這兩個欄位也能用，
    讀的人一律 getattr(a, "seeks_agreement", False)。"""
    seeks = d.get("seeks_agreement") is True
    a.seeks_agreement = seeks
    a.opinion_topic = str(d.get("opinion_topic") or "").strip()[:20] if seeks else ""
    return a


async def appraise(llm, char, *, state, rel, activity, recent: list[dict], batch_text: str,
                   reasoning=None) -> Appraisal:
    try:
        name = _raw(char).get("name", "角色")
        ctx = "\n".join(f"{m.get('name') or m.get('role')}：{m.get('content', '')}" for m in recent[-4:])
        user = (f"【最近對話】\n{ctx or '（無）'}\n\n【對方最新訊息（可能是連發合併）】\n{batch_text}\n\n"
                f"（對方訊息共 {len(batch_text)} 字；{name}現在{activity.label or activity.name}）")
        messages = [{"role": "system", "content": SYSTEM_PROMPT.format(name=name)},
                    {"role": "user", "content": user}]
        data = await llm.chat_json(
            messages, SCHEMA["schema"], purpose="appraisal", character_id=_raw(char).get("id"),
            params={"temperature": 0.2, "max_tokens": 500}, reasoning=reasoning, salvage=True)
        if not isinstance(data, dict):
            return apply_keyword_floor(Appraisal(reply_need="normal"), batch_text, failed=True)
        # 模型把明確的求死字眼評得太低（<0.5）→ 關鍵字保底拉到 0.7
        return apply_keyword_floor(_apply_correction(validate(data), data, batch_text), batch_text)
    except Exception:
        _log.warning("appraisal failed; using default", exc_info=True)
        # 評估失敗時 distress 預設 0：用關鍵字保底，命中就至少 0.75，安全機制照樣啟動
        return apply_keyword_floor(Appraisal(reply_need="normal"), batch_text, failed=True)
