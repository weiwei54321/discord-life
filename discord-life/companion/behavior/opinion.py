"""角色自己的喜好與看法：不要什麼都附和對方（AI 味最重的地方之一）。

- 角色 yaml 的 `opinions:`（6~10 條口味、習慣、日常小爭論）會簡短寫進靜態提示詞（builder._static_part），
  `temperament.assertiveness`（0~1）決定她有不同意見時多敢講。
- 每輪：對方在講自己的看法/喜好/計畫/提議，或在等你附和時（appraisal.seeks_agreement，或關鍵字），
  話題碰到角色自己的看法（opinions 的 keys 關鍵字重疊）→ 大多會提醒「這次不用附和」；
  沒碰到 → 依 opinion_rate × assertiveness × 熟悉度 偶爾提醒。
- 安全：對方狀態不好（distress >= 0.5）、在講心情、在道歉、吵架中、敏感或安全相關話題 → 一律不做。
  只針對口味、看法、計畫，絕不針對對方的感受。
不多呼叫模型；隨機一律走 ctx.rng，時間一律走 ctx.clock。以 mixin 形式提供給 HumanMixin（→ Pipeline）。
"""
from __future__ import annotations

import json
import logging
import re

from companion.types import Obj

log = logging.getLogger(__name__)

OPINION_GAP_S = 30 * 60.0            # 隨機唱反調：同一個人至少隔這麼久
OPINION_CONFLICT_GAP_S = 8 * 60.0    # 話題碰到自己的看法：至少隔這麼久
OPINION_SAME_GAP_S = 6 * 3600.0      # 同一條看法剛講過，這段時間內不再特別提醒
FAMILIARITY = {"stranger": 0.35, "acquaintance": 0.75, "close": 1.0}
REPLY_MODES = ("normal", "late", "wake")

OPINION_HINT = ("這次不用附和：如果你真的有不同看法，就照你的個性直接講、吐槽或拒絕。"
                "輕鬆自然就好，不要刻薄、不要說教，也不要否定對方的心情。")

# 對方在講看法/喜好/計畫/提議，或在等你附和（appraisal 沒給欄位時的保底；寧缺勿濫）
_SEEK_RE = re.compile(
    r"你覺得|你認為|你不覺得|不覺得嗎|對吧|對不對|是不是超|是不是很|(?<!還)好不好|要不要一起|我們(去|來)|一起去|"
    r"推薦你|你一定要|你也(要|該)|必吃|必看|必聽|最好吃|最好喝|最好看|最好聽|超好吃|超好喝|超好看|超好聽|超難吃|超難喝|"
    r"我最愛|我超愛|我最討厭|我超討厭|我覺得.{0,12}(比較|最|超|很|才是)|派(還是|嗎|吧)|還是.{1,8}派|我打算|我決定")
# 敏感/安全話題：不唱反調（交給平常的回法）
_UNSAFE_RE = re.compile(
    r"自殺|想死|不想活|輕生|自殘|割腕|難過|想哭|哭了|崩潰|壓力|焦慮|害怕|失眠|憂鬱|過世|去世|生病|住院|醫院|醫生|吃藥|停藥|藥|"
    r"癌|懷孕|墮胎|手術|分手|外遇|吵架|被罵|霸凌|家暴|愛你|喜歡你|告白|做愛|裸|性愛|薪水|負債|欠錢|借錢|貸款|投資|股票|"
    r"密碼|帳號|銀行|減肥|節食|斷食|酒駕|喝醉|危險|政治|選舉|宗教|結婚|離婚|求婚|交往|身材|長相")
# 對方在講自己的心情或對自己的評價：絕不反駁
_FEELING_RE = re.compile(
    r"我覺得(我|自己)|我好(累|煩|難過|失敗|爛|廢|醜|胖|孤單|沒用)|心情|感覺(好|很)?(累|糟|差|爛|空)|"
    r"我是不是(很|太)?(爛|笨|胖|醜|失敗|沒用|討人厭)")
_FEELING_KW = ("sad", "anx", "depress", "angry", "難過", "傷心", "悲", "焦慮", "焦躁", "不安", "緊張", "害怕", "恐慌",
               "崩潰", "沮喪", "憂鬱", "哭", "絕望", "孤單", "寂寞", "委屈", "壓力", "低落", "生氣", "失望", "煩", "累")
_KEY_SPLIT = re.compile(r"[\s，,。.、；;：:！!？?（）()「」『』《》〈〉/～~…]+|覺得|但是|因為|所以|比較|喜歡|討厭|不吃|不喝|"
                        r"最愛|一定要|還是|才是|都愛|派")


def _dict(o) -> dict:
    return o.raw() if isinstance(o, Obj) else o if isinstance(o, dict) else {}


_CJK = re.compile(r"^[\u4e00-\u9fff]+$")
_STOP = {"一個", "一下", "什麼", "怎麼", "這個", "那個", "自己", "大家", "東西", "時候", "真的", "一定", "可以", "不會"}


def _auto_keys(text: str) -> list[str]:
    """純文字的看法沒寫 keys 時：切出 2~4 字的短詞，3~4 字的中文詞再兩字一組切開（保底，建議 yaml 直接寫 keys）。"""
    keys: list[str] = []
    for seg in _KEY_SPLIT.split(text or ""):
        if 2 <= len(seg) <= 4:
            keys.append(seg)
        if 3 <= len(seg) <= 4 and _CJK.match(seg):         # 像「芋圓芋泥」這種複合名詞；長句子不切，免得亂配
            keys += [seg[i:i + 2] for i in range(0, len(seg) - 1, 2)]
    return [k for k in dict.fromkeys(keys) if k not in _STOP]


def opinions_of(char) -> list[dict]:
    """角色 yaml 的 opinions → [{text, keys}]。每條可以是字串，或 {text, keys}。"""
    items = _dict(char).get("opinions") if char is not None else None
    if not isinstance(items, list):
        return []
    out = []
    for it in items:
        it = _dict(it) if not isinstance(it, str) else {"text": it}
        text = str(it.get("text") or "").strip()
        if not text:
            continue
        keys = it.get("keys")
        keys = [str(k).strip() for k in keys if str(k).strip()] if isinstance(keys, list) else _auto_keys(text)
        out.append({"text": text, "keys": keys})
    return out


def has_assertiveness(char) -> bool:
    return "assertiveness" in _dict(_dict(char).get("temperament") if char is not None else None)


def assertiveness_of(char) -> float:
    t = _dict(_dict(char).get("temperament") if char is not None else None)
    try:
        return max(0.0, min(1.0, float(t.get("assertiveness", 0.5))))
    except (TypeError, ValueError):
        return 0.5


def assertive_line(a: float) -> str:
    """給靜態提示詞：她有不同意見時多敢講（自然語言，不露數字）。"""
    if a >= 0.65:
        return "你有不同意見時通常會直接講出來，也很敢吐槽或拒絕。"
    if a >= 0.35:
        return "你有不同意見時會講，但會看場合，常用開玩笑或輕鬆的方式帶過。"
    return "你不太會跟人唱反調：不同意時多半講得很委婉，或小聲吐槽一句，但心裡還是有自己的看法。"


def opinion_block(char) -> str:
    """靜態提示詞的「喜好和看法」段落；沒有 opinions → 空字串。只依角色檔，所以 prompt cache 不受影響。"""
    ops = opinions_of(char)
    if not ops:
        return ""
    lines = ["## 你的喜好和看法（你自己的口味，聊到才自然流露，不用硬講）"]
    lines += [f"- {o['text']}" for o in ops]
    if has_assertiveness(char):
        lines.append(assertive_line(assertiveness_of(char)))
    return "\n".join(lines)


def seeks_agreement(appraisal, text: str) -> bool:
    return getattr(appraisal, "seeks_agreement", False) is True or bool(_SEEK_RE.search(text or ""))


def matching_opinion(ops: list[dict], text: str, topic: str = "") -> dict | None:
    """這輪話題碰到哪一條自己的看法（關鍵字重疊）；沒有 → None。"""
    low, topic = (text or "").lower(), (topic or "").strip().lower()
    for o in ops:
        keys = [k.lower() for k in o["keys"]]
        if any(k and k in low for k in keys):
            return o
        if len(topic) >= 2 and (topic in o["text"].lower() or any(k and k in topic for k in keys)):
            return o
    return None


def opinion_blocked(appraisal, rel, text: str) -> str:
    """不該唱反調的情況 → 原因；空字串 = 可以。"""
    if float(getattr(appraisal, "distress_level", 0.0) or 0.0) >= 0.5:
        return "distress"
    if getattr(appraisal, "apology", False) or float(getattr(appraisal, "directed_hostility", 0.0) or 0.0) >= 0.3:
        return "quarrel"
    if float(getattr(rel, "tension", 0.0) or 0.0) >= 0.35:
        return "tension"
    emo = str(getattr(appraisal, "user_emotion", "") or "").lower()
    if any(k in emo for k in _FEELING_KW) or _FEELING_RE.search(text or ""):
        return "feelings"
    if _UNSAFE_RE.search(text or ""):
        return "sensitive"
    return ""


def opinion_hint(op: dict | None) -> str:
    if op:
        return f"對方聊到的東西你本來就有自己的看法（{op['text']}）。" + OPINION_HINT
    return OPINION_HINT


class OpinionMixin:
    async def _opinion_hints(self, char, uid: int, rel, appraisal, batch_text: str, mode: str,
                             in_guild: bool) -> list[str]:
        """這輪要不要提醒「不用附和」。最多一句；只有真的要提醒時才動 ctx.rng。"""
        try:
            if mode not in REPLY_MODES:
                return []
            rate = float(self._b("opinion_rate", 0.5))
            ops = opinions_of(char)
            if rate <= 0 or (not ops and not has_assertiveness(char)):
                return []
            text = batch_text or ""
            if opinion_blocked(appraisal, rel, text) or not seeks_agreement(appraisal, text):
                return []
            topic = str(getattr(appraisal, "opinion_topic", "") or "")
            op = matching_opinion(ops, text, topic)
            now = self.ctx.clock.now()
            key = f"opinion:{char.id}:{uid}"
            try:
                st = json.loads(await self._kv_get(key) or "{}")
                st = st if isinstance(st, dict) else {}
            except Exception:
                st = {}
            ago = now - float(st.get("ts") or 0)
            if op is not None and st.get("op") == op["text"][:24] and ago < OPINION_SAME_GAP_S:
                op = None                         # 同一件事剛槓過，別每輪都槓
            a = assertiveness_of(char)
            fam = FAMILIARITY.get(getattr(rel, "stage", ""), 0.6)
            if op is not None:
                if ago < OPINION_CONFLICT_GAP_S:
                    return []
                p = min(0.9, (0.45 + 0.5 * a) * (0.6 + 0.4 * fam) * min(1.0, 2.0 * rate))
            else:
                if ago < OPINION_GAP_S:
                    return []
                p = min(0.8, rate * a * fam)
            if self.ctx.rng.random() >= p:
                return []
            await self._kv_set(key, json.dumps({"ts": now, "op": op["text"][:24] if op else ""}, ensure_ascii=False))
            await self._decision(char, uid, "opinion", kind="conflict" if op else "random",
                                 topic=topic[:20] or (op["keys"][0] if op and op["keys"] else ""), guild=in_guild)
            return [opinion_hint(op)]
        except Exception:
            log.debug("opinion hint failed", exc_info=True)
            return []
