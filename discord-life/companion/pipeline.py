"""一次回覆的完整流程（plan §8）。所有隨機用 ctx.rng，時間用 ctx.clock。"""
from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import importlib
import inspect
import json
import logging
import math
import re
from datetime import datetime

from companion.behavior import decide
from companion.behavior.hesitate import HesitateMixin, retract_hints, retracted_view
from companion.memory.fuzzy import sharpen_lines
from companion.state.user_rhythm import RhythmMixin
from companion.behavior.human import HumanMixin
from companion.behavior.life import LifeMixin
from companion.behavior.mimic import MimicMixin
from companion.behavior.overlook import OverlookMixin
from companion.behavior.postprocess import PLAN_LIMITS, postprocess, split_overlong
from companion.behavior.proactive import KIND_HINTS, hazard_probability
from companion.behavior.reminding import RemindMixin
from companion.behavior.repetition import asked_to_repeat
from companion.behavior.rhythm import crisis_delay, read_delay, tailed_delay, wake_due
from companion.behavior.typing import CRISIS_TYPING_MAX, addendum_delay, bubble_gap, compose_delay, crisis_gap, maybe_typo, typing_delay
from companion.prompt.builder import build_chat_messages
from companion.state.crisis import apply_keyword_floor, crisis_keyword, keyword_floor_off, keyword_floor_suppressed
from companion.types import Activity, Appraisal, AppContext, Msg, Obj, Sender

log = logging.getLogger(__name__)

# 這一次 _respond 期間佔下的專線位置（群組裡「我正在送某人的專線」）：結束時還沒送出、也沒記待補發的，
# 由 _respond 的 finally 統一改記成待補發（例外、取消都一樣），不會一直佔著讓別的角色也不附
_LINE_RESERVED: contextvars.ContextVar = contextvars.ContextVar("crisis_line_reserved", default=None)

_FALLBACK_TIMEZONE = "Asia/Taipei"
CRISIS_WOKE_HINT = ("你原本在睡覺，是被對方的訊息震醒的。剛醒、腦袋還有點昏，但看到內容就清醒了：認真、溫柔地關心對方，"
                    "可以自然帶到自己剛被吵醒，但不要假裝原本就醒著，也不要怪對方吵醒你、不要因為剛醒就敷衍或回得太短。")
# 震醒之後的輪次：已經醒著在陪了，不用每輪都講剛被吵醒
STILL_AWAKE_HINT = "你已經醒著在陪對方，不用再提剛被吵醒。"


def _typing_state(state):
    """打字/錯字用的狀態：很睏或身體不舒服時，視同精力更低（打字慢、錯字多）。預設值時回傳原物件。"""
    try:
        sleepy = float(getattr(state, "sleepiness", 0.0) or 0.0)
        sick = float(getattr(state, "sickness", 0.0) or 0.0)
    except (TypeError, ValueError):
        return state
    drop = 0.6 * max(0.0, sleepy - 0.5) + 0.6 * max(0.0, sick - 0.3)
    if drop <= 0 or not dataclasses.is_dataclass(state):
        return state
    return dataclasses.replace(state, energy=max(0.0, float(state.energy) - drop))


def _mod(name: str):
    """呼叫時才 import（別的模組可能還沒寫好；測試也能用 sys.modules 注入假物件）。"""
    return importlib.import_module(name)


def _sub(o, key, default=None):
    if o is None:
        return default
    try:
        v = o.get(key, default)
    except Exception:
        return default
    return v


def _crisis_resources_text(obj) -> str:
    """config 的 safety.crisis_resources 原文（沒設定就空字串）。"""
    try:
        return str(obj.cfg.safety.crisis_resources or "")
    except Exception:
        return ""


def _parse_crisis_resources(text: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """把「1925（安心專線）、1995（生命線）… 110（報案）或 119（救護）」拆成
    (諮詢專線[4 碼以上], 緊急短號[3 碼])，各自是 [(號碼, 名稱)]。"""
    hot: list[tuple[str, str]] = []
    emerg: list[tuple[str, str]] = []
    for m in re.finditer(r"(?<!\d)(\d{3,})(?!\d)(?:\s*[（(]([^）)]{1,12})[）)])?", text or ""):
        num, label = m.group(1), (m.group(2) or "").strip()
        dest = hot if len(num) >= 4 else emerg
        if num not in [n for n, _ in dest]:
            dest.append((num, label))
    return hot, emerg


# 反問偵測：角色範例常不打問號，所以也看句尾語氣詞、句首疑問詞（只看每個小句的頭尾，避免「什麼都好」這類誤判）
_Q_SPLIT = re.compile(r"[\n。！!，,；;～~…\s]+")
_Q_TAIL_STRIP = "～~…。！!.、 　哈啦喔欸啊耶"
_Q_END = re.compile(r"(?:嗎|呢|嘛\?|(?<!沒)(?<!不知道)(?<!為)什麼|怎麼了?|(?<!知道)為什麼|為啥|幹嘛|多少|幾點|哪裡|哪個|哪家"
                    r"|好不好|對不對|是不是|有沒有|要不要|會不會|可不可以|能不能|行不行|還好嗎|怎樣)$")
_Q_HEAD = re.compile(r"^(?:你|妳|那|所以|欸|啊)?\s*(?:怎麼(?!可能|這樣|那麼|會這樣)|為什麼|為啥|幹嘛|有沒有|是不是|要不要|會不會"
                     r"|能不能|可不可以|哪(?!有|裡知道)|誰(?!知道)|什麼時候|幾點)(?![都也])")
# 高頻語助詞：當口頭禪也不禁（禁了反而不自然）
# 句尾「沒」：前面要是完成貌（了／過／飽／完／好）或「有…沒」才是問句（吃飽沒、睡了沒、有去沒）；
# 「我還沒」「錢都沒」「我也沒」「還好沒」這類陳述不算
_Q_MEI = re.compile(r"(?:(?<!還)(?<!幸)[了過飽完好]|有(?!點)[^沒還也都]{1,4})沒$")
# 句尾單獨「哪」：你人在哪、你想去哪；「天哪」是感嘆，「哪裡哪裡」是客套（句尾是「裡」本來就不會中）
_Q_NA = re.compile(r"(?<![天哪])哪$")
_FILLER_CHARS = set("欸嗯哈喔噢啊啦耶齁蛤吼呃唉哇嘿")
NO_Q_HINT = "這次不要再問問題，回應就好。"
MIDNIGHT_HINT = "現在是凌晨，如果對方還醒著，可以自然地問一句怎麼還沒睡。"


# 句尾「呢」只有搭配疑問詞、第二人稱、「那／還有…呢」或很短的話題問句（「然後呢」「他呢」）才算問句
_Q_WH = re.compile(r"什麼|怎麼|怎樣|為什麼|為啥|哪|誰|幾|多少|如何|要不要|有沒有|是不是|會不會|好不好|可不可以|能不能")
_Q_NE_OK_SHORT_EXCL = {"是", "對", "好", "也是", "就是"}
# 內嵌疑問：「我還在想吃什麼」「我不知道要去哪」「看你要不要」——主語是我（或「還在想」）、動詞前沒有「你」才算內嵌
_Q_EMBED_VERB = re.compile(r"想|知道|看(?!起來)|猜|考慮|決定|問")


def _q_embedded(part: str) -> bool:
    """疑問詞是不是嵌在「想／知道／看 + 疑問詞」裡（陳述自己在想，不是在問對方）。"""
    for m in _Q_EMBED_VERB.finditer(part):
        prefix, rest = part[:m.start()], part[m.end():]
        if "你" in prefix or "妳" in prefix:
            return False
        if not _Q_WH.search(rest):
            continue
        if m.group(0) == "看" and not prefix:      # 「看你要不要」「看要不要」：看情況，不是問句
            return True
        if "我" in prefix or "人家" in prefix or prefix.endswith("還在") or prefix.endswith("不"):
            return True
    return False


def _q_ne(tail: str) -> bool:
    """句尾是「呢」的小句算不算問句。"""
    body = tail[:-1]
    if "你" in body or "妳" in body or body.startswith(("那", "還有")):
        return True
    if _Q_WH.search(body):
        return not _q_embedded(body)
    return 0 < len(body) <= 3 and "我" not in body and body not in _Q_NE_OK_SHORT_EXCL


def _is_q(s: str) -> bool:
    """一則（或一串氣泡）訊息是不是在問對方問題。"""
    s = s or ""
    if "？" in s or "?" in s:
        return True
    for part in _Q_SPLIT.split(s):
        part = part.strip()
        if not part:
            continue
        tail = part.rstrip(_Q_TAIL_STRIP) or part
        # 「看你要不要啦」「你要不要啦」：句尾「要不要＋啦」是隨你、不是在問
        if tail.endswith("要不要") and "啦" in part[len(tail):]:
            continue
        if tail.endswith("哪裡哪裡"):     # 客套話「哪裡哪裡」不是在問地點
            continue
        if tail.endswith("呢"):
            if _q_ne(tail):
                return True
            continue
        if _Q_END.search(tail) and not _q_embedded(tail):
            return True
        if (_Q_MEI.search(tail) or _Q_NA.search(tail)) and not _q_embedded(tail):
            return True
        if _Q_HEAD.search(part):
            return True
    return False


def _assistant_turns(history: list[dict]) -> list[str]:
    """把連續的角色訊息（同一輪的多個氣泡）合成一輪。"""
    turns: list[str] = []
    prev = None
    for h in history:
        role = h.get("role")
        if role == "assistant":
            if prev == "assistant" and turns:
                turns[-1] += "\n" + (h.get("content") or "")
            else:
                turns.append(h.get("content") or "")
        prev = role
    return turns


def _is_filler(c: str) -> bool:
    return len(c) <= 1 or all(ch in _FILLER_CHARS for ch in c)


class Pipeline(HumanMixin, RemindMixin, LifeMixin, HesitateMixin, MimicMixin, OverlookMixin, RhythmMixin):
    def __init__(self, ctx: AppContext):
        self.ctx = ctx
        self.cfg = ctx.cfg

    # ------------------------------------------------------------------ helpers
    def _b(self, key, default):
        return _sub(_sub(self.cfg, "behavior"), key, default)

    def _tz(self, char: Obj) -> str:
        tz = _sub(_sub(char, "schedule"), "timezone")
        return tz or self._b("timezone", _FALLBACK_TIMEZONE)

    async def _decision(self, char: Obj, user_id: int, decision: str, **detail) -> None:
        try:
            await self.ctx.db.execute(
                "INSERT INTO decision_log(ts, character_id, user_id, decision, detail_json) VALUES(?,?,?,?,?)",
                (self.ctx.clock.now(), char.id, user_id, decision, json.dumps(detail, ensure_ascii=False, default=str)),
            )
        except Exception:  # 記錄失敗不該影響回覆
            log.exception("decision_log write failed")

    async def _describe(self, char, state, rel) -> tuple[str, str]:
        state_desc = rel_desc = ""
        try:
            state_desc = _mod("companion.state.engine").describe_state(state, rel)
        except Exception:
            log.debug("describe_state unavailable", exc_info=True)
        try:
            rel_desc = self.ctx.rel.describe(char, rel)
        except Exception:
            log.debug("rel.describe unavailable", exc_info=True)
        state_desc = "\n".join(x for x in (self._weather_line(), self._news_line(char), state_desc) if x)
        return state_desc, rel_desc

    async def _user_settings(self, user_id: int) -> dict:
        try:
            row = await self.ctx.db.fetchone("SELECT * FROM user_settings WHERE user_id=?", (user_id,))
        except Exception:
            row = None
        return row or {}

    async def _llm_params(self, char, state, plan, history, user_names, habit: bool = False):
        try:
            mod = _mod("companion.llm_params")
            cps = _sub(_sub(char, "speech_style"), "catchphrases", []) or []
            recent_a = [h["content"] for h in history if h.get("role") == "assistant"][-5:]
            rate = 0.0
            if recent_a and cps:
                rate = sum(1 for a in recent_a if any(c in a for c in cps)) / len(recent_a)
            if habit:   # 最近一直用同樣的開頭/句型 → 重複懲罰拉高
                rate = 1.0
            params = mod.derive_params(self.cfg, char, state, plan, rate, [n for n in user_names if n])
            reasoning = mod.reasoning_for(self.cfg, "chat")
        except Exception:
            log.debug("llm_params unavailable, using fallback", exc_info=True)
            params = {"temperature": 0.9, "max_tokens": {"short": 40, "normal": 100, "deep": 250}.get(plan, 100)}
            reasoning = {"enabled": False}
        return params, reasoning

    @staticmethod
    def choose_plan(appraisal: Appraisal, batch_text: str, state, rng, forced: str | None = None) -> str:
        if forced:
            return forced
        plan = appraisal.reply_need if appraisal.reply_need in PLAN_LIMITS else "normal"
        if appraisal.distress_level >= 0.7:
            return "normal" if plan == "short" else plan
        n = len(batch_text.strip())
        if plan == "normal" and n <= 4 and rng.random() < 0.6:
            plan = "short"
        if plan == "deep" and state.energy < 0.25:
            plan = "normal"
        if plan == "normal" and state.energy < 0.2 and rng.random() < 0.5:
            plan = "short"
        return plan

    def _hints(self, history, char, local_now: datetime, appraisal: Appraisal, mode: str, woke: bool,
               has_followups: bool = False) -> list[str]:
        """has_followups：這輪已經有「想順口問問的事」→ 不再加凌晨那句問句（一輪最多一個提問類提示）。
        回傳含 NO_Q_HINT 時，呼叫端要把 followups 清掉。"""
        hints: list[str] = []
        turns = _assistant_turns(history)[-2:]
        a_lines = [h["content"] for h in history if h.get("role") == "assistant"][-3:]
        no_q = False
        # 上一輪在問 → 一半機率別再問；連兩輪都在問 → 一定別問。對方難過（distress ≥ 0.5）時不煞車：要能問「你現在安全嗎」
        if turns and appraisal.distress_level < 0.5 and _is_q(turns[-1]):
            no_q = (len(turns) == 2 and _is_q(turns[0])) or self.ctx.rng.random() < 0.5
        if no_q:
            hints.append(NO_Q_HINT)
        cps = _sub(_sub(char, "speech_style"), "catchphrases", []) or []
        used = [c for c in cps if not _is_filler(str(c)) and any(c in x for x in a_lines)]
        if used:
            hints.append("最近已經用過「" + "」「".join(used) + "」，這次先別再用。")
        if local_now.hour < 5 and not no_q and not has_followups:
            hints.append(MIDNIGHT_HINT)
        if woke:
            hints.append("你剛睡醒（或被吵醒），腦袋還有點迷糊，打字很短，只回重點，不要逐則回覆。")
        if appraisal.distress_level >= 0.7:
            hints.append("對方現在狀態很不好：認真、溫柔地陪著，不要開玩笑、不要冷淡。")
        if mode == "chime":
            hints.append("沒有人叫你，是你自己看到想插一句。很短、很自然，像路過隨口接話。")
        return hints

    # ------------------------------------------------------------------ 群組：誰在講話
    def _peer_char(self, author_id, char=None) -> str:
        """這個 Discord 帳號是不是「別的角色」；是就回那個角色的 id，不是（或是自己）回空字串。"""
        ids = getattr(self.ctx, "bot_ids", None) or {}
        cid = ids.get(author_id) if author_id is not None else None
        if cid and (char is None or cid != getattr(char, "id", None)):
            return str(cid)
        return ""

    def _speaker_name(self, row: dict, batch_names: dict, others: dict, char=None) -> str:
        """群組歷史裡一則別人的訊息要標成誰：這一批的顯示名稱 > 資料庫存的名字 > 別的角色的名字 >
        舊資料沒名字時給代號（群友A、群友B…，同一個人同一個代號，至少分得出是不是同一個人）。"""
        san = _mod("companion.sanitize")
        aid = row.get("author_id")
        name = batch_names.get(aid) or row.get("author_name")
        if not name:
            peer = self._peer_char(aid, char)
            pc = (getattr(self.ctx, "characters", None) or {}).get(peer) if peer else None
            name = pc.get("name", "") if pc is not None else ""
        if name:
            return san.clean_name(name)
        if aid not in others:
            others[aid] = f"群友{chr(65 + len(others) % 26)}"
        return others[aid]

    async def _load_history(self, char, scope: str, batch: list[Msg], user_name: str, in_guild: bool):
        store = _mod("companion.memory.store")
        turns = int(_sub(_sub(self.cfg, "memory"), "history_turns", 20))
        budget = int(_sub(_sub(self.cfg, "memory"), "history_token_budget", 1800))
        rows = await store.recent_messages(self.ctx.db, char.id, scope, turns + len(batch) + 2)
        ids = {m.discord_id for m in batch}
        ids |= await self._overlook_hidden_ids(char, scope)   # 漏看、還沒發現的訊息先不給模型看（資料庫照樣完整）
        rows = [r for r in rows if r.get("discord_msg_id") not in ids][-turns:]
        rows = await retracted_view(self.ctx.db, rows)     # 角色自己收回的氣泡 →「（你傳了又收回：…）」
        names = {m.author_id: m.author_name for m in batch}
        others: dict = {}
        hist = []
        for r in rows:
            role = r.get("role", "user")
            if role == "assistant":
                name = char.get("name", "")
            elif in_guild or role == "other":
                name = self._speaker_name(r, names, others, char)
            else:
                name = _mod("companion.sanitize").clean_name(names.get(r.get("author_id")) or user_name)
            hist.append({"role": role, "name": name, "content": r.get("content", ""),
                         "author_id": r.get("author_id")})
        chars_budget = int(budget * 1.6)
        total = 0
        keep = []
        for h in reversed(hist):
            total += len(h["content"]) + 4
            if total > chars_budget and keep:
                break
            keep.append(h)
        keep.reverse()
        return keep

    def _pyeval_users_ok(self, history: list[dict], batch: list[Msg]) -> bool:
        """pyeval 只給 owner 和 config pyeval.allow_users 裡的人；這一輪看得到的每個人都要在名單上。"""
        reg = _mod("companion.tools.registry")
        allow = {int(x) for x in (reg._cfgd(self.cfg, "pyeval").get("allow_users") or [])}
        ids = {m.author_id for m in batch}
        ids |= {h["author_id"] for h in history if h.get("role") != "assistant" and h.get("author_id") is not None}
        is_owner = getattr(self.ctx.access, "is_owner", lambda _i: False)
        return bool(ids) and all(is_owner(i) or int(i) in allow for i in ids)

    def _tool_allowed(self, history: list[dict], batch: list[Msg]) -> bool:
        access = self.ctx.access
        gid = batch[-1].guild_id if batch else None
        for m in batch:
            if not access.user_allowed(m.author_id, m.guild_id):
                return False
        for h in history:
            role = h.get("role")
            if role == "assistant":
                continue
            if self._peer_char(h.get("author_id")):      # 別的角色在群組說的話：只是上下文，不影響工具
                continue
            if role == "other":
                return False
            aid = h.get("author_id")
            if aid is not None and not access.user_allowed(aid, h.get("guild_id", gid)):
                return False
        return True

    @staticmethod
    def _batch_text(batch: list[Msg], in_guild: bool) -> str:
        lines = []
        who = list(dict.fromkeys(m.author_name for m in batch)) if in_guild else []
        if len(who) > 1:
            # 群組裡好幾個人同時叫你、合併成一批：標清楚每句是誰說的，一則回覆裡分別回應每個人
            names = "、".join(_mod("companion.sanitize").clean_name(n) for n in who)
            lines.append(f"（{names} 幾乎同時在叫你：下面每句前面是說話的人，回的時候分別回應每個人）")
        for m in batch:
            c = m.content or ""
            if m.attachments and not getattr(m, "annotated", False):
                c = (c + " [附件]").strip()
            # 群組：名字和內容都清理過（內容壓成一行、去掉偽造的「名字:」行首），免得冒充別人發言
            lines.append(_mod("companion.sanitize").speaker_line(m.author_name, c) if in_guild else c)
        return "\n".join(lines)

    # ------------------------------------------------------------------ chat with tool loop
    def _tool_names(self, appraisal: Appraisal, batch: list[Msg], mode: str) -> set[str]:
        """這輪要提供哪些工具：評估器的 tool_kinds（或舊的 needs_tool = 計算）+ 訊息裡的網址/檔案標籤（免模型成本）。"""
        if mode == "chime":
            return set()
        reg = _mod("companion.tools.registry")
        kinds = set(getattr(appraisal, "tool_kinds", None) or [])
        if not kinds and appraisal.needs_tool:
            kinds.add("calc")
        text = "\n".join(m.content or "" for m in batch)
        kinds |= reg.detect_kinds(text, any(getattr(m, "files", None) for m in batch))
        return reg.names_for_kinds(self.cfg, kinds)

    @staticmethod
    def _batch_files(batch: list[Msg]) -> dict:
        out: dict = {}
        for m in batch:
            for f in getattr(m, "files", None) or []:
                if f.get("ref"):
                    out[f["ref"]] = dict(f, author_id=f.get("author_id", m.author_id))
        return out

    async def _chat(self, char, messages, params, reasoning, tools_on, user_id: int, session_id: str,
                    *, batch_files: dict | None = None, sender=None, critical: bool = False):
        """critical=True：危機輪，llm 略過省錢降級與硬上限。user_id 一律傳給 llm：群組的呼叫也算進觸發者的個人額度。"""
        llm = self.ctx.llm
        cfg = self.cfg
        reg = _mod("companion.tools.registry")
        max_calls = reg.max_calls(cfg)
        tools = None
        names: set = set()
        if tools_on:
            names = set(tools_on) if isinstance(tools_on, (set, frozenset)) else {"pyeval"}
            tools = reg.tool_specs(cfg, names) or None
        used = 0
        while True:
            res = await llm.chat(messages, purpose="chat", character_id=char.id, params=params,
                                 tools=tools if (tools and used < max_calls) else None,
                                 reasoning=reasoning, session_id=session_id, user_id=user_id,
                                 **({"critical": True} if critical else {}))
            if not (tools and res.tool_calls and used < max_calls):
                return res
            messages.append({"role": "assistant", "content": res.text or None, "tool_calls": res.tool_calls})
            for tc in res.tool_calls:
                fn = tc.get("function", tc)
                tname = fn.get("name") or "pyeval"
                if used < max_calls and tname in names:
                    used += 1
                    typing = None
                    if sender is not None and tname != "pyeval":
                        typing = asyncio.ensure_future(self._typing_while_tool(sender))
                    try:
                        out = await reg.execute_tool(tname, fn.get("arguments", "{}"), ctx=self.ctx, char=char,
                                                     user_id=user_id, batch_files=batch_files or {})
                    except Exception as e:  # noqa: BLE001
                        out = f"錯誤：{e}"
                    finally:
                        if typing is not None:
                            typing.cancel()
                else:
                    out = "（不能再執行了）"
                messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": str(out)})

    @staticmethod
    async def _typing_while_tool(sender) -> None:
        """工具執行時持續顯示「正在輸入」；不送任何訊息。被取消即結束。"""
        try:
            while True:
                await sender.show_typing(8.0)
                await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    # ------------------------------------------------------------------ sending
    async def _send_bubbles(self, char, bubbles: list[str], sender: Sender, state, *, scope: str, channel_id: int,
                            guild_id, user_id: int, reply_to: int | None, rel=None, appraisal=None,
                            batch_text: str = "", compose: float = 1.0, urgent: bool = False) -> list[str]:
        """逐則送出並記錄。有給 rel 才會猶豫、害羞收回、依熟悉度改錯字（hesitate.py）；沒給（提醒）完全照舊。
        compose = 構思時間倍率：0 = 不構思（危機時馬上打、或媒體後補的那一則），0.5 = 連續聊天中。
        urgent = 危機（distress ≥ 0.7 或被危機訊息震醒）：氣泡間停頓、補話延遲都壓到 CRISIS_GAP_MAX 以內。"""
        ctx = self.ctx
        rng = ctx.rng
        store = _mod("companion.memory.store")
        sent: list[str] = []
        bubbles = split_overlong(list(bubbles))    # 保護句不受字數上限：送出前切到 Discord 的 2000 字以內
        crisis = urgent or (appraisal is not None and getattr(appraisal, "distress_level", 0.0) >= 0.7)
        plan = await self._hesitate_plan(char, bubbles, sender, state, rel, appraisal, batch_text,
                                         guild_id=guild_id, user_id=user_id)
        for i, b in enumerate(bubbles):
            if i == 0:                         # 整輪打字預算：compose 0.5 = 同一對話連續聊天中（見呼叫端）
                hot = 0.0 < compose < 1.0
                typing_mod = _mod("companion.behavior.typing")
                round_cap, typed = typing_mod.round_typing_cap(hot), 0.0
            if sender.interrupted():
                await self._decision(char, user_id, "send_aborted", sent=len(sent), total=len(bubbles))
                break
            if i == 0 and rel is not None:     # 構思時間：想好要講什麼才開始打（不顯示正在輸入；提醒不需要）
                if compose > 0:
                    await ctx.clock.sleep(compose * compose_delay("".join(bubbles), char, _typing_state(state), rng))
            elif i > 0 and crisis:             # 危機：不等「對了…」的 20–60 秒，也不走分心長尾
                await ctx.clock.sleep(crisis_gap(rng))
            elif i > 0 and i == len(bubbles) - 1 and b.startswith(("對了", "欸")):
                await ctx.clock.sleep(addendum_delay(rng))
            elif i > 0:                        # 氣泡之間的短停頓（有長尾，不是固定值）
                await ctx.clock.sleep(bubble_gap(rng))
            if sender.interrupted():
                await self._decision(char, user_id, "send_aborted", sent=len(sent), total=len(bubbles))
                break
            tstate = _typing_state(state)
            d = typing_delay(b, char, tstate, rng, hot=hot, first=(i == 0))
            if crisis:
                d = min(d, CRISIS_TYPING_MAX)   # 危機：專線那一行不能因為「剛醒、打字慢」晚十幾秒才出現
            else:                               # 整輪打字總時間超過上限 → 後面的氣泡打快一點
                d = typing_mod.fit_round_budget(d, len(b), typed, len(bubbles) - i, round_cap)
            typed += d
            typo = maybe_typo(b, char, tstate, rng)
            rt = reply_to if (i == 0 and guild_id is not None) else None
            try:
                out = await self._deliver_bubble(char, b, sender, d=d, typo=typo, reply_to=rt, plan=plan, index=i,
                                                 user_id=user_id)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001  # HTTPException / Forbidden（例如私訊被關）
                log.warning("send bubble failed (%s, %s): %r", char.id, scope, e)
                await self._decision(char, user_id, "send_failed", sent=len(sent), total=len(bubbles),
                                     error=str(e)[:200])
                # 還沒送出的部分裡有專線 → 記成待補發（呼叫端的記帳照常走，不整個中斷）
                if self._has_crisis_number(bubbles[i:]) and not self._has_crisis_number(sent):
                    self._mark_line_owed(self._line_key(char.id, scope, user_id))
                break
            if out.interrupted:          # 打到一半停下來的時候，對方又傳了新訊息
                await self._decision(char, user_id, "send_aborted", sent=len(sent), total=len(bubbles))
                break
            sent += out.said
            for content, mid, retracted in out.rows:
                row_id = await store.log_message(ctx.db, ctx.clock, character_id=char.id, guild_id=guild_id,
                                                 channel_id=channel_id, author_id=0, role="assistant",
                                                 content=content, discord_msg_id=mid, scope_key=scope)
                if retracted:            # 害羞收回的那則：留著內容、標 deleted_at
                    await self._mark_retracted(row_id)
        return sent

    async def _send_with_media(self, char, bubbles: list[str], item: dict | None, sender, state, *, scope: str,
                               channel_id: int, guild_id, user_id: int, reply_to: int | None, rel=None,
                               appraisal=None, batch_text: str = "", compose: float = 1.0,
                               urgent: bool = False) -> list[str]:
        kw = dict(scope=scope, channel_id=channel_id, guild_id=guild_id, user_id=user_id, reply_to=reply_to)
        hes = dict(rel=rel, appraisal=appraisal, batch_text=batch_text)    # 只給 _send_bubbles（_send_media 不收）
        if urgent:            # 只在危機時才多傳這個參數（測試替身的 _send_bubbles 不一定認得）
            hes["urgent"] = True
        if item is None:
            return await self._send_bubbles(char, bubbles, sender, state, **kw, **hes, compose=compose)
        if not bubbles:
            ok = await self._send_media(char, item, sender, reply_to=reply_to if guild_id is not None else None, **{
                k: v for k, v in kw.items() if k != "reply_to"})
            return [self._media_tag(item)] if ok else []
        between = len(bubbles) >= 2 and self.ctx.rng.random() < 0.3
        head, tail = (bubbles[:-1], bubbles[-1:]) if between else (bubbles, [])
        sent = await self._send_bubbles(char, head, sender, state, **kw, **hes, compose=compose)
        if len(sent) == len(head) and not sender.interrupted():
            if await self._send_media(char, item, sender, reply_to=None, **{
                    k: v for k, v in kw.items() if k != "reply_to"}):
                sent.append(self._media_tag(item))
        if tail and not sender.interrupted():
            # 媒體後面補的那一則是同一段回覆的延續：不再算一次構思時間
            sent += await self._send_bubbles(char, tail, sender, state, **{**kw, "reply_to": None}, **hes, compose=0.0)
        return sent

    @staticmethod
    def _media_tag(item: dict) -> str:
        from companion.media.markers import media_tag
        return media_tag(item)

    async def _send_media(self, char, item: dict, sender, *, scope: str, channel_id: int, guild_id, user_id: int,
                          reply_to: int | None) -> bool:
        """送出一個媒體氣泡並記錄；送不出去（sender 不支援/失敗）回 False，不影響文字。"""
        ctx = self.ctx
        store = _mod("companion.memory.store")
        try:
            await asyncio.gather(sender.show_typing(ctx.rng.uniform(0.4, 1.2)), ctx.clock.sleep(0.5))
            fn = getattr(sender, "send_media", None)
            mid = 0
            if fn is not None:
                mid = await fn(item, reply_to=reply_to)
            elif item["kind"] == "emoji":
                mid = await sender.send(item.get("text") or f":{item['name']}:", reply_to=reply_to)
            elif item["kind"] == "gif" and item.get("url"):
                mid = await sender.send(item["url"], reply_to=reply_to)
            else:
                await self._decision(char, user_id, "media_unsupported", kind=item["kind"])
                return False
            if not mid:   # send_media 約定：失敗回 0
                await self._decision(char, user_id, "media_failed", kind=item["kind"])
                return False
            tag = self._media_tag(item)
            await store.log_message(ctx.db, ctx.clock, character_id=char.id, guild_id=guild_id,
                                    channel_id=channel_id, author_id=0, role="assistant", content=tag,
                                    discord_msg_id=mid, scope_key=scope)
            await self._decision(char, user_id, "media_sent", scope=scope, kind=item["kind"], name=item.get("name"))
            media = getattr(ctx, "media", None)
            if media is not None:
                await media.touch_used(item)
            return True
        except Exception:
            log.exception("send media failed")
            return False

    # ------------------------------------------------------------------ respond
    @staticmethod
    def _floor_release(sender) -> None:
        """放掉伺服器頻道的發言權（bot.ChannelFloor）：等回覆延遲、評估、按表情時不佔著同頻道其他人。"""
        fn = getattr(getattr(sender, "floor", None), "release", None)
        if callable(fn):
            fn()

    async def _floor_take(self, sender, urgent: bool) -> None:
        """要開始「生成＋送出」了：拿回發言權，同頻道兩個回覆的打字時段不重疊。危機不排隊。"""
        if urgent:
            return
        fn = getattr(getattr(sender, "floor", None), "take", None)
        if callable(fn):
            res = fn()
            if inspect.isawaitable(res):
                await res

    async def _wait_reply(self, delay: float, sender: Sender) -> None:
        """等到該回的時候。對方又傳了新訊息就不等了：這則會作廢，新的那批排在後面，不該陪它等完。"""
        end = self.ctx.clock.now() + delay
        while not sender.interrupted():
            left = end - self.ctx.clock.now()
            if left <= 0:
                return
            await self.ctx.clock.sleep(min(left, 2.0))

    async def respond(self, char: Obj, batch: list[Msg], sender: Sender) -> bool:
        """回 True = 真的有送出回覆。被打斷、一個字都沒送就作廢時會在 sender 標 abandoned（見 _mark_abandoned）。"""
        return await self._respond(char, batch, sender, mode="normal", log_user=True)

    @staticmethod
    def _mark_abandoned(sender) -> None:
        """這批被打斷、一個字都沒送出就作廢了：在 sender 上標記，bot 層才知道合併批裡其他人的 @ 沒人回，
        要把他們的訊息重新送回處理流程（見 CharacterBot._requeue_others）。排成晚回、決定不回不算作廢。"""
        try:
            sender.abandoned = True
        except Exception:
            pass

    async def log_user_batch(self, char: Obj, batch: list[Msg]) -> None:
        """把使用者這批訊息記進對話紀錄（不回覆）。bot 層在排發言權時被打斷、整批放棄時也用這個：
        訊息照樣留在歷史裡，下一批回覆看得到。"""
        if not batch:
            return
        store = _mod("companion.memory.store")
        last = batch[-1]
        scope = f"ch:{last.channel_id}" if last.guild_id is not None else f"dm:{last.author_id}"
        for m in batch:
            # 同一則訊息只記一次：合併批被打斷後，其他人的訊息會重新送回處理流程（bot._requeue_others），
            # 那時又會走到這裡
            logged = m.__dict__.setdefault("_logged_by", set())
            if char.id in logged:
                continue
            await store.log_message(self.ctx.db, self.ctx.clock, character_id=char.id, guild_id=m.guild_id,
                                    channel_id=m.channel_id, author_id=m.author_id, role="user",
                                    content=m.content, discord_msg_id=m.discord_id, scope_key=scope,
                                    author_name=m.author_name)
            logged.add(char.id)

    @staticmethod
    def _by_author(batch: list[Msg]) -> dict[int, list[Msg]]:
        out: dict[int, list[Msg]] = {}
        for m in batch:
            out.setdefault(m.author_id, []).append(m)
        return out

    async def _author_books(self, char: Obj, groups: dict[int, list[Msg]], *, state, activity, history,
                            in_guild: bool, lead_uid: int, lead_rel) -> dict[int, tuple]:
        """合併批次（同頻道好幾個人一起 @）的記帳用：每個作者只用自己的那幾則訊息評估，
        關係深度、互動、張力、專線冷卻才不會把別人的話算到帶頭的人身上。
        回傳 {作者: (關係, 評估, 文字)}；評估失敗就用中性評估＋危機關鍵字保底。"""
        recent = [{"role": h["role"] if h["role"] == "assistant" else "user", "name": h["name"],
                   "content": h["content"]} for h in history[-4:]]

        async def one(a: int, msgs: list[Msg]):
            rel_a = lead_rel if a == lead_uid else await self.ctx.rel.get(char.id, a)
            text = self._batch_text(msgs, in_guild)
            try:
                ap = await _mod("companion.state.appraisal").appraise(
                    self.ctx.llm, char, state=state, rel=rel_a, activity=activity, recent=recent, batch_text=text)
                ap = apply_keyword_floor(ap, text) or ap
            except Exception:
                log.exception("per-author appraise failed; using default")
                ap = apply_keyword_floor(Appraisal(), text, failed=True)
            return a, (rel_a, ap, text)

        return dict(await asyncio.gather(*(one(a, ms) for a, ms in groups.items())))

    def _line_uid(self, char: Obj, scope: str, uid: int, books: dict) -> int:
        """專線冷卻記在誰身上：合併批次裡說出危機話的那個作者（distress 最高的）；
        沒有人在危機中但有人欠著專線，就是那個人；其他情況是帶頭的人。"""
        if not books:
            return uid
        hits = [a for a, (_, ap, _) in books.items() if float(getattr(ap, "distress_level", 0.0) or 0.0) >= 0.7]
        if hits:
            return max(hits, key=lambda a: float(books[a][1].distress_level or 0.0))
        if self._line_owed(self._line_key(char.id, scope, uid)):
            return uid
        for a in books:
            if self._line_owed(self._line_key(char.id, scope, a)):
                return a
        return uid

    async def _respond(self, char: Obj, batch: list[Msg], sender: Sender, *, mode: str, log_user: bool,
                       late_info: dict | None = None, chime_hint: str = "") -> bool:
        # 併進這次回覆的「睡醒再回」先標 absorbing（排程器只撿 pending，不會同時又回一次）；
        # 這次真的有送出才改 merged，被打斷、模型出錯、回覆為空或例外 → 改回 pending，讓原排程照常回舊訊息
        absorbing: list[int] = []
        ok = False
        reserved: list[tuple] = []
        token = _LINE_RESERVED.set(reserved)
        try:
            ok = await self._respond_core(char, batch, sender, mode=mode, log_user=log_user, late_info=late_info,
                                          chime_hint=chime_hint, absorbing=absorbing)
            return ok
        finally:
            _LINE_RESERVED.reset(token)
            self._settle_line_reservations(char, reserved)
            if absorbing:
                await self._settle_absorbed(absorbing, ok)

    def _settle_line_reservations(self, char, keys: list[tuple]) -> None:
        """這次回覆佔了專線位置，卻沒走到「送出（done）」或「待補發（owed）」就結束了（例外、取消）：
        清掉佔位並記成待補發，下一輪由誰接都會補上；不然別的角色會因為這個佔位一直不附。"""
        inflight = self.__dict__.get("_crisis_line_inflight", {})
        for key in keys:
            cur = inflight.get(key)
            if cur is not None and cur[0] == char.id:
                log.warning("crisis line reservation left unsettled (%s, %s): mark owed", char.id, key)
                self._mark_line_owed(key)       # 會一併清掉佔位

    async def _settle_absorbed(self, ids: list[int], sent: bool) -> None:
        new = "merged" if sent else "pending"
        for aid in ids:
            try:
                await self.ctx.db.execute(
                    "UPDATE scheduled_actions SET status=? WHERE id=? AND status='absorbing'", (new, aid))
            except Exception:
                log.exception("settle absorbed wake_reply %s failed", aid)

    async def _respond_core(self, char: Obj, batch: list[Msg], sender: Sender, *, mode: str, log_user: bool,
                            late_info: dict | None, chime_hint: str, absorbing: list[int]) -> bool:
        ctx = self.ctx
        if not batch:
            return False
        rng, clock, cfg = ctx.rng, ctx.clock, self.cfg
        last = batch[-1]
        uid = last.author_id
        in_guild = last.guild_id is not None
        scope = f"ch:{last.channel_id}" if in_guild else f"dm:{uid}"
        # 評估、等回覆延遲（上班可能十幾二十分鐘）、按表情的等待都不佔頻道發言權；要生成時再拿回來
        self._floor_release(sender)
        line_key = self._line_key(char.id, scope, uid)
        line_owed = self._line_owed(line_key)
        await self._apply_edits(batch)   # 等待期間被改字的訊息換成最新版
        rel = await ctx.rel.get(char.id, uid)
        settings = await self._user_settings(uid)
        user_name = settings.get("call_me") or rel.nickname or last.author_name
        history = await self._load_history(char, scope, batch, user_name, in_guild)
        if log_user:
            await self.log_user_batch(char, batch)
        state = await ctx.state.get(char)
        activity: Activity = await ctx.sched.current_activity(char)
        batch_text = self._batch_text(batch, in_guild)
        reminding = False     # 這次要跟對方講提醒的事（剛記下、要問幾點…，或睡著/晚回時欠著的）
        if mode != "chime":
            if mode == "normal":
                await self.take_reminders(char, batch, sender)
            reminding = await self._reminder_waiting(char, uid, last.channel_id)

        # --- appraisal
        if mode == "chime":
            # 插話不跑模型評估，但危機關鍵字保底照做：群組裡沒標記角色說「不想活」，插話也要接住、附專線
            appraisal = apply_keyword_floor(Appraisal(reply_need="short"), batch_text, failed=True)
        else:
            try:
                appraisal = await _mod("companion.state.appraisal").appraise(
                    ctx.llm, char, state=state, rel=rel, activity=activity,
                    recent=[{"role": h["role"] if h["role"] == "assistant" else "user", "name": h["name"],
                             "content": h["content"]} for h in history[-4:]],
                    batch_text=batch_text)
            except Exception:
                log.exception("appraise failed; using default")
                appraisal = apply_keyword_floor(Appraisal(), batch_text, failed=True)
            else:
                # 危機關鍵字保底（appraise 內部也會做；這裡再保一次，換了評估實作也不會漏）
                appraisal = apply_keyword_floor(appraisal, batch_text) or appraisal
        if reminding:
            if appraisal.reply_need in ("none", "react"):     # 一定要用文字講清楚時間
                appraisal.reply_need = "short"
            appraisal.tool_kinds = [k for k in appraisal.tool_kinds if k != "calc"]   # 日期已經算好了
            appraisal.needs_tool = bool(appraisal.tool_kinds)

        # 合併批次（好幾個人一起 @）：關係、張力、專線冷卻按作者分開記，各自只看自己說的話
        # （插話的歸屬另外處理；角色自己的心情 apply_impact 仍看整批）
        groups = self._by_author(batch) if mode != "chime" else {}
        books: dict = {}
        if len(groups) > 1:
            books = await self._author_books(char, groups, state=state, activity=activity, history=history,
                                             in_guild=in_guild, lead_uid=uid, lead_rel=rel)
        line_uid = self._line_uid(char, scope, uid, books)
        if line_uid != uid:
            line_key = self._line_key(char.id, scope, line_uid)
            line_owed = self._line_owed(line_key)
        if books:
            up = None
            for a, (rel_a, ap_a, text_a) in books.items():
                u = await self._tension_update(char, a, rel_a, ap_a, text_a, in_guild=in_guild, mode=mode)
                if a == uid:
                    up = u
        else:
            up = await self._tension_update(char, uid, rel, appraisal, batch_text, in_guild=in_guild, mode=mode)

        async def after(sent_n: int):
            try:
                await ctx.state.apply_impact(char, appraisal.valence_impact, appraisal.intensity,
                                             energy_cost=0.01 * sent_n)
                interact = getattr(ctx.state, "apply_interaction", None)   # v7 細部狀態（寂寞/無聊/煩躁…）
                if interact is not None:
                    await interact(char, appraisal)
                if keyword_floor_suppressed():   # 接別的角色的話（插話）：那不是這個真人說的，不記在他身上
                    pass
                elif books:                       # 合併批次：每個作者用自己的話記帳
                    for a, (_, ap_a, text_a) in books.items():
                        await ctx.rel.on_interaction(char, a, ap_a, text=text_a)
                        await ctx.mem.note_message(char, a, scope)
                else:
                    await ctx.rel.on_interaction(char, uid, appraisal, text=batch_text)
                    await ctx.mem.note_message(char, uid, scope)
            except Exception:
                log.exception("post-reply bookkeeping failed")

        if appraisal.reply_need in ("none", "react") and (appraisal.distress_level >= 0.7 or line_owed):
            appraisal.reply_need = "short"     # 危機時（或上一輪專線被打斷沒送出）不能不回或只按表情：一定用文字回
        if appraisal.reply_need in ("none", "react"):     # 已經決定不用文字回：偶爾打了幾秒字又停掉
            await self._ghost_typing(char, uid, rel, state, activity, appraisal, batch_text, sender,
                                     in_guild=in_guild, mode=mode)
        if appraisal.reply_need == "none":
            await self._decision(char, uid, "no_reply", reason="appraisal_none")
            await after(0)
            return False
        if appraisal.reply_need == "react":
            emoji = appraisal.react_emoji or "👍"
            if not await self._react_when_available(char, uid, rel, state, activity, appraisal, sender, mode):
                await after(0)
                return False
            try:
                await sender.react(last.discord_id, emoji)
            except Exception:
                log.exception("react failed")
            await self._decision(char, uid, "react", emoji=emoji)
            await after(0)
            return False

        # --- delay / sleeping
        woke = mode == "wake"
        crisis_woke = False   # 原本在睡、被危機訊息震醒（照樣秒回，提示詞說明是被吵醒的）
        still_awake = False   # 震醒後的後續輪次（已經醒著在陪）：只給輕提示，不再每輪說剛被吵醒
        continuous = False    # 同一對話連續聊天中（不受注意力槽影響）
        timing = None
        reply_to_id = last.discord_id
        if mode == "normal":
            if decide.timing_cfg(cfg) is None:
                delay = decide.reply_delay(activity, state, rel, appraisal, rng, cfg)
            else:
                pending = await self._pending_late(char.id, uid, last.channel_id)
                for _attempt in range(2):
                    tctx = await self._timing_context(char, uid, scope, batch, batch_text, rel, appraisal, last,
                                                      pending)
                    tctx["tension"] = rel.tension   # 吵架張力（已套用 distress 安全規則）
                    if reminding:
                        tctx["force"] = tctx["force"] or "reminder"
                    timing = decide.plan_reply_timing(activity, state, rel, appraisal, rng, cfg, tctx)
                    continuous = decide.is_continuous(cfg, tctx)
                    await self._decision(char, uid, "timing", mode=timing.mode, delay=timing.delay_s,
                                         forced=timing.forced, reasons=timing.reasons, probs=timing.probs,
                                         ack=timing.ack, pending=bool(pending))
                    if not pending or timing.mode == "sleep":
                        break
                    takeover = timing.forced in decide._STRONG_FORCED or reminding
                    if not takeover:
                        if await self._merge_late(char, uid, pending, batch, appraisal, timing):
                            return False
                    else:
                        claimed = await self._claim_scheduled(pending["id"], "pending", "merged")
                        if claimed is not None:
                            old = self._msgs_from_payload(json.loads(claimed.get("payload_json") or "{}"))
                            await self._decision(char, uid, "late_reply_takeover", id=pending["id"],
                                                 reason=timing.forced)
                            ids = {m.discord_id for m in batch}
                            batch = [m for m in old if m.discord_id not in ids] + batch
                            history = await self._load_history(char, scope, batch, user_name, in_guild)
                            batch_text = self._batch_text(batch, in_guild)
                            break
                    # 排程器剛好把這列撿走（正在回或已經回完）：舊訊息由它負責，
                    # 這批當作沒有排著的晚回，重新決定時機（剛回完通常就是連續對話，不會再晚回）
                    await self._decision(char, uid, "late_reply_race", id=pending["id"])
                    pending = None
                delay = None if timing.mode == "sleep" else timing.delay_s
                if not pending and timing.mode in ("late", "very_late"):
                    await self._schedule_late(char, uid, batch, appraisal, timing, sender, scope)
                    return False
                if pending is not None and timing.mode == "sleep":
                    claimed = await self._claim_scheduled(pending["id"], "pending", "merged")
                    if claimed is not None:
                        old = self._msgs_from_payload(json.loads(claimed.get("payload_json") or "{}"))
                        ids = {m.discord_id for m in batch}
                        batch = [m for m in old if m.discord_id not in ids] + batch
            crisis_woke = bool(timing.woken) if timing is not None else decide.woken_by_crisis(activity, appraisal)
            if crisis_woke and self._crisis_awake(char.id, scope):
                still_awake = True     # 之前那輪就被震醒了，這輪又是危機訊息：一樣只給輕提示
            if delay is None and self._crisis_awake(char.id, scope):
                # 剛被危機訊息吵醒、還在陪對方：這段對話裡不會又「睡著、明天再回」
                delay, crisis_woke, still_awake = rng.uniform(3.0, 15.0), True, True
                await self._decision(char, uid, "still_awake_after_crisis")
            if crisis_woke:
                batch, merged = await self._absorb_wake_replies(char, uid, last.channel_id, batch, absorbing)
                await self._decision(char, uid, "woken_by_crisis", merged_wake_replies=merged)
                if merged:
                    history = await self._load_history(char, scope, batch, user_name, in_guild)
                    batch_text = self._batch_text(batch, in_guild)
            if delay is None:
                if decide.wake_exception(rel, appraisal, rng):
                    delay = tailed_delay(rng, 30.0, 120.0)
                    woke = True
                    await self._decision(char, uid, "woken_up", affection=rel.affection)
                else:
                    await self._schedule_wake(char, uid, batch, activity)
                    return False
        elif mode == "wake":       # 到期時間已含起床到看手機的延遲（_schedule_wake）；這裡只是點開來
            delay = tailed_delay(rng, 5.0, 30.0)
        elif mode == "late":
            if activity.name == "sleep":   # 到點時剛好睡著：改成睡醒再回
                await self._schedule_wake(char, uid, batch, activity)
                return False
            delay = tailed_delay(rng, 2.0, 8.0)
            reply_to_id = (late_info or {}).get("reply_to") or last.discord_id
        elif appraisal.distress_level >= 0.7:   # 插話接住危機訊息：用危機延遲，不用一般插話的 2–12 秒
            delay = crisis_delay(rng)
        else:
            delay = tailed_delay(rng, 2.0, 12.0)
        if mode in ("normal", "late") and not crisis_woke:
            # 起床到看手機的空窗裡對方又傳訊息、這次就回了：排著的「睡醒再回」併進這次，不然之後又回一次舊訊息
            batch, merged = await self._absorb_wake_replies(char, uid, last.channel_id, batch, absorbing)
            if merged:
                await self._decision(char, uid, "wake_reply_absorbed", merged=merged)
                history = await self._load_history(char, scope, batch, user_name, in_guild)
                batch_text = self._batch_text(batch, in_guild)
        if reminding:         # 就算在忙，也會先回一句「好，三點叫你」
            delay = min(delay, tailed_delay(rng, 4.0, 20.0))
        # 危機（distress ≥ 0.7，含被震醒、震醒後還醒著陪）：不加閱讀時間與構思時間，維持 1–5 秒級開始打字
        urgent = appraisal.distress_level >= 0.7 or crisis_woke
        if not urgent:
            delay += read_delay(batch_text, rng)      # 看完對方訊息的時間（很短，與長度成正比）
        if mode == "normal":  # 同時好幾個地方找它：一個一個回（危機/難過、同一對話連續聊天除外）
            delay = await self._attention_gate(char, uid, scope, delay, appraisal, continuous)
        await self._decision(char, uid, "reply", delay=round(delay, 1), activity=activity.name, mode=mode,
                             need=appraisal.reply_need)
        await self._wait_reply(delay, sender)
        if sender.interrupted():
            await self._decision(char, uid, "interrupted_before_reply")
            self._owe_crisis_line(char, scope, line_uid, appraisal)
            self._mark_abandoned(sender)
            return False
        await self._floor_take(sender, urgent)      # 從這裡開始「生成＋送出」：同頻道一次一個（危機不排隊）
        if sender.interrupted():                    # 排隊等發言權時對方又傳了：這批作廢
            await self._decision(char, uid, "interrupted_before_reply")
            self._owe_crisis_line(char, scope, line_uid, appraisal)
            self._mark_abandoned(sender)
            return False
        if in_guild:     # 排隊等發言權的時候，別的角色/別人可能剛說了話：輪到自己生成時重新載入群組歷史
            history = await self._load_history(char, scope, batch, user_name, in_guild)

        # --- 漏看：連發好幾則時偶爾只看到一部分（只在 normal / late；漏看的照樣在資料庫裡）
        seen, overlooked = await self._overlook_pick(char, uid, batch, appraisal, activity, state, mode, in_guild,
                                                     scope=scope, rel=rel, keep_ids={reply_to_id})
        if overlooked:
            batch_text = self._batch_text(seen, in_guild)

        # --- context
        query = " ".join(x for x in [
            appraisal.retrieval_query,
            next((h["content"] for h in reversed(history) if h["role"] == "assistant"), ""),
            batch_text] if x)
        memories: list[str] = []
        try:
            memories = await ctx.mem.recall(char, uid, query, in_guild=in_guild)
        except Exception:
            log.exception("recall failed")
        if memories and appraisal.distress_level >= 0.5:   # 對方難過時不裝模糊：想起的事照實講、不反問確認
            memories = sharpen_lines(memories)
        profile = diary = ""
        followups: list[dict] = []
        if not in_guild:   # 群組裡不帶私人檔案
            try:
                profile = await ctx.mem.profile(char, uid)
                diary = await ctx.mem.latest_diary(char, uid)
                followups = await ctx.mem.due_followups(char, uid)
            except Exception:
                log.exception("profile/diary lookup failed")
        try:
            events = await ctx.sched.today_events(char)
        except Exception:
            events = []
        state_desc, rel_desc = await self._describe(char, state, rel)
        if not in_guild:       # 心事、對方的城市只在私訊裡存在；伺服器的提示詞完全不會出現
            rel_desc = "\n".join(x for x in (rel_desc, await self._secret_context(char, uid, rel),
                                              await self._user_weather_line(uid)) if x)
        now_local = clock.local(self._tz(char))
        forced = "short" if mode in ("chime", "wake") else None
        plan = self.choose_plan(appraisal, batch_text, state, rng, forced)
        plan = self._plan_tension(plan, rel, appraisal, rng)
        hints = self._hints(history, char, now_local, appraisal, mode, woke, has_followups=bool(followups))
        if NO_Q_HINT in hints:
            followups = []     # 這輪不問問題，想順口問的事留到下次
        if chime_hint:         # 不是一般插話：換掉「看到想插一句」那句
            hints[-1] = chime_hint
        if crisis_woke:
            hints.append(STILL_AWAKE_HINT if still_awake else CRISIS_WOKE_HINT)
        serious = appraisal.distress_level >= 0.7    # 對方很難過時不管重複，該說的話（例如求助資訊）可以再說
        own = [] if serious else await self._own_rows(char, scope)
        rep_hints, events, habit = self._repeat_hints(char, own, state, events, batch_text=batch_text,
                                                      names=(user_name, *(m.author_name for m in batch)))
        hints += rep_hints
        hints += await self._human_hints(char, uid, rel, appraisal, mode, in_guild, scope, up, batch_text=batch_text)
        if not in_guild and mode != "chime":   # 對方在平常不會出現的時間來（特別晚還醒著／特別早起）：一天最多提一次，只在私訊
            rh = await self._rhythm_hint(char, uid, in_guild, now_local, at_ts=last.created_at, rel=rel,
                                         appraisal=appraisal)
            if rh:
                hints.append(rh)
        hints += retract_hints(history)          # 歷史裡有自己收回的話 → 別模仿括號寫法
        hints += await self._mimic_hints(char, uid, rel, appraisal, mode, in_guild)   # 學對方的說話方式、越熟越隨便
        if getattr(appraisal, "memory_correction", False) and hasattr(ctx.mem, "correct_async"):
            try:   # 對話中的記憶更正：背景修正記憶，本輪只加一行提示讓回覆自然承認
                ctx.mem.correct_async(char, uid, batch_text, getattr(appraisal, "correction_hint", ""),
                                      in_guild=in_guild)
                hints.append("對方剛剛在更正你記錯或記得不對的事：自然地承認（像「喔對欸，我記錯了」），"
                             "不要辯解、不要長篇道歉，之後以對方說的為準。")
            except Exception:
                log.exception("memory correction hand-off failed")
        if mode == "late":
            hints.append(self._late_hint(late_info or {}, len(batch)))
        rem_meta: dict = {}
        if reminding:
            rem_hints, rem_meta = await self._reminder_hints(char, uid, last, settings)
            hints += rem_hints
            if rem_hints:
                plan = "deep" if rem_meta.get("many") else "normal" if plan == "short" else plan
        elif mode != "chime":
            hints += await self._reminder_context(char, uid, last, settings, batch_text)
        tool_names = self._tool_names(appraisal, batch, mode)
        if "pyeval" in tool_names and not self._pyeval_users_ok(history, batch):
            tool_names = set(tool_names) - {"pyeval"}
        tools_on = bool(tool_names and self._tool_allowed(history, batch))
        news_hint = self._news_hint(batch_text)
        if news_hint:
            hints.append(news_hint)
        life_hints, life_meta = await self._life_hints(
            char, uid, rel, state, activity, appraisal, batch_text, mode=mode, in_guild=in_guild, scope=scope,
            now_local=now_local, busy=reminding or tools_on, turns=len(history))
        hints += life_hints
        hints += await self._overlook_hints(char, uid, scope, batch_text, mode, appraisal=appraisal,
                                            activity=activity, busy=reminding or tools_on or bool(life_hints))
        if life_meta.get("kind") == "wind_down":
            plan, followups = "short", []         # 要收尾了，就別再問東問西
        elif life_meta.get("plan") and plan == "short":
            plan = life_meta["plan"]
        media = getattr(ctx, "media", None)
        offer = None
        if media is not None:
            offer = await media.prepare_offer(
                char, scope=scope, guild_id=last.guild_id, plan=plan, appraisal=appraisal, rel=rel, state=state,
                mode=mode, history=history, query=appraisal.retrieval_query or batch_text)
        media_kw = {"media_block": offer.block} if offer else {}
        messages = build_chat_messages(
            cfg=cfg, char=char, user_name=user_name, profile=profile, memories=memories, diary=diary,
            followups=[f["question"] for f in followups], state_desc=state_desc, rel_desc=rel_desc,
            activity=activity, today_events=events, now_local=now_local, plan=plan, hints=hints,
            history=history, batch_text=batch_text, in_guild=in_guild, tool_enabled=tools_on, **media_kw)
        params, reasoning = await self._llm_params(char, state, plan, history,
                                                   [user_name] + [m.author_name for m in batch], habit)
        self.__dict__.setdefault("_last_prompt", {})[(char.id, uid)] = messages     # /debug prompt 用，只留在記憶體
        n_msgs = len(messages)      # 用過工具時 _chat 會往後加訊息
        try:
            res = await self._chat(char, messages, params, reasoning, tool_names if tools_on else None, uid,
                                   f"{char.id}:{scope}", batch_files=self._batch_files(batch), sender=sender,
                                   critical=urgent)
        except Exception as e:  # noqa: BLE001
            log.exception("chat failed")
            await self._decision(char, uid, "llm_error", error=str(e)[:200])
            # 專線記在說出危機話的人身上（合併批次時不一定是帶頭者）
            return await self._llm_failed_fallback(char, line_uid, scope, last, sender, state, appraisal, e, after)
        if own and len(messages) == n_msgs and not asked_to_repeat(batch_text):
            res = await self._retry_if_repeat(char, uid, res, messages, own, purpose="chat", params=params,
                                              reasoning=reasoning, session_id=f"{char.id}:{scope}",
                                              critical=urgent)
        reply_text, picked = res.text, None
        if media is not None:   # 標記一律剝掉，即使這輪沒有提供候選
            reply_text, picked = media.extract(res.text, offer)
        bubbles = postprocess(reply_text, plan=plan, char=char, state=state, rel=rel, rng=rng, cfg=cfg,
                              truncated=(res.finish_reason == "length"), user_text=batch_text,   # 對方要求照打時放寬長度
                              **self._mimic_post(char, uid, rel, appraisal))
        if rem_meta.get("times") and bubbles:
            bubbles = self._reminder_confirm(bubbles, rem_meta)
        media_item = None
        if picked is not None and offer is not None:
            # 只有標記（沒有文字）時直接送；有文字時再過機率閘門
            if not bubbles or rng.random() < offer.p_send:
                media_item = await media.resolve(picked, char)
            else:
                await self._decision(char, uid, "media_gate_skip", p=round(offer.p_send, 3))
        if not bubbles and media_item is None:
            await self._decision(char, uid, "empty_reply")
            # 模型沒回任何東西，但對方在危機中：專線那一則照樣送（不算真的回了，併進來的舊訊息照常還原）
            line = self._ensure_crisis_line(char, scope, [], appraisal, line_uid)
            n = 0
            if line:
                done = await self._send_bubbles(char, line, sender, state, scope=scope, channel_id=last.channel_id,
                                                guild_id=last.guild_id, user_id=uid, reply_to=None, urgent=True)
                if done and self._has_crisis_number(done):
                    self._crisis_line_done(line_key, appraisal)
                    await self._decision(char, uid, "crisis_line_only")
                else:
                    self._owe_crisis_line(char, scope, line_uid, appraisal)
                n = len(done)
            await after(n)
            return False
        bubbles = self._ensure_crisis_line(char, scope, bubbles, appraisal, line_uid)   # 危機時保證附上專線
        line_planned = self._has_crisis_number(bubbles)
        sent = await self._send_with_media(char, bubbles, media_item, sender, state, scope=scope,
                                           channel_id=last.channel_id, guild_id=last.guild_id, user_id=uid,
                                           reply_to=reply_to_id, rel=rel, appraisal=appraisal,
                                           batch_text=batch_text, compose=0.0 if urgent else 0.5 if continuous else 1.0,
                                           urgent=urgent)
        await after(len(sent))
        if not sent and sender.interrupted():
            self._mark_abandoned(sender)
        if sent and self._has_crisis_number(sent):
            self._crisis_line_done(line_key, appraisal)        # 真的送出去才算附過
        elif line_planned and self._crisis_numbers():
            # 專線排在最後一則，對方連續傳訊息把送出打斷了：記成待補發，下一輪不管 distress 多少都補上
            self._mark_line_owed(line_key)
            await self._decision(char, uid, "crisis_line_owed")
        if sent:
            self._attention_claim(char.id, scope, clock.now())   # 剛在這裡回完：注意力還在這個對話
            if crisis_woke:
                self.__dict__.setdefault("_crisis_awake_at", {})[(char.id, scope)] = clock.now()
        if sent and memories and hasattr(ctx.mem, "note_spoken"):   # 真的說出口的記憶才記上（翻舊帳冷卻）
            try:
                await ctx.mem.note_spoken(char, uid, "\n".join(str(x) for x in sent))
            except Exception:
                log.exception("note_spoken failed")
        await self._overlook_sent(char, uid, scope, overlooked, sent)
        if sent and rem_meta:
            await self._reminder_clear(char, uid, last.channel_id, rem_meta)
        if sent and life_meta:
            await self._life_sent(char, uid, life_meta, sent)
        if sent and followups and any(_is_q(s) for s in sent):
            for f in followups:
                try:
                    await ctx.mem.mark_followup_done(f["id"])
                except Exception:
                    log.exception("mark_followup_done failed")
        return bool(sent)

    # ------------------------------------------------------------------ late reply
    @staticmethod
    def _msgs_from_payload(payload: dict) -> list[Msg]:
        fields = {f.name for f in dataclasses.fields(Msg)}
        return [Msg(**{k: v for k, v in d.items() if k in fields}) for d in payload.get("msgs", [])]

    async def _db_rowcount(self, sql: str, params=()) -> int:
        """執行一個 UPDATE，回傳實際改到幾列（搶佔排程列用：看 rowcount 決定由誰處理）。
        正式的 DB（aiosqlite）在它自己的寫入鎖裡執行；測試替身（同步 sqlite、沒有讓出點）用 changes()。"""
        db = self.ctx.db
        conn, lock = getattr(db, "_conn", None), getattr(db, "_lock", None)
        if conn is not None and lock is not None:
            async with lock:
                cur = await conn.execute(sql, tuple(params))
                n = cur.rowcount
                await cur.close()
                await conn.commit()
            return int(n or 0)
        await db.execute(sql, params)
        try:
            row = await db.fetchone("SELECT changes() AS n")
            return int((row or {}).get("n") or 0)
        except Exception:
            return 1

    async def _claim_scheduled(self, aid: int, frm: str, to: str) -> dict | None:
        """原子地把排程列從 frm 改成 to（UPDATE … WHERE status=frm）。搶到了回最新的那一列（含期間併進來的訊息），
        別人先搶走回 None。"""
        n = await self._db_rowcount("UPDATE scheduled_actions SET status=? WHERE id=? AND status=?", (to, aid, frm))
        if not n:
            return None
        row = await self.ctx.db.fetchone("SELECT * FROM scheduled_actions WHERE id=?", (aid,))
        return row or {"id": aid, "status": to}

    async def _pending_late(self, char_id: str, uid: int, channel_id: int):
        try:
            return await self.ctx.db.fetchone(
                "SELECT * FROM scheduled_actions WHERE character_id=? AND user_id=? AND channel_id=? "
                "AND kind='late_reply' AND status='pending' ORDER BY id LIMIT 1", (char_id, uid, channel_id))
        except Exception:
            log.exception("pending late lookup failed")
            return None

    async def _timing_context(self, char, uid, scope, batch, batch_text, rel, appraisal, last, pending) -> dict:
        ctx = self.ctx
        now = ctx.clock.now()
        store = _mod("companion.memory.store")
        ids = {m.discord_id for m in batch}
        try:
            rows = await store.recent_messages(ctx.db, char.id, scope, 14)
        except Exception:
            rows = []
        rows = [r for r in rows if not (r.get("role") == "user" and r.get("discord_msg_id") in ids)]
        mine = [r for r in rows if r.get("role") == "assistant"]
        heat = (now - float(mine[-1]["created_at"])) if mine else None
        silence = (now - float(rows[-1]["created_at"])) if rows else None
        tz = self._tz(char)
        local = ctx.clock.local(tz)
        day_start = local.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        late_rows = []
        try:
            late_rows = await ctx.db.fetchall(
                "SELECT ts FROM decision_log WHERE character_id=? AND user_id=? AND decision='late_reply_scheduled' "
                "AND ts>=? ORDER BY ts", (char.id, uid, day_start - 86400.0))
        except Exception:
            pass
        today = [r for r in late_rows if r["ts"] >= day_start]
        force = ""
        is_owner = getattr(ctx.access, "is_owner", None)
        if is_owner is not None and is_owner(uid) and batch_text.lstrip().startswith(("/", "!")):
            force = "owner_cmd"
        continuous = False
        if pending is not None:
            continuous = self._pending_continuous(pending, now)
        return {"char": char, "local_hour": local.hour + local.minute / 60.0, "heat_gap_s": heat,
                "silence_s": silence, "batch_text": batch_text, "force": force, "continuous": continuous,
                "last_assistant_question": bool(rows and rows[-1].get("role") == "assistant"
                                                and _is_q(rows[-1].get("content", ""))),
                "late_today": len(today),
                "since_last_late_s": (now - late_rows[-1]["ts"]) if late_rows else None,
                "tool_enabled": bool(_sub(_sub(self.cfg, "pyeval"), "enabled", False))}

    def _pending_continuous(self, pending: dict, now: float) -> bool:
        try:
            payload = json.loads(pending.get("payload_json") or "{}")
        except Exception:
            return False
        win = float(_sub(decide.timing_cfg(self.cfg), "continuous_window_min", 10)) * 60.0
        return now - float(payload.get("last_msg_ts", 0.0)) <= win

    async def _merge_late(self, char, uid, pending: dict, batch: list[Msg], appraisal: Appraisal, timing) -> bool:
        """排程中的晚回又收到新訊息：併進同一列，不開第二個計時器。使用者持續在聊或很急 → 提前。
        只併進還是 pending 的列；排程器已經撿走（running/done）就回 False，呼叫端自己處理這批。"""
        ctx = self.ctx
        now = ctx.clock.now()
        payload = json.loads(pending["payload_json"] or "{}")
        continuous = self._pending_continuous(pending, now)
        old_text = " ".join(m.get("content", "") for m in payload.get("msgs", []))
        new_text = " ".join(m.content or "" for m in batch)
        qn = new_text.count("?") + new_text.count("？")
        urgent = (appraisal.intensity >= 0.5 or qn >= 2 or (qn >= 1 and ("?" in old_text or "？" in old_text))
                  or bool(timing.forced))
        payload.setdefault("msgs", []).extend(dataclasses.asdict(m) for m in batch)
        payload["last_msg_ts"] = now
        due = float(pending["due_at"])
        pulled = False
        if continuous or urgent:
            new_due = now + ctx.rng.uniform(15.0, 45.0)
            if new_due < due:
                due, pulled = new_due, True
        n = await self._db_rowcount(
            "UPDATE scheduled_actions SET payload_json=?, due_at=? WHERE id=? AND status='pending'",
            (json.dumps(payload, ensure_ascii=False, default=str), due, pending["id"]))
        if not n:      # 這列已經被排程器撿走（running/done）：併進去也不會有人回
            return False
        await self._decision(char, uid, "late_reply_merged", id=pending["id"], n=len(payload["msgs"]),
                             pulled_forward=pulled, continuous=continuous, urgent=urgent, due_at=due)
        return True

    async def _schedule_late(self, char, uid, batch: list[Msg], appraisal: Appraisal, timing, sender, scope) -> None:
        ctx = self.ctx
        now = ctx.clock.now()
        last = batch[-1]
        due = now + float(timing.delay_s)
        payload = {
            "channel_id": last.channel_id, "guild_id": last.guild_id,
            "msgs": [dataclasses.asdict(m) for m in batch], "reply_to": last.discord_id,
            "appraisal": {"reply_need": appraisal.reply_need, "intensity": appraisal.intensity,
                          "user_emotion": appraisal.user_emotion, "distress_level": appraisal.distress_level},
            "timing": {"mode": timing.mode, "delay_s": timing.delay_s, "scheduled_at": now},
            "seen_marker": timing.seen_marker, "last_msg_ts": now,
        }
        await ctx.db.execute(
            "INSERT INTO scheduled_actions(character_id, user_id, channel_id, kind, due_at, payload_json, status) "
            "VALUES(?,?,?,?,?,?, 'pending')",
            (char.id, uid, last.channel_id, "late_reply", due, json.dumps(payload, ensure_ascii=False, default=str)))
        await self._decision(char, uid, "late_reply_scheduled", tier=timing.mode, delay_s=round(timing.delay_s, 1),
                             due_at=due, ack=timing.ack, seen_marker=timing.seen_marker)
        rs = decide.reply_style(char)
        try:
            if timing.ack == "react":
                await self._late_ack_react(char, uid, last.discord_id, rs, sender)
            elif timing.ack == "short_ack":
                phrase = ctx.rng.choice(list(rs.get("ack_phrases") or ["等我一下"]))
                mid = await sender.send(phrase)
                await _mod("companion.memory.store").log_message(
                    ctx.db, ctx.clock, character_id=char.id, guild_id=last.guild_id, channel_id=last.channel_id,
                    author_id=0, role="assistant", content=phrase, discord_msg_id=mid, scope_key=scope)
        except Exception:
            log.exception("late ack failed")

    @staticmethod
    def _late_hint_text(tier: str, waited_s: float, mention: bool, n: int) -> str:
        mins = waited_s / 60.0
        span = f"約 {mins:.0f} 分鐘" if mins < 90 else f"約 {mins / 60.0:.1f} 小時"
        parts = [f"你其實早就看到對方的訊息了，只是現在才有空回（隔了{span}）。"]
        if mention:
            if tier == "very_late":
                parts.append("隔這麼久，可以簡短說一聲抱歉晚回或剛剛在忙，只講一次，不要太誇張。")
            else:
                parts.append("可以自然帶一句像「剛剛在忙」「剛剛沒注意到欸」，簡短就好，不要鄭重道歉。")
        else:
            parts.append("這次不用特別解釋或道歉，像平常一樣自然回就好。")
        if n > 1:
            parts.append("對方連發了好幾則，一次回應整體就好，不要逐則回。")
        return "".join(parts)

    def _late_hint(self, info: dict, n: int) -> str:
        t = info.get("timing") or {}
        tier = t.get("mode", "late")
        waited = max(0.0, self.ctx.clock.now() - float(t.get("scheduled_at", self.ctx.clock.now())))
        p = 0.2 if waited < 900 else 0.35 if waited < 1800 else 0.5 if waited < 3600 else 0.75 if waited < 7200 else 0.9
        if tier == "very_late":
            p = max(p, 0.85)
        return self._late_hint_text(tier, waited, self.ctx.rng.random() < p, n)

    # ------------------------------------------------------------------ attention / crisis wake
    def _attention_claim(self, char_id: str, scope: str, until: float) -> None:
        """注意力槽（每角色一個、只在記憶體）：記下角色正在哪個對話秒回/打字、預計忙到何時。
        別的對話已經排在更後面 → 保留那個（大家排隊）；否則換成這個。"""
        slots = self.__dict__.setdefault("_attention", {})
        cur = slots.get(char_id)
        if cur is None or cur[0] == scope or cur[1] <= until:
            slots[char_id] = (scope, until)

    async def _attention_gate(self, char, uid: int, scope: str, delay: float, appraisal: Appraisal,
                              continuous: bool) -> float:
        """角色剛在別的頻道/私訊秒回或正在打字 → 這則延後到那邊回完之後（帶隨機）。私訊與伺服器算同一個注意力。"""
        now = self.ctx.clock.now()
        slots = self.__dict__.setdefault("_attention", {})
        deferred, before = False, delay
        busy_with = (slots.get(char.id) or ("", 0.0))[0]
        if appraisal.distress_level < 0.5 and not continuous:
            delay, deferred = decide.attention_defer(delay, slots.get(char.id), scope, now, self.ctx.rng, self.cfg)
        fast = float(self._b("attention_fast_s", decide.ATTENTION_DEFAULTS["attention_fast_s"]))
        if deferred or delay <= fast:   # 判斷與佔位之間不能 await，避免同時進來的訊息都以為角色有空
            self._attention_claim(char.id, scope, now + delay)
        if deferred:
            await self._decision(char, uid, "attention_deferred", busy_with=busy_with,
                                 before=round(before, 1), delay=round(delay, 1))
        return delay

    # ---- 危機專線：由程式保證附上（不只靠提示詞請模型寫）
    CRISIS_LINE_COOLDOWN = 30 * 60.0    # 同一對話 30 分鐘內附過就不再每輪重複

    # config 沒設 safety.crisis_resources（或設了卻抽不出號碼）時的內建預設：專線功能不能默默停用
    DEFAULT_CRISIS_NUMBERS: list[tuple[str, str]] = [("1925", "安心專線"), ("1995", "生命線"), ("1980", "張老師")]

    def _crisis_numbers(self) -> list[tuple[str, str]]:
        """從 config 的 safety.crisis_resources 抽出「諮詢專線」(號碼, 名稱)，例如 [("1925", "安心專線"), ("1995", "生命線")]。
        只收 4 碼以上的號碼：110／119 這種短號是緊急電話（見 _emergency_numbers），不能拿來判斷「已附專線」，
        不然回覆裡的「110分」「119號公車」就會被當成附過專線。缺設定或抽不出號碼 → 用內建預設，並記一次 warning。"""
        hotlines, _ = _parse_crisis_resources(_crisis_resources_text(self))
        if not hotlines:
            if not self.__dict__.get("_crisis_default_warned"):
                self.__dict__["_crisis_default_warned"] = True
                log.warning("config 缺 safety.crisis_resources（或抽不出號碼），改用內建預設專線 1925/1995/1980")
            hotlines = list(self.DEFAULT_CRISIS_NUMBERS)
        return hotlines

    def _emergency_numbers(self) -> list[tuple[str, str]]:
        """config 裡的緊急短號（110 報案、119 救護…）：只放進專線那則的說明文字，不參與「已附專線」判斷。"""
        return _parse_crisis_resources(_crisis_resources_text(self))[1]

    def _has_crisis_number(self, texts) -> bool:
        """回覆裡有沒有諮詢專線號碼（只認 4 碼以上的專線，110/119 不算）：前後不能接數字，也不能是年份
        （「1995年」不算附過專線）。"""
        joined = "\n".join(str(t) for t in texts)
        return any(re.search(rf"(?<!\d){re.escape(n)}(?!\s*\d|\s*年)", joined)
                   for n, _ in self._crisis_numbers())

    def _crisis_line_bubble(self) -> str:
        """簡短、口語的一則（沒有句號、像角色自己打的）；號碼與名稱都從 config 讀。
        config 有緊急短號時補一句「有立即危險就打 110 或 119」。"""
        nums = self._crisis_numbers()[:2]
        lines = " 或 ".join(f"{n} {label}".strip() for n, label in nums)
        out = f"如果真的很難受 可以打 {lines} 都有人可以聽你說"
        emerg = [n for n, _ in self._emergency_numbers()][:2]
        if emerg:
            out += f" 有立即危險就直接打 {' 或 '.join(emerg)}"
        return out

    @staticmethod
    def _line_key(char_id: str, scope: str, uid: int | None) -> tuple:
        """專線冷卻的 key：私訊 = (角色, scope)；群組 = (頻道 scope, 使用者)，不分角色。
        群組裡第一個人拿到專線，不代表同頻道第二個說「不想活」的人也看過；
        但同一個人在同一個頻道，不管是哪個角色附的，30 分鐘內只收到一次（兩個角色同時被 @ 也只附一次）。"""
        if scope.startswith("dm:") or uid is None:
            return (char_id, scope)
        return (scope, int(uid))

    CRISIS_LINE_INFLIGHT = 120.0    # 群組裡別的角色已經排了專線、正在送：這段時間內其他角色不再重複附

    def _line_reserve(self, key: tuple, char_id: str) -> None:
        self.__dict__.setdefault("_crisis_line_inflight", {})[key] = (char_id, self.ctx.clock.now())
        held = _LINE_RESERVED.get()
        if held is not None and key not in held:
            held.append(key)            # _respond 結束時檢查有沒有收尾（見 _settle_line_reservations）

    def _line_watch(self, key: tuple) -> None:
        """因為別的角色佔了專線位置而這次不附：記下來。佔位過期了對方卻還沒拿到專線（那個角色當掉、被取消），
        就改成待補發（見 _line_owed），對方下一則訊息不管 distress 多少都補上。"""
        self.__dict__.setdefault("_crisis_line_watch", {}).setdefault(key, self.ctx.clock.now())

    def _line_owed(self, key: tuple) -> bool:
        """這個人的專線是不是待補發。順便結算 _line_watch：佔位的角色後來送出了 → 不用補；
        佔位還在有效期內 → 先不算；佔位過期或不見了卻沒送出 → 記成待補發。"""
        watch = self.__dict__.get("_crisis_line_watch", {})
        t = watch.get(key)
        if t is not None:
            done_at = self.__dict__.get("_crisis_line_at", {}).get(key)
            cur = self.__dict__.get("_crisis_line_inflight", {}).get(key)
            if done_at is not None and done_at >= t:
                watch.pop(key, None)
            elif cur is None or self.ctx.clock.now() - cur[1] >= self.CRISIS_LINE_INFLIGHT:
                watch.pop(key, None)
                self._mark_line_owed(key)
        return key in self.__dict__.get("_crisis_line_owed", set())

    def _line_reserved_by_other(self, key: tuple, char_id: str) -> bool:
        cur = self.__dict__.get("_crisis_line_inflight", {}).get(key)
        if cur is None or cur[0] == char_id:
            return False
        return self.ctx.clock.now() - cur[1] < self.CRISIS_LINE_INFLIGHT

    def _crisis_line_done(self, key: tuple, appraisal=None) -> None:
        now = self.ctx.clock.now()
        at = self.__dict__.setdefault("_crisis_line_at", {})
        lvls = self.__dict__.setdefault("_crisis_line_lvl", {})
        # 超過冷卻時間的舊紀錄已經不影響判斷：清掉，避免無限增長
        for k in [k for k, ts in at.items() if now - ts >= self.CRISIS_LINE_COOLDOWN]:
            at.pop(k, None)
            lvls.pop(k, None)
        for k in [k for k in lvls if k not in at]:
            lvls.pop(k, None)
        at[key] = now
        self.__dict__.get("_crisis_line_inflight", {}).pop(key, None)
        lvl = float(getattr(appraisal, "distress_level", 0.0) or 0.0) if appraisal is not None else 0.0
        lvls[key] = lvl     # 送出時的急迫程度（之後升級到 ≥0.9 才破冷卻）
        owed = self.__dict__.setdefault("_crisis_line_owed", set())
        if key in owed:
            owed.discard(key)
            self._persist_owed(key, False)

    # ---- 待補發的專線存進 kv（crisis_owed:<key>），重啟後照樣補
    @staticmethod
    def _owed_kv_key(key: tuple) -> str:
        return "crisis_owed:" + json.dumps(list(key), ensure_ascii=False)

    def _mark_line_owed(self, key: tuple) -> None:
        self.__dict__.get("_crisis_line_inflight", {}).pop(key, None)
        owed = self.__dict__.setdefault("_crisis_line_owed", set())
        if key not in owed:
            owed.add(key)
            self._persist_owed(key, True)

    def _persist_owed(self, key: tuple, owed: bool) -> None:
        """同步呼叫端用：背景寫 kv（保留 task 參考，失敗只記 log）。"""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        db = getattr(self.ctx, "db", None)
        if db is None or not hasattr(db, "execute"):
            return
        k = self._owed_kv_key(key)

        async def _write():
            if owed:
                await db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (k, "1"))
            else:
                await db.execute("DELETE FROM kv WHERE key=?", (k,))

        tasks = self.__dict__.setdefault("_bg_tasks", set())
        t = loop.create_task(_write())
        tasks.add(t)

        def _done(task):
            tasks.discard(task)
            if not task.cancelled() and task.exception() is not None:
                log.warning("persist crisis_owed failed: %r", task.exception())
        t.add_done_callback(_done)

    async def _load_owed_lines(self) -> int:
        rows = await self.ctx.db.fetchall("SELECT key FROM kv WHERE substr(key, 1, 12)='crisis_owed:'")
        owed = self.__dict__.setdefault("_crisis_line_owed", set())
        n = 0
        for r in rows or []:
            try:
                k = tuple(json.loads(r["key"][len("crisis_owed:"):]))
                if len(k) == 3 and str(k[1]).startswith("ch:"):     # 舊版群組 key 帶角色：改成不分角色
                    k = (k[1], int(k[2]))
                owed.add(k)
                n += 1
            except Exception:
                log.warning("壞掉的 crisis_owed 紀錄：%r", r["key"])
        return n

    async def recover_on_start(self) -> dict:
        """啟動復原：上次關機時卡在 running／absorbing 的排程改回 pending（不然永遠不會被回）；
        但那批訊息之後角色其實已經回過話了（回到一半才關機、或已經併進別次回覆送出）→ 標成 done，不再回一次。
        最後讀回待補發的專線。"""
        out = {"reset": 0, "owed": 0, "done": 0}
        try:
            rows = await self.ctx.db.fetchall(
                "SELECT * FROM scheduled_actions WHERE status IN ('running','absorbing')")
            for r in rows or []:
                if await self._answered_since(r):
                    await self.ctx.db.execute(
                        "UPDATE scheduled_actions SET status='done' WHERE id=? AND status IN ('running','absorbing')",
                        (r["id"],))
                    out["done"] += 1
                else:
                    await self.ctx.db.execute(
                        "UPDATE scheduled_actions SET status='pending' WHERE id=? AND status IN ('running','absorbing')",
                        (r["id"],))
                    out["reset"] += 1
            if out["reset"] or out["done"]:
                log.warning("啟動復原：%d 個 running/absorbing 排程改回 pending、%d 個已回過標成 done",
                            out["reset"], out["done"])
        except Exception:
            log.exception("recover scheduled_actions failed")
        try:
            out["owed"] = await self._load_owed_lines()
        except Exception:
            log.exception("load crisis_owed failed")
        return out

    async def _answered_since(self, row: dict) -> bool:
        """這一列排程的訊息之後，角色在同一段對話裡是不是已經說過話（復原時判斷要不要再回）。
        running 的晚回/睡醒再回以到期時間為準（排程當下送的「等我一下」不算回過）。"""
        try:
            payload = json.loads(row.get("payload_json") or "{}")
        except Exception:
            return False
        msgs = self._msgs_from_payload(payload)
        if not msgs:
            return False
        last = msgs[-1]
        scope = f"ch:{last.channel_id}" if last.guild_id is not None else f"dm:{last.author_id}"
        t = max([float(m.created_at or 0.0) for m in msgs] + [float(payload.get("last_msg_ts") or 0.0)])
        if row.get("status") == "running" and row.get("kind") in ("late_reply", "wake_reply"):
            t = max(t, float(row.get("due_at") or 0.0))
        if t <= 0:
            return False
        got = await self.ctx.db.fetchone(
            "SELECT 1 AS x FROM messages WHERE character_id=? AND scope_key=? AND role='assistant' AND created_at>? "
            "LIMIT 1", (row.get("character_id"), scope, t))
        return got is not None

    def _owe_crisis_line(self, char, scope: str, uid: int | None, appraisal) -> None:
        """這輪本來該附專線（危機、冷卻已過）卻沒送出：記成待補發。"""
        try:
            if self._ensure_crisis_line(char, scope, [], appraisal, uid, reserve=False):
                self._mark_line_owed(self._line_key(char.id, scope, uid))
        except Exception:
            log.debug("owe crisis line failed", exc_info=True)

    def _ensure_crisis_line(self, char, scope: str, bubbles: list[str], appraisal, uid: int | None = None,
                            *, reserve: bool = True) -> list[str]:
        """distress ≥ 0.7（或上一輪專線被打斷、待補發）、後處理後的回覆裡沒有任何諮詢專線號碼、
        這個人在這段對話 30 分鐘內也還沒拿過 → 補一則專線。
        專線插在第 2 則（只有 1 則時就放在它後面）：模型回很多則時，不要等 30 幾秒才看到號碼。
        群組裡別的角色剛排了同一個人的專線（還在送）→ 不重複附。reserve=False：只判斷、不佔位。"""
        key = self._line_key(char.id, scope, uid)
        owed = self._line_owed(key)
        if not owed and (appraisal is None or getattr(appraisal, "distress_level", 0.0) < 0.7):
            return bubbles
        if not self._crisis_numbers() or self._has_crisis_number(bubbles):
            return bubbles
        ts = self.__dict__.get("_crisis_line_at", {}).get(key)
        # 冷卻內但對方升級到更急迫（≥0.9，例如講出具體計畫）→ 再附一次
        lvl = float(getattr(appraisal, "distress_level", 0.0) or 0.0) if appraisal is not None else 0.0
        urgent = lvl >= 0.9 and self.__dict__.get("_crisis_line_lvl", {}).get(key, 0.0) < 0.9
        if ts is not None and self.ctx.clock.now() - ts < self.CRISIS_LINE_COOLDOWN and not urgent:
            return bubbles
        if self._line_reserved_by_other(key, char.id):
            if reserve:
                self._line_watch(key)
            return bubbles
        if reserve and len(key) == 2 and str(key[0]).startswith("ch:"):
            self._line_reserve(key, char.id)
        out = list(bubbles)
        out.insert(min(1, len(out)), self._crisis_line_bubble())
        return out

    async def _llm_failed_fallback(self, char, uid: int, scope: str, last, sender, state, appraisal, err,
                                   after) -> bool:
        """主回覆生成失敗（網路、硬上限…）時不完全沉默：
        - 危機：專線那一則照樣送（程式組出來的，不用模型）；送不出去才記成待補發
        - 非危機、被預算硬上限擋下：至少按個表情，讓對方知道有看到
        回 False（不算真的回了，併進來的舊訊息照常還原）。"""
        n = 0
        line = self._ensure_crisis_line(char, scope, [], appraisal, uid)
        if line:
            done = await self._send_bubbles(char, line, sender, state, scope=scope, channel_id=last.channel_id,
                                            guild_id=last.guild_id, user_id=uid, reply_to=None, urgent=True)
            if done and self._has_crisis_number(done):
                self._crisis_line_done(self._line_key(char.id, scope, uid), appraisal)
                await self._decision(char, uid, "crisis_line_only", reason="llm_error")
            else:
                self._owe_crisis_line(char, scope, uid, appraisal)
            n = len(done)
        else:
            self._owe_crisis_line(char, scope, uid, appraisal)
            if isinstance(err, _mod("companion.llm").BudgetExceeded) and hasattr(sender, "react"):
                emoji = self.ctx.rng.choice(["🥲", "👀", "🙏"])
                try:
                    await sender.react(last.discord_id, emoji)
                    await self._decision(char, uid, "budget_react", emoji=emoji)
                except Exception:
                    log.warning("budget fallback react failed", exc_info=True)
        if n:
            await after(n)
        return False

    # ---- 只按表情：睡覺/忙碌時不秒按，有空時也要先看完才按
    async def _react_when_available(self, char, uid: int, rel, state, activity, appraisal, sender, mode: str) -> bool:
        """回 True = 現在可以按表情了（已等過該等的時間）；False = 這次不按。
        睡覺中：不按。睡醒後對幾小時前的「哈哈哈」補按一個表情很像機器人，也沒有資訊量；
        對方若之後再傳訊息，睡醒再回（wake_reply）那條路會一起處理，不另外排「睡醒再按」。
        忙碌中（非 free）：照 availability 延後（跟文字回覆同一套 reply_delay），等到了才按；等的中途對方又傳訊息
        就是「點開來看了」，馬上按。
        有空（free）：也不秒按，先等一段閱讀時間（rhythm.react_delay：多半 2–20 秒、偶爾拖到幾分鐘）。"""
        if mode != "normal":
            return True
        if activity.name == "sleep":
            await self._decision(char, uid, "react_skipped", reason="sleeping")
            return False
        if activity.name == "free":
            d = _mod("companion.behavior.rhythm").react_delay("", self.ctx.rng)
            await self._decision(char, uid, "react_delayed", delay=round(d, 1), activity=activity.name)
            await self._wait_reply(d, sender)
            return True
        d = decide.reply_delay(activity, state, rel, appraisal, self.ctx.rng, self.cfg)
        if d is None:
            await self._decision(char, uid, "react_skipped", reason="sleeping")
            return False
        await self._decision(char, uid, "react_delayed", delay=round(d, 1), activity=activity.name)
        await self._wait_reply(d, sender)
        return True

    async def _late_ack_react(self, char, uid: int, msg_id: int, rs: dict, sender) -> None:
        """晚回前先按個表情：一樣先等閱讀時間才按（舊版排好晚回就秒按，「秒按表情、幾小時後才回字」很好認）。
        等的中途對方又傳訊息 → 當作點開來看了，馬上按。"""
        d = _mod("companion.behavior.rhythm").react_delay("", self.ctx.rng)
        await self._decision(char, uid, "late_ack_react_delayed", delay=round(d, 1))
        await self._wait_reply(d, sender)
        emojis = rs.get("ack_emojis") or ["🙂", "👍"]
        await sender.react(msg_id, self.ctx.rng.choice(list(emojis)))

    def _crisis_awake(self, char_id: str, scope: str) -> bool:
        """剛因為危機訊息被吵醒、在這個對話裡陪對方（連續對話窗口內）→ 還醒著。"""
        ts = self.__dict__.get("_crisis_awake_at", {}).get((char_id, scope))
        if ts is None:
            return False
        win = float(_sub(decide.timing_cfg(self.cfg), "continuous_window_min", 10)) * 60.0
        return self.ctx.clock.now() - ts <= win

    async def _absorb_wake_replies(self, char, uid: int, channel_id: int, batch: list[Msg],
                                   absorbing: list[int] | None = None) -> tuple[list[Msg], int]:
        """被吵醒、現在就回了：同一對話裡排著的「睡醒再回」併進這次，不然醒來又回一次。
        先標 absorbing、id 記進 absorbing；等這次真的送出才由 _respond 改成 merged（沒送出就改回 pending）。"""
        try:
            rows = await self.ctx.db.fetchall(
                "SELECT id, payload_json FROM scheduled_actions WHERE character_id=? AND user_id=? AND channel_id=? "
                "AND kind='wake_reply' AND status='pending' ORDER BY id", (char.id, uid, channel_id))
        except Exception:
            log.exception("wake_reply lookup failed")
            return batch, 0
        old: list[Msg] = []
        for r in rows:
            old += self._msgs_from_payload(json.loads(r["payload_json"] or "{}"))
            await self.ctx.db.execute("UPDATE scheduled_actions SET status='absorbing' WHERE id=?", (r["id"],))
            if absorbing is not None:
                absorbing.append(r["id"])
        ids = {m.discord_id for m in batch}
        return [m for m in old if m.discord_id not in ids] + batch, len(rows)

    async def _schedule_wake(self, char: Obj, uid: int, batch: list[Msg], activity: Activity) -> None:
        db, clock = self.ctx.db, self.ctx.clock
        last = batch[-1]
        # 睡醒不會立刻回：起床到看手機有一段延遲，不同人的待回訊息也各自錯開
        due = wake_due(char, uid, activity.wake_at) if activity.wake_at else clock.now() + 3600.0
        msgs = [dataclasses.asdict(m) for m in batch]
        existing = await db.fetchone(
            "SELECT id, payload_json FROM scheduled_actions WHERE character_id=? AND user_id=? AND channel_id=? "
            "AND kind='wake_reply' AND status='pending'", (char.id, uid, last.channel_id))
        if existing:
            payload = json.loads(existing["payload_json"] or "{}")
            payload.setdefault("msgs", []).extend(msgs)
            await db.execute("UPDATE scheduled_actions SET payload_json=?, due_at=? WHERE id=?",
                             (json.dumps(payload, ensure_ascii=False), due, existing["id"]))
        else:
            payload = {"channel_id": last.channel_id, "guild_id": last.guild_id, "msgs": msgs}
            await db.execute(
                "INSERT INTO scheduled_actions(character_id, user_id, channel_id, kind, due_at, payload_json, status) "
                "VALUES(?,?,?,?,?,?, 'pending')",
                (char.id, uid, last.channel_id, "wake_reply", due, json.dumps(payload, ensure_ascii=False)))
        await self._decision(char, uid, "defer_sleep", wake_at=due)

    async def _wake_reply_superseded(self, char: Obj, action: dict) -> str:
        """防禦：到期的「睡醒再回」已經不該回了 → 回傳原因；該回 → ""。
        已被併進別次回覆（status 不是 pending/running，含正在併入中的 absorbing），
        或私訊裡角色在那批訊息之後已經說過話（舊訊息等於回過了）。
        伺服器頻道不做「說過話」判斷：messages 沒有記角色回給誰，同頻道別人的回覆不代表回過這位使用者。"""
        db = self.ctx.db
        try:
            row = await db.fetchone("SELECT status FROM scheduled_actions WHERE id=?", (action["id"],))
            if row is not None and row.get("status") not in ("pending", "running"):
                return "already_" + str(row.get("status"))
            payload = json.loads(action.get("payload_json") or "{}")
            msgs = self._msgs_from_payload(payload)
            if not msgs:
                return ""
            last = msgs[-1]
            if last.guild_id is not None:
                return ""
            scope = f"dm:{last.author_id}"
            ids = [m.discord_id for m in msgs]
            marks = ",".join("?" * len(ids))
            got = await db.fetchone(
                f"SELECT MAX(created_at) AS t FROM messages WHERE character_id=? AND scope_key=? AND role='user' "
                f"AND discord_msg_id IN ({marks})", (char.id, scope, *ids))
            t = got.get("t") if got else None
            if t is None:
                t = max(float(m.created_at or 0.0) for m in msgs) or None
            if t is None:
                return ""
            said = await db.fetchone(
                "SELECT 1 AS x FROM messages WHERE character_id=? AND scope_key=? AND role='assistant' "
                "AND created_at>? LIMIT 1", (char.id, scope, float(t)))
            return "replied_since" if said else ""
        except Exception:
            log.exception("wake_reply supersede check failed")
            return ""

    # ------------------------------------------------------------------ proactive
    async def proactive(self, char: Obj, user_id: int, kind: str, sender: Sender, *, reserved: bool = False) -> None:
        if kind == "special_day" and not reserved:
            # 特殊日子（human._special_day_tick 直接呼叫）也要算進跨角色每日總量
            settings = await self._user_settings(user_id)
            local = self.ctx.clock.local(settings.get("timezone") or self._tz(char))
            day_start = local.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
            max_total = int(self._b("proactive_max_total_per_day", 4))
            if not await self._proactive_reserve(user_id, day_start, max_total, char):
                await self._decision(char, user_id, "proactive_skipped", kind=kind, reason="total_cap")
                return
            try:
                await self._proactive_core(char, user_id, kind, sender)
            finally:
                self._proactive_unreserve(user_id)
            return
        await self._proactive_core(char, user_id, kind, sender)

    async def _proactive_core(self, char: Obj, user_id: int, kind: str, sender: Sender) -> None:
        ctx, cfg, rng, clock = self.ctx, self.cfg, self.ctx.rng, self.ctx.clock
        rel = await ctx.rel.get(char.id, user_id)
        state = await ctx.state.get(char)
        activity = await ctx.sched.current_activity(char)
        settings = await self._user_settings(user_id)
        user_name = settings.get("call_me") or rel.nickname or "對方"
        scope = f"dm:{user_id}"
        store = _mod("companion.memory.store")
        history = await self._load_history(char, scope, [], user_name, False)
        followups: list[dict] = []
        profile = diary = ""
        memories: list[str] = []
        try:
            profile = await ctx.mem.profile(char, user_id)
            diary = await ctx.mem.latest_diary(char, user_id)
            if kind == "follow_up":
                followups = await ctx.mem.due_followups(char, user_id)
                if not followups:      # 沒有到期要追問的事：改成想念；已經很依賴的話就聊聊生活，不說想你
                    kind = "share_life" if await self._is_lean(char, user_id) else "miss_you"
        except Exception:
            log.exception("proactive context lookup failed")
        try:
            events = await ctx.sched.today_events(char)
        except Exception:
            events = []
        state_desc, rel_desc = await self._describe(char, state, rel)
        rel_desc = "\n".join(x for x in (rel_desc, await self._secret_context(char, user_id, rel),
                                          await self._user_weather_line(user_id)) if x)
        now_local = clock.local(self._tz(char))
        hints = [KIND_HINTS.get(kind, KIND_HINTS["miss_you"]), "這是你主動傳的訊息，對方沒有剛說話；不要提到這是提示或任務。"]
        plan = "short"
        if kind == "special_day":
            hint = await self._special_hint(char, user_id)      # 先決定今天要送哪一項
            memories = await self._shared_memories(char, user_id)
            if memories:    # 認識滿 N 天：挑幾件聊過的事寫一段話
                plan = "letter"
                hint = await self._special_hint(char, user_id, with_memories=True)
            hints[0] = hint or hints[0]
        await self._tension_tick(char, user_id, rel)
        q_hints = self._hints(history, char, now_local, Appraisal(), "proactive", False,
                              has_followups=(kind == "follow_up" and bool(followups)))
        hints += [h for h in q_hints if h != NO_Q_HINT] if kind == "follow_up" else q_hints   # 追問型主動訊息本來就是要問
        own = await self._own_rows(char, scope)
        rep_hints, events, habit = self._repeat_hints(char, own, state, events, names=(user_name,))
        hints += rep_hints
        hints += retract_hints(history)
        hints += await self._mimic_hints(char, user_id, rel, Appraisal(), "proactive", False)
        if kind in ("share_life", "miss_you"):
            again = await self._recent_proactive_hint(char, user_id, scope)
            if again:
                hints.append(again)
        messages = build_chat_messages(
            cfg=cfg, char=char, user_name=user_name, profile=profile, memories=memories, diary=diary,
            followups=[f["question"] for f in followups] if kind == "follow_up" else [],
            state_desc=state_desc, rel_desc=rel_desc, activity=activity, today_events=events,
            now_local=now_local, plan=plan, hints=hints, history=history,
            batch_text="（對方沒有傳新訊息，這次是你主動開口。）", in_guild=False, tool_enabled=False)
        params, reasoning = await self._llm_params(char, state, plan, history, [user_name], habit)
        try:
            res = await ctx.llm.chat(messages, purpose="proactive", character_id=char.id, params=params,
                                     reasoning=reasoning, session_id=f"{char.id}:{scope}")
        except Exception as e:  # noqa: BLE001  (含 BudgetExceeded)
            await self._decision(char, user_id, "proactive_skipped", kind=kind, error=str(e)[:200])
            return
        res = await self._retry_if_repeat(char, user_id, res, messages, own, purpose="proactive", params=params,
                                          reasoning=reasoning, session_id=f"{char.id}:{scope}")
        bubbles = postprocess(res.text, plan=plan, char=char, state=state, rel=rel, rng=rng, cfg=cfg,
                              truncated=(res.finish_reason == "length"), **self._mimic_post(char, user_id, rel))
        if not bubbles:
            return
        sent = await self._send_bubbles(char, bubbles, sender, state, scope=scope,
                                        channel_id=getattr(rel, "dm_channel_id", None) or 0,
                                        guild_id=None, user_id=user_id, reply_to=None, rel=rel)
        if sent:
            await self._decision(char, user_id, f"proactive_sent:{kind}", kind=kind, n=len(sent))
            if kind == "special_day":
                await self._special_sent(char, user_id)
            if kind == "follow_up":
                for f in followups:
                    try:
                        await ctx.mem.mark_followup_done(f["id"])
                    except Exception:
                        log.exception("mark_followup_done failed")
            _ = store  # noqa: F841

    async def tick_proactive(self, char: Obj, make_sender) -> None:
        ctx, cfg, rng, clock = self.ctx, self.cfg, self.ctx.rng, self.ctx.clock
        try:
            rels = await ctx.rel.users_with_dm(char.id)
        except Exception:
            log.exception("users_with_dm failed")
            return
        dt_min = float(self._b("proactive_tick_min", 5))
        lam = float(self._b("proactive_lambda_per_hour", 0.4))
        max_day = int(self._b("proactive_max_per_day", 3))              # 單一角色對同一人每天上限
        max_total = int(self._b("proactive_max_total_per_day", 4))      # 所有角色合計對同一人每天上限
        default_quiet = self._b("quiet_hours_default", ["01:00", "08:00"])
        soft = float(_sub(_sub(cfg, "budget"), "daily_budget_usd", 0.5)) * float(
            _sub(_sub(cfg, "budget"), "soft_ratio", 0.8))
        for r0 in rels:
            uid = r0.user_id
            reserved = False
            try:
                if not ctx.access.user_allowed(uid):
                    continue
                st = await self._user_settings(uid)
                if st and not st.get("proactive_on", 1):
                    continue
                try:
                    if await ctx.llm.today_cost() >= soft:
                        return
                except Exception:
                    pass
                rel = await ctx.rel.update_longing(char, uid)
                await self._tension_tick(char, uid, rel)
                if await self._reminder_near(char.id, uid):
                    continue
                state = await ctx.state.get(char)
                activity = await ctx.sched.current_activity(char)
                tz = st.get("timezone") or self._tz(char)
                local = clock.local(tz)
                lh = local.hour + local.minute / 60.0
                quiet = (st.get("quiet_start") or default_quiet[0], st.get("quiet_end") or default_quiet[1])
                if await self._special_day_tick(char, uid, rel, activity, st, local, lh, quiet, make_sender):
                    continue
                score = decide.proactive_score(state, rel, activity, lh, quiet, cfg)
                if score <= 0:
                    continue
                followups = []
                try:
                    followups = await ctx.mem.due_followups(char, uid)
                except Exception:
                    pass
                if followups:
                    score = min(1.0, score * 3)
                rmult = await self._rhythm_mult(uid, clock.now(), tz=tz, char=char)   # 對方平常醒著的時段多一點、睡覺的時段少很多
                p = hazard_probability(score, lam * self._tension_mult(rel) * rmult, dt_min)
                if rng.random() >= p:
                    continue
                day_start = local.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
                rows = await ctx.db.fetchall(
                    "SELECT ts, decision FROM decision_log WHERE character_id=? AND user_id=? AND ts>=? "
                    "AND decision LIKE 'proactive_sent%' ORDER BY ts", (char.id, uid, day_start))
                if len(rows) >= max_day:
                    continue
                if not await self._proactive_reserve(uid, day_start, max_total, char):
                    continue      # 跨角色合計到上限（檢查和占位在同一把鎖裡，別的角色同時在跑也不會超發）
                reserved = True
                if rows:
                    last_ts = rows[-1]["ts"]
                    ans = await ctx.db.fetchone(
                        "SELECT 1 AS x FROM messages WHERE character_id=? AND scope_key=? AND role='user' "
                        "AND created_at>?", (char.id, f"dm:{uid}", last_ts))
                    if not ans:
                        continue   # 上一則主動訊息還沒被回
                try:
                    events = await ctx.sched.today_events(char)
                except Exception:
                    events = []
                kind = decide.pick_proactive_kind(char, rel, activity, rng, bool(followups), bool(events), lh,
                                                  tension=float(getattr(rel, "tension", 0.0) or 0.0), state=state)
                kind = await self._rhythm_kind(uid, kind, local, tz=tz, char=char,       # 早安/晚安挑對方平常起床、收工的時間
                                               tension=float(getattr(rel, "tension", 0.0) or 0.0))
                if kind in ("good_morning", "good_night") and any(
                        x["decision"] == f"proactive_sent:{kind}" for x in rows):
                    kind = "miss_you"
                if kind == "miss_you" and await self._is_lean(char, uid):
                    kind = "share_life"        # 已經很黏了：聊聊生活就好，不再說想你
                await self._decision(char, uid, "proactive_trigger", kind=kind, score=round(score, 3), p=round(p, 3),
                                     rhythm=round(rmult, 2))
                await self.proactive(char, uid, kind, make_sender(uid), reserved=True)
            except Exception:
                log.exception("tick_proactive failed for user %s", uid)
            finally:
                if reserved:
                    self._proactive_unreserve(uid)

    def _proactive_lock(self, uid: int) -> asyncio.Lock:
        return self.__dict__.setdefault("_proactive_locks", {}).setdefault(uid, asyncio.Lock())

    async def _proactive_reserve(self, uid: int, day_start: float, max_total: int, char: Obj) -> bool:
        """跨角色合計檢查＋占位：同一個人一把鎖，檢查通過就在鎖裡把 inflight 加一（送完由呼叫端 _proactive_unreserve）。"""
        async with self._proactive_lock(uid):
            if not await self._proactive_total_ok(uid, day_start, max_total, char):
                return False
            inflight = self.__dict__.setdefault("_proactive_inflight", {})
            inflight[uid] = inflight.get(uid, 0) + 1
            return True

    def _proactive_unreserve(self, uid: int) -> None:
        inflight = self.__dict__.setdefault("_proactive_inflight", {})
        inflight[uid] = max(0, inflight.get(uid, 1) - 1)

    async def _proactive_total_ok(self, uid: int, day_start: float, max_total: int, char: Obj) -> bool:
        """跨角色合計：今天所有角色主動私訊這個人的總數（含正在送的）還沒到上限。偵測到依賴時上限減半。"""
        cap = max_total
        if await self._is_lean(char, uid):
            cap = max(1, cap // 2)
        row = await self.ctx.db.fetchone(
            "SELECT COUNT(*) AS n FROM decision_log WHERE user_id=? AND ts>=? AND decision LIKE 'proactive_sent%'",
            (uid, day_start))
        n = int((row or {}).get("n") or 0) + int(self.__dict__.get("_proactive_inflight", {}).get(uid, 0))
        return n < cap

    # ------------------------------------------------------------------ chime in
    async def maybe_chime_in(self, char: Obj, batch: list[Msg], sender: Sender) -> bool:
        ctx, cfg, rng, clock = self.ctx, self.cfg, self.ctx.rng, self.ctx.clock
        if not batch:
            return False
        store = _mod("companion.memory.store")
        last = batch[-1]
        if last.guild_id is None:
            return False
        scope = f"ch:{last.channel_id}"
        # 整批都是別的角色說的話：只是低機率的插話候選（不會觸發一般回覆，見 bot.handle_peer_message）
        peer = all(self._peer_char(m.author_id, char) for m in batch)
        # 上下文一律先記下來（沒插話也要留在頻道歷史裡）；別的角色的話 bot 收到時就記過了（帶那個角色的名字）
        for m in batch:
            if self._peer_char(m.author_id, char):
                continue
            await store.log_message(ctx.db, clock, character_id=char.id, guild_id=m.guild_id,
                                    channel_id=m.channel_id, author_id=m.author_id, role="user",
                                    content=m.content, discord_msg_id=m.discord_id, scope_key=scope,
                                    author_name=m.author_name)
        # 真人在群組裡沒標記任何角色就說「不想活」：一定要有人接住。略過睡覺、預算軟上限、機率與 Y/N 關卡，
        # 直接回（專線照冷卻規則附，群組冷卻以「頻道＋使用者」計，不分角色）
        crisis_uid = None if peer else self._chime_crisis_claim(char, batch)
        if crisis_uid is not None:
            crisis_batch = [m for m in batch if m.author_id == crisis_uid]
            await self._decision(char, crisis_uid, "chime_crisis")
            return await self._respond(char, crisis_batch, sender, mode="chime", log_user=False)
        activity = await ctx.sched.current_activity(char)
        if activity.name == "sleep":
            if not peer:
                self._note_talk(char, batch)
            return False
        try:
            soft = float(_sub(_sub(cfg, "budget"), "daily_budget_usd", 0.5)) * float(
                _sub(_sub(cfg, "budget"), "soft_ratio", 0.8))
            if await ctx.llm.today_cost() >= soft:
                return False
        except Exception:
            pass
        state = await ctx.state.get(char)
        rows = await store.recent_messages(ctx.db, char.id, scope, 30)
        anchor = None
        if peer:
            # 角色之間不能無限互相回：最近要有真人在聊，而且只有角色在講的輪數到上限就停
            anchor = next((r for r in reversed(rows) if r.get("role") == "user" and r.get("author_id")
                           and not self._peer_char(r.get("author_id"))), None)
            window = float(self._b("peer_chime_human_window_min", 30)) * 60.0
            if anchor is None or clock.now() - float(anchor.get("created_at") or 0) > window:
                await self._decision(char, last.author_id, "peer_chime_skip", reason="no_human")
                return False
            turns = self._char_turns(rows, char)
            if turns > int(self._b("peer_chime_max_rounds", 2)):
                await self._decision(char, last.author_id, "peer_chime_skip", reason="max_rounds", turns=turns)
                return False
            rel = await ctx.rel.get(char.id, anchor["author_id"])
        else:
            rel = await ctx.rel.get(char.id, last.author_id)
        mine = [r for r in rows if r.get("role") == "assistant"]
        since = (clock.now() - mine[-1]["created_at"]) / 60.0 if mine else 1e9
        text = " ".join(m.content for m in batch)
        if not peer:
            jealous = await self._jealous_hint(char, batch, state, rel, activity, since)
            if jealous:
                return await self._respond(char, batch, sender, mode="chime", log_user=False, chime_hint=jealous)
        p = decide.chime_in_probability(char, state, rel, text, since, cfg)
        if peer:
            p *= float(self._b("peer_chime_factor", 0.3))
        roll = rng.random()
        if roll >= p:
            await self._decision(char, last.author_id, "chime_gate1_fail", p=round(p, 4), peer=peer)
            await self._maybe_lurk_react(char, batch, sender, activity, state, rel)
            return False
        now = clock.now()
        cap = int(self._b("chime_in_max_per_hour", 4))
        peer_cap = int(self._b("peer_chime_max_per_hour", 2))
        if self._hour_count("_chime_times", last.channel_id, now) >= cap or (
                peer and self._hour_count("_chime_times", last.channel_id, now, tag="peer") >= peer_cap):
            await self._decision(char, last.author_id, "chime_capped", peer=peer)
            await self._maybe_lurk_react(char, batch, sender, activity, state, rel)
            return False
        # 第二關：1-token Y/N
        interests = _sub(char, "interests", []) or []
        # 帶上（清理過的）作者名字，模型才分得出誰在跟誰說話；角色自己的話標成角色名；
        # 別的角色的話標成那個角色的名字（不是「你」）
        san = _mod("companion.sanitize")
        bnames = {m.author_id: m.author_name for m in batch}
        cname = char.get("name", "") or "你"
        others: dict = {}

        def _who(r):
            if r.get("role") == "assistant":
                return cname
            return self._speaker_name(r, bnames, others, char)
        recent_txt = "\n".join(san.speaker_line(_who(r), r.get("content", ""), is_self=r.get("role") == "assistant")
                               for r in rows[-6:])
        prompt = [
            {"role": "system", "content": (
                f"你是「{char.get('name','')}」，興趣：{'、'.join(interests) if isinstance(interests, list) else interests}。"
                "下面是群組頻道的最近對話。判斷你現在要不要自然地插一句話（話題跟你有關、有趣、或你有話想說才插；"
                "只是別人在互相聊天就不要）。只回答一個字母：Y 或 N。")},
            {"role": "user", "content": recent_txt or text},
        ]
        try:
            res = await ctx.llm.chat(prompt, purpose="chime_judge", character_id=char.id,
                                     params={"max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 5},
                                     reasoning=_mod("companion.llm_params").reasoning_for(cfg, "utility"))
        except Exception as e:  # noqa: BLE001
            await self._decision(char, last.author_id, "chime_gate2_error", error=str(e)[:200])
            return False
        py = self._yes_prob(res)
        if py < 0.6:
            await self._decision(char, last.author_id, "chime_gate2_fail", p_yes=round(py, 3))
            await self._maybe_lurk_react(char, batch, sender, activity, state, rel)
            return False
        await self._decision(char, last.author_id, "chime_pass", p=round(p, 4), p_yes=round(py, 3), peer=peer)
        self._hour_note("_chime_times", last.channel_id, now, tag="peer" if peer else "")
        if peer:
            # 接別的角色的話：關係、設定這些以最近在聊的那個真人為準（角色帳號不建關係、不當記憶對象）；
            # 名字和內容維持那個角色的，模型看得到是誰說的。
            # 但那些話不是這個真人說的：危機關鍵字保底不作用（不對沒提危機的人附專線、不記他的專線冷卻），
            # 關係與記憶也不記在他身上（依作者記帳：作者是角色帳號，不建關係）
            batch = [dataclasses.replace(m, author_id=int(anchor["author_id"]), mentioned=False, talking_to="")
                     for m in batch]
            with keyword_floor_off():
                return await self._respond(char, batch, sender, mode="chime", log_user=False)
        return await self._respond(char, batch, sender, mode="chime", log_user=False)

    CRISIS_CHIME_HOLD = 120.0   # 一個角色接住了某人的危機訊息：這段時間內同頻道其他角色不再搶著插話

    def _chime_crisis_claim(self, char, batch: list[Msg]) -> int | None:
        """這批裡有沒有真人（不是別的角色/bot）說了危機關鍵字、而且該由這個角色接住。是就回那個人的 id 並佔位。
        - 那句是在跟別的角色講（talking_to）→ 交給那個角色（它走一般回覆、會附專線），這裡不搶
        - 同頻道別的角色剛接住同一個人（CRISIS_CHIME_HOLD 內）→ 不重複，大家照一般插話規則
        判斷與佔位之間沒有 await：同時收到訊息的幾個角色只有一個會接。"""
        now = self.ctx.clock.now()
        held = self.__dict__.setdefault("_crisis_chime_at", {})
        for m in reversed(batch):
            if self._peer_char(m.author_id, char) or m.author_id is None:
                continue
            if not crisis_keyword(m.content or ""):
                continue
            if m.talking_to and m.talking_to != char.id:
                continue
            key = (m.channel_id, m.author_id)
            cur = held.get(key)
            if cur is not None and cur[0] != char.id and now - cur[1] < self.CRISIS_CHIME_HOLD:
                continue
            for k in [k for k, v in held.items() if now - v[1] >= self.CRISIS_CHIME_HOLD]:
                held.pop(k, None)
            held[key] = (char.id, now)
            return m.author_id
        return None

    def _char_turns(self, rows: list[dict], char) -> int:
        """頻道最後一段「只有角色在講話」有幾輪（同一個角色連發算一輪）；往回數到真人就停。"""
        turns, prev = 0, None
        for r in reversed(rows):
            if r.get("role") == "assistant":
                who = char.id
            else:
                who = self._peer_char(r.get("author_id"), char)
                if not who:
                    break
            if who != prev:
                turns, prev = turns + 1, who
        return turns

    # ---- 每頻道每小時上限（插話、潛水按表情；所有角色共用同一個 pipeline，所以是整個頻道一起算）
    def _hour_count(self, attr: str, channel_id: int, now: float, tag: str | None = None) -> int:
        book = self.__dict__.setdefault(attr, {})
        kept = [(t, g) for t, g in book.get(channel_id, []) if now - t < 3600.0]
        book[channel_id] = kept
        return sum(1 for _, g in kept if tag is None or g == tag)

    def _hour_note(self, attr: str, channel_id: int, now: float, tag: str = "") -> None:
        self.__dict__.setdefault(attr, {}).setdefault(channel_id, []).append((now, tag))

    # ---- 潛水按表情：沒插話，但看到有梗/有情緒/跟興趣有關的訊息，偶爾隔一段時間按個表情
    _LURK_KINDS = (
        ("funny", re.compile(r"哈哈|笑死|好好笑|xd|ww|草|太扯|靠北|lol|😂|🤣", re.I), ("😂", "🤣")),
        ("sad", re.compile(r"好累|難過|嗚|想哭|好煩|崩潰|厭世|qq|😭|🥲|😢", re.I), ("🥺", "🫂")),
        ("happy", re.compile(r"開心|好耶|太棒|終於|成功|通過|錄取|上岸|恭喜|生日快樂|🎉|🥳", re.I), ("🎉", "👏")),
    )

    def _lurk_emoji(self, char, text: str) -> str:
        """這則訊息適合按什麼表情；沒梗、沒情緒、跟興趣無關就回空字串。危機訊息絕對不按表情。"""
        try:
            if _mod("companion.state.crisis").crisis_keyword(text):
                return ""
        except Exception:
            log.debug("crisis keyword check failed", exc_info=True)
        rng = self.ctx.rng
        for _kind, pat, emojis in self._LURK_KINDS:
            if pat.search(text):
                return rng.choice(list(emojis))
        interests = _sub(char, "interests", []) or []
        if isinstance(interests, Obj):
            interests = list(interests.raw().keys())
        if any(isinstance(k, str) and k and k in text for k in interests):
            return rng.choice(["👀", "👍"])
        return ""

    async def _maybe_lurk_react(self, char, batch: list[Msg], sender, activity, state, rel) -> bool:
        """插話兩關沒過時呼叫。以低機率排一個「晚一點按表情」到背景（不持有頻道鎖等待）。回 True = 有排。"""
        rng, clock = self.ctx.rng, self.ctx.clock
        last = batch[-1]
        if activity.name == "sleep" or not hasattr(sender, "react"):
            return False
        emoji = self._lurk_emoji(char, " ".join(m.content or "" for m in batch))
        if not emoji:
            return False
        if rng.random() >= float(self._b("lurk_react_rate", 0.07)):
            return False
        now = clock.now()
        if self._hour_count("_lurk_times", last.channel_id, now) >= int(self._b("lurk_react_max_per_hour", 3)):
            await self._decision(char, last.author_id, "lurk_react_capped")
            return False
        delay = tailed_delay(rng, 8.0, 60.0)          # 滑到、看完，過一下才按
        if activity.name != "free":                   # 忙碌：照作息延後（跟只按表情的回覆同一套）
            d = decide.reply_delay(activity, state, rel, Appraisal(reply_need="react"), rng, self.cfg)
            if d is None:
                return False
            delay += d
        self._hour_note("_lurk_times", last.channel_id, now)
        await self._decision(char, last.author_id, "lurk_react_scheduled", emoji=emoji, delay=round(delay, 1))
        task = asyncio.ensure_future(self._lurk_react_later(char, last, emoji, delay, sender))
        tasks = self.__dict__.setdefault("_lurk_tasks", set())
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        return True

    async def _lurk_react_later(self, char, msg: Msg, emoji: str, delay: float, sender) -> None:
        try:
            await self.ctx.clock.sleep(delay)
            if getattr(self.ctx, "paused", False):
                return
            act = await self.ctx.sched.current_activity(char)
            if act.name == "sleep":                   # 等的中間睡著了：不按
                await self._decision(char, msg.author_id, "lurk_react_skipped", reason="sleeping")
                return
            await sender.react(msg.discord_id, emoji)
            await self._decision(char, msg.author_id, "lurk_react", emoji=emoji)
        except Exception:
            log.warning("lurk react failed", exc_info=True)

    @staticmethod
    def _yes_prob(res) -> float:
        lp = getattr(res, "logprobs", None)
        try:
            if lp:
                first = lp[0] if isinstance(lp, list) else lp
                tops = first.get("top_logprobs") if isinstance(first, dict) else None
                if tops is None and isinstance(first, dict) and "token" in first:
                    tops = [first]
                y = n = 0.0
                for t in tops or []:
                    tok = str(t.get("token", "")).strip().upper()
                    if tok.startswith("Y"):
                        y += math.exp(t["logprob"])
                    elif tok.startswith("N"):
                        n += math.exp(t["logprob"])
                if y + n > 0:
                    return y / (y + n)
        except Exception:
            pass
        t = (getattr(res, "text", "") or "").strip().upper()
        return 1.0 if t.startswith("Y") else 0.0

    # ------------------------------------------------------------------ scheduled
    async def run_scheduled(self, char: Obj, action: dict, sender: Sender) -> str:
        """執行一個到期的排程動作，回傳結果（done/failed/expired/superseded/requeued/busy/taken）。
        晚回、睡醒再回跟即時回覆一樣要拿這個人的個人鎖（sender.user_lock）：鎖被占著（即時回覆正在處理、
        可能正要把新訊息併進這一列）就先不跑，留 pending 等下一輪。"""
        lock = getattr(sender, "user_lock", None)
        if lock is not None:
            if lock.locked():
                await self._decision(char, action.get("user_id") or 0, "scheduled_busy", id=action["id"],
                                     kind=action.get("kind"))
                return "busy"
            async with lock:
                return await self._run_scheduled_held(char, action, sender)
        return await self._run_scheduled_held(char, action, sender)

    async def _run_scheduled_held(self, char: Obj, action: dict, sender: Sender) -> str:
        ctx = self.ctx
        aid = action["id"]
        kind = action.get("kind")
        uid = action.get("user_id")
        max_age = float(self._b("catchup_max_hours", 6)) * 3600.0
        if kind == "late_reply":
            stale = _sub(decide.timing_cfg(self.cfg), "stale_drop_hours", 6)
            max_age = min(max_age, float(stale) * 3600.0)
        if ctx.clock.now() - float(action.get("due_at", 0)) > max_age:
            await ctx.db.execute("UPDATE scheduled_actions SET status='expired' WHERE id=? AND status='pending'", (aid,))
            await self._decision(char, uid or 0, "scheduled_expired", id=aid, kind=kind)
            return "expired"
        if kind == "wake_reply":
            why = await self._wake_reply_superseded(char, action)
            if why:
                if not why.startswith("already_"):     # 已經被併進別次回覆的保留原狀態（merged）
                    await ctx.db.execute(
                        "UPDATE scheduled_actions SET status='superseded' WHERE id=? AND status='pending'", (aid,))
                await self._decision(char, uid or 0, "wake_reply_superseded", id=aid, reason=why)
                return "superseded"
        # 原子搶佔：只有把 pending 改成 running 的那一方負責回（即時回覆的接手/合併也是同一個條件）
        claimed = await self._claim_scheduled(aid, "pending", "running")
        if claimed is None:
            await self._decision(char, uid or 0, "scheduled_taken", id=aid, kind=kind)
            return "taken"
        register = getattr(sender, "register", None)
        if callable(register):          # 登記成這個人正在進行的回覆：對方又傳訊息就會打斷它
            register()
        status = "done"
        try:
            payload = json.loads(claimed.get("payload_json") or action.get("payload_json") or "{}")
            sent = True
            if kind == "wake_reply":
                batch = self._msgs_from_payload(payload)
                sent = await self._respond(char, batch, sender, mode="wake", log_user=False)
            elif kind == "late_reply":
                batch = self._msgs_from_payload(payload)
                sent = await self._respond(char, batch, sender, mode="late", log_user=False, late_info=payload)
            elif kind in ("follow_up", "proactive"):
                await self.proactive(char, uid, payload.get("kind", "follow_up" if kind == "follow_up" else "miss_you"),
                                     sender)
            if kind in ("wake_reply", "late_reply") and not sent and sender.interrupted():
                # 還沒送出就被對方的新訊息打斷：改回 pending，讓新的那批併進來或接手（不然舊訊息就沒人回了）
                status = "requeued"
        except Exception:
            log.exception("scheduled action %s failed", aid)
            status = "failed"
        finally:
            self._floor_release(sender)
            unregister = getattr(sender, "unregister", None)
            if callable(unregister):
                unregister()
        await ctx.db.execute("UPDATE scheduled_actions SET status=? WHERE id=? AND status='running'",
                             ("pending" if status == "requeued" else status, aid))
        if status == "requeued":
            await self._decision(char, uid or 0, "scheduled_requeued", id=aid, kind=kind)
        return status
