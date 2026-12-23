"""一次回覆的完整流程（plan §8）。所有隨機用 ctx.rng，時間用 ctx.clock。"""
from __future__ import annotations

import asyncio
import dataclasses
import importlib
import json
import logging
import math
from datetime import datetime

from companion.behavior import decide
from companion.behavior.hesitate import HesitateMixin, retract_hints, retracted_view
from companion.memory.fuzzy import sharpen_lines
from companion.state.user_rhythm import RhythmMixin
from companion.behavior.human import HumanMixin
from companion.behavior.life import LifeMixin
from companion.behavior.mimic import MimicMixin
from companion.behavior.overlook import OverlookMixin
from companion.behavior.postprocess import PLAN_LIMITS, postprocess
from companion.behavior.proactive import KIND_HINTS, hazard_probability, in_quiet_hours
from companion.behavior.reminding import RemindMixin
from companion.behavior.repetition import asked_to_repeat
from companion.behavior.typing import addendum_delay, maybe_typo, typing_delay
from companion.prompt.builder import build_chat_messages
from companion.types import Activity, Appraisal, AppContext, Msg, Obj, Sender

log = logging.getLogger(__name__)

_FALLBACK_TIMEZONE = "Asia/Taipei"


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


def _is_q(s: str) -> bool:
    return "？" in s or "?" in s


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

    def _hints(self, history, char, local_now: datetime, appraisal: Appraisal, mode: str, woke: bool) -> list[str]:
        hints: list[str] = []
        a_lines = [h["content"] for h in history if h.get("role") == "assistant"][-3:]
        if len(a_lines) == 3 and all(_is_q(x) for x in a_lines):
            hints.append("這次不用反問，直接回應就好。")
        cps = _sub(_sub(char, "speech_style"), "catchphrases", []) or []
        used = [c for c in cps if any(c in x for x in a_lines)]
        if used:
            hints.append("最近已經用過「" + "」「".join(used) + "」，這次先別再用。")
        if local_now.hour < 5:
            hints.append("現在是凌晨，如果對方還醒著，可以自然地問一句怎麼還沒睡。")
        if woke:
            hints.append("你剛睡醒（或被吵醒），腦袋還有點迷糊，打字很短，只回重點，不要逐則回覆。")
        if appraisal.distress_level >= 0.7:
            hints.append("對方現在狀態很不好：認真、溫柔地陪著，不要開玩笑、不要冷淡。")
        if mode == "chime":
            hints.append("沒有人叫你，是你自己看到想插一句。很短、很自然，像路過隨口接話。")
        return hints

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
        hist = []
        for r in rows:
            role = r.get("role", "user")
            if role == "assistant":
                name = char.get("name", "")
            else:
                name = names.get(r.get("author_id")) or ("群友" if in_guild or role == "other" else user_name)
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
            if role == "other":
                return False
            aid = h.get("author_id")
            if aid is not None and not access.user_allowed(aid, h.get("guild_id", gid)):
                return False
        return True

    @staticmethod
    def _batch_text(batch: list[Msg], in_guild: bool) -> str:
        lines = []
        for m in batch:
            c = m.content or ""
            if m.attachments and not getattr(m, "annotated", False):
                c = (c + " [附件]").strip()
            lines.append(f"{m.author_name}: {c}" if in_guild else c)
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
                    *, batch_files: dict | None = None, sender=None):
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
                                 reasoning=reasoning, session_id=session_id)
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
                            batch_text: str = "") -> list[str]:
        """逐則送出並記錄。有給 rel 才會猶豫、害羞收回、依熟悉度改錯字（hesitate.py）；沒給（提醒）完全照舊。"""
        ctx = self.ctx
        rng = ctx.rng
        store = _mod("companion.memory.store")
        sent: list[str] = []
        plan = await self._hesitate_plan(char, bubbles, sender, state, rel, appraisal, batch_text,
                                         guild_id=guild_id, user_id=user_id)
        for i, b in enumerate(bubbles):
            if sender.interrupted():
                await self._decision(char, user_id, "send_aborted", sent=len(sent), total=len(bubbles))
                break
            if i > 0 and i == len(bubbles) - 1 and b.startswith(("對了", "欸")):
                await ctx.clock.sleep(addendum_delay(rng))
                if sender.interrupted():
                    await self._decision(char, user_id, "send_aborted", sent=len(sent), total=len(bubbles))
                    break
            tstate = _typing_state(state)
            d = typing_delay(b, char, tstate, rng)
            typo = maybe_typo(b, char, tstate, rng)
            rt = reply_to if (i == 0 and guild_id is not None) else None
            out = await self._deliver_bubble(char, b, sender, d=d, typo=typo, reply_to=rt, plan=plan, index=i,
                                             user_id=user_id)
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
                               appraisal=None, batch_text: str = "") -> list[str]:
        kw = dict(scope=scope, channel_id=channel_id, guild_id=guild_id, user_id=user_id, reply_to=reply_to)
        hes = dict(rel=rel, appraisal=appraisal, batch_text=batch_text)    # 只給 _send_bubbles（_send_media 不收）
        if item is None:
            return await self._send_bubbles(char, bubbles, sender, state, **kw, **hes)
        if not bubbles:
            ok = await self._send_media(char, item, sender, reply_to=reply_to if guild_id is not None else None, **{
                k: v for k, v in kw.items() if k != "reply_to"})
            return [self._media_tag(item)] if ok else []
        between = len(bubbles) >= 2 and self.ctx.rng.random() < 0.3
        head, tail = (bubbles[:-1], bubbles[-1:]) if between else (bubbles, [])
        sent = await self._send_bubbles(char, head, sender, state, **kw, **hes)
        if len(sent) == len(head) and not sender.interrupted():
            if await self._send_media(char, item, sender, reply_to=None, **{
                    k: v for k, v in kw.items() if k != "reply_to"}):
                sent.append(self._media_tag(item))
        if tail and not sender.interrupted():
            sent += await self._send_bubbles(char, tail, sender, state, **{**kw, "reply_to": None}, **hes)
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
    async def _wait_reply(self, delay: float, sender: Sender) -> None:
        """等到該回的時候。對方又傳了新訊息就不等了：這則會作廢，新的那批排在後面，不該陪它等完。"""
        end = self.ctx.clock.now() + delay
        while not sender.interrupted():
            left = end - self.ctx.clock.now()
            if left <= 0:
                return
            await self.ctx.clock.sleep(min(left, 2.0))

    async def respond(self, char: Obj, batch: list[Msg], sender: Sender) -> None:
        await self._respond(char, batch, sender, mode="normal", log_user=True)

    async def _respond(self, char: Obj, batch: list[Msg], sender: Sender, *, mode: str, log_user: bool,
                       late_info: dict | None = None, chime_hint: str = "") -> bool:
        ctx = self.ctx
        if not batch:
            return False
        rng, clock, cfg = ctx.rng, ctx.clock, self.cfg
        store = _mod("companion.memory.store")
        last = batch[-1]
        uid = last.author_id
        in_guild = last.guild_id is not None
        scope = f"ch:{last.channel_id}" if in_guild else f"dm:{uid}"
        await self._apply_edits(batch)   # 等待期間被改字的訊息換成最新版
        rel = await ctx.rel.get(char.id, uid)
        settings = await self._user_settings(uid)
        user_name = settings.get("call_me") or rel.nickname or last.author_name
        history = await self._load_history(char, scope, batch, user_name, in_guild)
        if log_user:
            for m in batch:
                await store.log_message(ctx.db, clock, character_id=char.id, guild_id=m.guild_id,
                                        channel_id=m.channel_id, author_id=m.author_id, role="user",
                                        content=m.content, discord_msg_id=m.discord_id, scope_key=scope)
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
            appraisal = Appraisal(reply_need="short")
        else:
            try:
                appraisal = await _mod("companion.state.appraisal").appraise(
                    ctx.llm, char, state=state, rel=rel, activity=activity,
                    recent=[{"role": h["role"] if h["role"] == "assistant" else "user", "name": h["name"],
                             "content": h["content"]} for h in history[-4:]],
                    batch_text=batch_text)
            except Exception:
                log.exception("appraise failed; using default")
                appraisal = Appraisal()
        if reminding:
            if appraisal.reply_need in ("none", "react"):     # 一定要用文字講清楚時間
                appraisal.reply_need = "short"
            appraisal.tool_kinds = [k for k in appraisal.tool_kinds if k != "calc"]   # 日期已經算好了
            appraisal.needs_tool = bool(appraisal.tool_kinds)

        up = await self._tension_update(char, uid, rel, appraisal, batch_text, in_guild=in_guild, mode=mode)

        async def after(sent_n: int):
            try:
                await ctx.state.apply_impact(char, appraisal.valence_impact, appraisal.intensity,
                                             energy_cost=0.01 * sent_n)
                interact = getattr(ctx.state, "apply_interaction", None)   # v7 細部狀態（寂寞/無聊/煩躁…）
                if interact is not None:
                    await interact(char, appraisal)
                await ctx.rel.on_interaction(char, uid, appraisal)
                await ctx.mem.note_message(char, uid, scope)
            except Exception:
                log.exception("post-reply bookkeeping failed")

        if appraisal.reply_need in ("none", "react"):     # 已經決定不用文字回：偶爾打了幾秒字又停掉
            await self._ghost_typing(char, uid, rel, state, activity, appraisal, batch_text, sender,
                                     in_guild=in_guild, mode=mode)
        if appraisal.reply_need == "none":
            await self._decision(char, uid, "no_reply", reason="appraisal_none")
            await after(0)
            return False
        if appraisal.reply_need == "react":
            emoji = appraisal.react_emoji or "👍"
            try:
                await sender.react(last.discord_id, emoji)
            except Exception:
                log.exception("react failed")
            await self._decision(char, uid, "react", emoji=emoji)
            await after(0)
            return False

        # --- delay / sleeping
        woke = mode == "wake"
        timing = None
        reply_to_id = last.discord_id
        if mode == "normal":
            if decide.timing_cfg(cfg) is None:
                delay = decide.reply_delay(activity, state, rel, appraisal, rng, cfg)
            else:
                pending = await self._pending_late(char.id, uid, last.channel_id)
                tctx = await self._timing_context(char, uid, scope, batch, batch_text, rel, appraisal, last, pending)
                tctx["tension"] = rel.tension   # 吵架張力（已套用 distress 安全規則）
                if reminding:
                    tctx["force"] = tctx["force"] or "reminder"
                timing = decide.plan_reply_timing(activity, state, rel, appraisal, rng, cfg, tctx)
                await self._decision(char, uid, "timing", mode=timing.mode, delay=timing.delay_s,
                                     forced=timing.forced, reasons=timing.reasons, probs=timing.probs,
                                     ack=timing.ack, pending=bool(pending))
                delay = None if timing.mode == "sleep" else timing.delay_s
                if pending and timing.mode != "sleep":
                    takeover = timing.forced in decide._STRONG_FORCED or reminding
                    if not takeover:
                        await self._merge_late(char, uid, pending, batch, appraisal, timing)
                        return False
                    old = self._msgs_from_payload(json.loads(pending["payload_json"] or "{}"))
                    await ctx.db.execute("UPDATE scheduled_actions SET status='merged' WHERE id=?", (pending["id"],))
                    await self._decision(char, uid, "late_reply_takeover", id=pending["id"], reason=timing.forced)
                    batch = old + batch
                    history = await self._load_history(char, scope, batch, user_name, in_guild)
                    batch_text = self._batch_text(batch, in_guild)
                elif timing.mode in ("late", "very_late"):
                    await self._schedule_late(char, uid, batch, appraisal, timing, sender, scope)
                    return False
                elif pending is not None and timing.mode == "sleep":
                    batch = self._msgs_from_payload(json.loads(pending["payload_json"] or "{}")) + batch
                    await ctx.db.execute("UPDATE scheduled_actions SET status='merged' WHERE id=?", (pending["id"],))
            if delay is None:
                if decide.wake_exception(rel, appraisal, rng):
                    delay = rng.uniform(30.0, 120.0)
                    woke = True
                    await self._decision(char, uid, "woken_up", affection=rel.affection)
                else:
                    await self._schedule_wake(char, uid, batch, activity)
                    return False
        elif mode == "wake":
            delay = rng.uniform(5.0, 30.0)
        elif mode == "late":
            if activity.name == "sleep":   # 到點時剛好睡著：改成睡醒再回
                await self._schedule_wake(char, uid, batch, activity)
                return False
            delay = rng.uniform(2.0, 8.0)
            reply_to_id = (late_info or {}).get("reply_to") or last.discord_id
        else:
            delay = rng.uniform(2.0, 12.0)
        if reminding:         # 就算在忙，也會先回一句「好，三點叫你」
            delay = min(delay, rng.uniform(4.0, 20.0))
        await self._decision(char, uid, "reply", delay=round(delay, 1), activity=activity.name, mode=mode,
                             need=appraisal.reply_need)
        await self._wait_reply(delay, sender)
        if sender.interrupted():
            await self._decision(char, uid, "interrupted_before_reply")
            return False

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
        hints = self._hints(history, char, now_local, appraisal, mode, woke)
        if chime_hint:         # 不是一般插話：換掉「看到想插一句」那句
            hints[-1] = chime_hint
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
                                   f"{char.id}:{scope}", batch_files=self._batch_files(batch), sender=sender)
        except Exception as e:  # noqa: BLE001
            log.exception("chat failed")
            await self._decision(char, uid, "llm_error", error=str(e)[:200])
            return False
        if own and len(messages) == n_msgs and not asked_to_repeat(batch_text):
            res = await self._retry_if_repeat(char, uid, res, messages, own, purpose="chat", params=params,
                                              reasoning=reasoning, session_id=f"{char.id}:{scope}")
        reply_text, picked = res.text, None
        if media is not None:   # 標記一律剝掉，即使這輪沒有提供候選
            reply_text, picked = media.extract(res.text, offer)
        bubbles = postprocess(reply_text, plan=plan, char=char, state=state, rel=rel, rng=rng, cfg=cfg,
                              truncated=(res.finish_reason == "length"), **self._mimic_post(char, uid, rel, appraisal))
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
            await after(0)
            return False
        sent = await self._send_with_media(char, bubbles, media_item, sender, state, scope=scope,
                                           channel_id=last.channel_id, guild_id=last.guild_id, user_id=uid,
                                           reply_to=reply_to_id, rel=rel, appraisal=appraisal,
                                           batch_text=batch_text)
        await after(len(sent))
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

    async def _merge_late(self, char, uid, pending: dict, batch: list[Msg], appraisal: Appraisal, timing) -> None:
        """排程中的晚回又收到新訊息：併進同一列，不開第二個計時器。使用者持續在聊或很急 → 提前。"""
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
        await ctx.db.execute("UPDATE scheduled_actions SET payload_json=?, due_at=? WHERE id=?",
                             (json.dumps(payload, ensure_ascii=False, default=str), due, pending["id"]))
        await self._decision(char, uid, "late_reply_merged", id=pending["id"], n=len(payload["msgs"]),
                             pulled_forward=pulled, continuous=continuous, urgent=urgent, due_at=due)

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
                emojis = rs.get("ack_emojis") or ["🙂", "👍"]
                await sender.react(last.discord_id, ctx.rng.choice(list(emojis)))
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

    async def _schedule_wake(self, char: Obj, uid: int, batch: list[Msg], activity: Activity) -> None:
        db, clock = self.ctx.db, self.ctx.clock
        last = batch[-1]
        due = activity.wake_at or (clock.now() + 3600.0)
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

    # ------------------------------------------------------------------ proactive
    async def proactive(self, char: Obj, user_id: int, kind: str, sender: Sender) -> None:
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
                if not followups:
                    kind = "miss_you"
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
        hints += self._hints(history, char, now_local, Appraisal(), "proactive", False)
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
        max_day = int(self._b("proactive_max_per_day", 3))
        default_quiet = self._b("quiet_hours_default", ["01:00", "08:00"])
        soft = float(_sub(_sub(cfg, "budget"), "daily_budget_usd", 0.5)) * float(
            _sub(_sub(cfg, "budget"), "soft_ratio", 0.8))
        for r0 in rels:
            uid = r0.user_id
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
                await self.proactive(char, uid, kind, make_sender(uid))
            except Exception:
                log.exception("tick_proactive failed for user %s", uid)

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
        # 上下文一律先記下來（沒插話也要留在頻道歷史裡）
        for m in batch:
            await store.log_message(ctx.db, clock, character_id=char.id, guild_id=m.guild_id,
                                    channel_id=m.channel_id, author_id=m.author_id, role="user",
                                    content=m.content, discord_msg_id=m.discord_id, scope_key=scope)
        activity = await ctx.sched.current_activity(char)
        if activity.name == "sleep":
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
        rel = await ctx.rel.get(char.id, last.author_id)
        rows = await store.recent_messages(ctx.db, char.id, scope, 30)
        mine = [r for r in rows if r.get("role") == "assistant"]
        since = (clock.now() - mine[-1]["created_at"]) / 60.0 if mine else 1e9
        text = " ".join(m.content for m in batch)
        jealous = await self._jealous_hint(char, batch, state, rel, activity, since)
        if jealous:
            return await self._respond(char, batch, sender, mode="chime", log_user=False, chime_hint=jealous)
        p = decide.chime_in_probability(char, state, rel, text, since, cfg)
        roll = rng.random()
        if roll >= p:
            await self._decision(char, last.author_id, "chime_gate1_fail", p=round(p, 4))
            return False
        # 第二關：1-token Y/N
        interests = _sub(char, "interests", []) or []
        recent_txt = "\n".join(f"{r.get('content','')}" for r in rows[-6:])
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
            return False
        await self._decision(char, last.author_id, "chime_pass", p=round(p, 4), p_yes=round(py, 3))
        return await self._respond(char, batch, sender, mode="chime", log_user=False)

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
    async def run_scheduled(self, char: Obj, action: dict, sender: Sender) -> None:
        ctx = self.ctx
        aid = action["id"]
        kind = action.get("kind")
        uid = action.get("user_id")
        max_age = float(self._b("catchup_max_hours", 6)) * 3600.0
        if kind == "late_reply":
            stale = _sub(decide.timing_cfg(self.cfg), "stale_drop_hours", 6)
            max_age = min(max_age, float(stale) * 3600.0)
        if ctx.clock.now() - float(action.get("due_at", 0)) > max_age:
            await ctx.db.execute("UPDATE scheduled_actions SET status='expired' WHERE id=?", (aid,))
            await self._decision(char, uid or 0, "scheduled_expired", id=aid, kind=kind)
            return
        await ctx.db.execute("UPDATE scheduled_actions SET status='running' WHERE id=?", (aid,))
        try:
            payload = json.loads(action.get("payload_json") or "{}")
            if kind == "wake_reply":
                batch = self._msgs_from_payload(payload)
                await self._respond(char, batch, sender, mode="wake", log_user=False)
            elif kind == "late_reply":
                batch = self._msgs_from_payload(payload)
                await self._respond(char, batch, sender, mode="late", log_user=False, late_info=payload)
            elif kind in ("follow_up", "proactive"):
                await self.proactive(char, uid, payload.get("kind", "follow_up" if kind == "follow_up" else "miss_you"),
                                     sender)
            status = "done"
        except Exception:
            log.exception("scheduled action %s failed", aid)
            status = "failed"
        await ctx.db.execute("UPDATE scheduled_actions SET status=? WHERE id=?", (status, aid))
