"""「更像真人」的行為掛鉤（劇情弧提示、特殊日子問候、吵架張力、被敷衍的小失落、角色自己的小失誤、自己的看法、
注意到刪/改訊息）。

以 mixin 形式提供給 `companion.pipeline.Pipeline`，讓 pipeline.py 只需要極小的呼叫點。
所有方法都是「盡力而為」：缺少選用元件（ctx.arcs / ctx.special_days / ctx.tension）或資料表時一律靜默略過，
不影響主流程。需要的隨機一律走 ctx.rng，時間一律走 ctx.clock。
"""
from __future__ import annotations

import difflib
import importlib
import json
import logging
import re
from types import SimpleNamespace

from companion.behavior.opinion import OpinionMixin
from companion.behavior.proactive import in_quiet_hours
from companion.types import Appraisal, Obj

log = logging.getLogger(__name__)

SENSITIVE_RE = re.compile(
    r"自殺|想死|不想活|輕生|自殘|割腕|密碼|身分證|身份證|卡號|帳號|銀行|醫院|病情|憂鬱|癌|懷孕|墮胎|分手|外遇|"
    r"愛你|喜歡你|告白|做愛|裸|性愛|薪水|負債|欠錢")
DELETED_PLACEHOLDER = "[已刪除]"
NOTICE_WINDOW_S = 600.0        # 刪除/改字後超過這麼久就不評論
EDIT_WINDOW_S = 300.0          # 改字只在 5 分鐘內才當一回事
EDIT_HINT_TTL_S = 1800.0
_FLIP_WORDS = ("不", "沒", "別", "取消", "算了", "改成", "改天")


def _sub(o, key, default=None):
    if o is None:
        return default
    try:
        return o.get(key, default)
    except Exception:
        return default


def edit_is_meaningful(old: str, new: str) -> bool:
    """改字是否「改了意思」：純錯字修正（差 1~2 字、高度相似）不算。"""
    old, new = (old or "").strip(), (new or "").strip()
    if old == new:
        return False
    ratio = difflib.SequenceMatcher(None, old, new).ratio()
    delta = abs(len(new) - len(old))
    if ratio < 0.7:
        return True
    if any(new.count(w) > old.count(w) for w in _FLIP_WORDS):   # 加了否定/取消字眼：意思可能整個反過來
        return True
    return delta >= 4 and ratio < 0.9


SLIP_CRISIS_DAYS = 7.0         # 對方危機後這麼多天內，角色不主動犯任何小失誤
SLIP_CRISIS_AT = 0.7           # distress 到這個程度才算危機（只是難過不算）
CORRECTION_RECENT_S = 6 * 3600.0   # 角色這段時間內有說過話，對方的「不是啦 是…」才可能是在糾正角色

BRUSHOFF_QUIET = (23, 6)       # 深夜（當地 23 點～6 點）大家都在收尾，回「嗯」很正常，不算敷衍


class HumanMixin(OpinionMixin):
    # ------------------------------------------------------------------ helpers
    def _flag(self, key: str, default: bool = True) -> bool:
        return bool(self._b(key, default))

    async def _kv_get(self, key: str):
        row = await self.ctx.db.fetchone("SELECT value FROM kv WHERE key=?", (key,))
        return row["value"] if row else None

    async def _kv_set(self, key: str, value: str) -> None:
        await self.ctx.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)", (key, value))

    async def _kv_del(self, key: str) -> None:
        await self.ctx.db.execute("DELETE FROM kv WHERE key=?", (key,))

    # ------------------------------------------------------------------ 吵架張力
    async def _tension_update(self, char, uid: int, rel, appraisal: Appraisal, batch_text: str, *,
                              in_guild: bool, mode: str):
        """依這輪 appraisal 更新 tension，並把「有效值」寫進 rel.tension（距離 distress 安全規則已套用）。
        也順便檢查「被敷衍」（角色認真講了一件事，對方只回嗯/喔）。"""
        ctx = self.ctx
        self.__dict__.setdefault("_turn_text", {})[(char.id, uid)] = batch_text or ""   # 給 _human_hints 的看法提示用
        try:
            if appraisal.distress_level >= 0.5 and getattr(ctx, "arcs", None) is not None:
                await ctx.arcs.note_crisis(char.id)       # 使用者危機 → 劇情弧 24 小時內不開新弧
        except Exception:
            log.debug("note_crisis failed", exc_info=True)
        try:      # 危機：記下時間，之後一段時間內角色不主動犯小失誤（忘了追問、冷淡後補解釋）
            from companion.state.crisis import crisis_keyword
            if appraisal.distress_level >= SLIP_CRISIS_AT or crisis_keyword(batch_text or ""):
                await self._kv_set(f"slipcrisis:{char.id}:{uid}", str(ctx.clock.now()))
        except Exception:
            log.debug("slip crisis note failed", exc_info=True)
        eng = getattr(ctx, "tension", None)
        if eng is None or not getattr(eng, "enabled", True) or not self._flag("quarrel_enabled"):
            rel.tension = 0.0
            return None
        try:
            if mode == "chime":
                rel.tension = 0.0
                return None
            up = await eng.on_appraisal(char, uid, appraisal, batch_text)
            await self._brushoff_update(char, uid, rel, appraisal, batch_text, up, in_guild=in_guild, mode=mode)
            rel.tension = up.effective
            if up.event in ("rise", "cleared", "softened", "ignored_distress", "brushoff"):
                await self._decision(char, uid, "tension", event=up.event, before=round(up.before, 3),
                                     after=round(up.after, 3), effective=round(up.effective, 3))
            if up.event == "cleared" and getattr(up, "reconciled", ""):
                await self._after_makeup(char, uid, up, rel)
            return up
        except Exception:
            log.exception("tension update failed")
            rel.tension = 0.0
            return None

    async def _after_makeup(self, char, uid: int, up, rel=None) -> None:
        """真的吵過又和好：信任暫時打一點折（隨時間恢復），並記一條低重要度的事件記憶。各自容錯。
        rel：這輪後面 describe 要用的關係物件；寫完折扣就把新的 trust_dip 附上去，當輪提示就會反映。"""
        ctx = self.ctx
        try:
            dip = getattr(ctx.rel, "trust_dip", None)
            if dip is not None:
                await dip(char, uid, 2.0 + 6.0 * float(getattr(up, "peak", 0.0) or 0.0))
                attach = getattr(ctx.rel, "_attach_dip", None)
                if rel is not None and attach is not None:
                    await attach(char.id, rel)
        except Exception:
            log.debug("trust dip failed", exc_info=True)
        try:
            remember = getattr(ctx.mem, "remember_event", None)
            if remember is not None:
                await remember(char, uid, f"之前因為{up.reconciled}有點不開心，後來對方道歉，和好了",
                               keywords=["和好"], importance=1)
        except Exception:
            log.debug("makeup memory failed", exc_info=True)

    async def _brushoff_update(self, char, uid: int, rel, appraisal: Appraisal, batch_text: str, up, *,
                               in_guild: bool, mode: str) -> int:
        """角色剛認真分享/問了一件事，對方只回「嗯」「喔」「👍」→ 一點點失落（tension 小幅上升，上限很低）。
        結果寫進 up（event="brushoff"、up.brushoff=程度）。只在私訊、馬上回的時候；對方難過、道歉、吵架剛有變化、
        還不熟、深夜、對方說過在忙/要睡都不算。回傳程度（0 = 不算）。"""
        eng = getattr(self.ctx, "tension", None)
        if (in_guild or mode != "normal" or eng is None or not self._flag("brushoff_enabled")
                or up is None or up.event or appraisal.distress_level >= 0.5 or appraisal.apology
                or getattr(rel, "stage", "") == "stranger"):
            return 0
        try:
            from companion.state import quarrel as q
            if not q.is_minimal_reply(batch_text):
                return 0
            try:
                h = self.ctx.clock.local(self._tz(char)).hour
                if h >= BRUSHOFF_QUIET[0] or h < BRUSHOFF_QUIET[1]:
                    return 0
            except Exception:
                pass
            bo = await eng.check_brushoff(char, uid, batch_text)
            if not bo.level:
                return 0
            up.after, up.event, up.brushoff = bo.after, "brushoff", bo.level
            up.effective = q.effective(bo.after, appraisal.distress_level)
            # 本來不打算回（只回「嗯」嘛）：有時候還是會忍不住輕輕問一句
            if appraisal.reply_need in ("none", "react"):
                att = _sub(_sub(char, "temperament"), "attachment", "") or ""
                p = (0.55 if bo.level >= 2 else 0.3) * {"anxious": 1.4, "avoidant": 0.5}.get(att, 1.0)
                if self.ctx.rng.random() < p:
                    appraisal.reply_need, appraisal.react_emoji = "short", ""
            await self._decision(char, uid, "brushoff", level=bo.level, streak=bo.streak, heartfelt=bo.heartfelt,
                                 reply=appraisal.reply_need)
            return bo.level
        except Exception:
            log.debug("brushoff check failed", exc_info=True)
            return 0

    @staticmethod
    def _plan_tension(plan: str, rel, appraisal: Appraisal, rng) -> str:
        t = float(getattr(rel, "tension", 0.0) or 0.0)
        if t < 0.35 or appraisal.distress_level >= 0.5:
            return plan
        from companion.state.quarrel import plan_with_tension
        return plan_with_tension(plan, t, rng)

    def _tension_mult(self, rel) -> float:
        """proactive 頻率倍率：張力越高越少主動。"""
        t = float(getattr(rel, "tension", 0.0) or 0.0)
        return max(0.0, 1.0 - 0.8 * t)

    async def _tension_tick(self, char, uid: int, rel) -> None:
        """proactive tick：衰減、被晾、承諾落空。結果寫進 rel.tension。"""
        eng = getattr(self.ctx, "tension", None)
        if eng is None or not getattr(eng, "enabled", True) or not self._flag("quarrel_enabled"):
            rel.tension = 0.0
            return
        try:
            await eng.check_neglect(char, uid)
            await eng.check_broken_promises(char, uid)
            rel.tension = await eng.current(char, uid)
            if (self._flag("own_fault_enabled") and rel.tension < 0.35 and hasattr(eng, "check_own_fault")
                    and await self._slip_ok(char, uid, rel)):
                what = await eng.check_own_fault(char, uid, self.ctx.rng)     # 角色自己忘了關心的事（很少發生）
                if what:
                    await self._decision(char, uid, "own_fault", what=what[:60])
        except Exception:
            log.debug("tension tick failed", exc_info=True)

    async def _slip_ok(self, char, uid: int, rel) -> bool:
        """角色可不可以「主動」犯小失誤：功能開著、不是陌生人（關係太淺不犯錯）、對方最近沒有危機。
        回應對方的糾正（記錯、誤會）不看這個。"""
        if not self._flag("slips_enabled"):
            return False
        if str(getattr(rel, "stage", "") or "stranger") == "stranger":
            return False
        try:
            raw = await self._kv_get(f"slipcrisis:{char.id}:{uid}")
            if raw and self.ctx.clock.now() - float(raw) < SLIP_CRISIS_DAYS * 86400.0:
                return False
        except Exception:
            return False
        return True

    async def _slip_hints(self, char, uid: int, rel, appraisal: Appraisal, mode: str, in_guild: bool, scope: str,
                          batch_text: str, *, apologized: bool) -> list[str]:
        """其他小失誤的提示：被糾正記錯/被說誤會（回應型，不限頻率）、狀態差時回短、之後補解釋（主動型，很少）。"""
        ctx = self.ctx
        eng = getattr(ctx, "tension", None)
        if eng is None or not getattr(eng, "enabled", True) or not self._flag("slips_enabled"):
            return []
        from companion.state import quarrel as q
        hints: list[str] = []
        now = ctx.clock.now()
        # 1) 對方在糾正角色：記錯細節 → 自然承認；誤會意思 → 先確認
        try:
            kind = q.slip_reaction(batch_text) if mode != "chime" else ""
            # pipeline 遇到記憶更正會自己加一句固定的承認提示：那時這裡只補「換個說法」，不重複整段
            dup = (kind == "correction" and getattr(appraisal, "memory_correction", False)
                   and hasattr(getattr(ctx, "mem", None), "correct_async"))
            if kind:
                said = await ctx.db.fetchone(
                    "SELECT 1 AS x FROM messages WHERE character_id=? AND scope_key=? AND role='assistant' "
                    "AND created_at>? LIMIT 1", (char.id, scope, now - CORRECTION_RECENT_S))
                if said:
                    v = await eng.next_variant(char, uid, kind)
                    if dup:
                        hints.append(q.correction_variety_hint(v))
                    else:
                        hints.append(q.misread_hint(v) if kind == "misread" else q.correction_hint(v))
                    await self._decision(char, uid, "slip_" + kind)
        except Exception:
            log.debug("correction hint failed", exc_info=True)
        # 2) 狀態很差 → 回短一點；狀態好了 → 查得到剛剛真的回得很敷衍，低機率補一句解釋
        if in_guild or mode not in ("normal", "late", "wake"):
            return hints
        try:
            state, at = self.__dict__.get("_turn_state", {}).get(char.id) or (None, 0.0)   # pipeline 這輪抓好的狀態
            if now - float(at) > 600.0:      # 太舊（不是這輪的）就不用
                state = None
            why = q.low_mood_reason(state)
            calm = appraisal.distress_level < 0.4 and float(appraisal.valence_impact or 0.0) > -0.3
            if why:
                if calm and not q._HEARTFELT_RE.search(batch_text or ""):   # 對方在分享重要的事：不冷淡
                    hints.append(q.low_mood_hint(why))
                await eng.note_low_mood(char, uid, why)
            elif (calm and not apologized and not appraisal.apology
                  and float(getattr(rel, "tension", 0.0) or 0.0) < 0.35
                  and await self._slip_ok(char, uid, rel)):
                got = await eng.take_curt_explain(char, uid, ctx.rng)
                if got:
                    v = await eng.next_variant(char, uid, "curt")
                    hints.append(q.curt_explain_hint(got["why"], got["reply"], v))
                    await self._decision(char, uid, "slip_curt_explain", why=got["why"])
        except Exception:
            log.debug("low mood hint failed", exc_info=True)
        return hints

    # ------------------------------------------------------------------ 每輪提示
    async def _human_hints(self, char, uid: int, rel, appraisal: Appraisal, mode: str, in_guild: bool,
                           scope: str, up=None, batch_text: str | None = None) -> list[str]:
        ctx = self.ctx
        hints: list[str] = []
        now = ctx.clock.now()
        if batch_text is None:       # pipeline 沒傳就用 _tension_update 記下的這輪訊息
            batch_text = self.__dict__.get("_turn_text", {}).get((char.id, uid), "")
        brushed = False
        # 1) 吵架/和好/被敷衍
        try:
            from companion.state import quarrel as q
            if up is not None and up.event == "cleared":
                hints.append(q.MAKEUP_HINT)
            elif up is not None and up.event == "softened":
                hints.append(q.SOFTEN_HINT)
            elif (up is not None and up.event == "brushoff" and not in_guild
                  and appraisal.distress_level < 0.5 and float(getattr(rel, "tension", 0.0) or 0.0) < 0.35):
                hints.append(q.brushoff_hint(getattr(up, "brushoff", 1)))
                brushed = True
            else:
                h = q.style_hint(float(getattr(rel, "tension", 0.0) or 0.0))
                if h and appraisal.distress_level < 0.5:
                    hints.append(h)
        except Exception:
            log.debug("tension hint failed", exc_info=True)
        apologized = False
        # 1b) 角色自己的錯：上次想起忘了關心對方的事 → 這輪主動道歉（對方難過、吵架中、對方正在道歉時先不說）
        if (not in_guild and mode in ("normal", "late", "wake") and appraisal.distress_level < 0.4
                and float(appraisal.valence_impact or 0.0) > -0.4 and not appraisal.apology
                and float(getattr(rel, "tension", 0.0) or 0.0) < 0.35
                and (up is None or up.event not in ("rise", "cleared", "softened"))):
            try:
                eng = getattr(ctx, "tension", None)
                if eng is not None and hasattr(eng, "take_own_fault") and self._flag("own_fault_enabled"):
                    from companion.state import quarrel as q
                    what = await eng.take_own_fault(char, uid, batch_text or "")   # 這輪對方正好講到也作廢
                    if what:
                        v = await eng.next_variant(char, uid, "own_fault") if hasattr(eng, "next_variant") else 0
                        hints.append(q.own_fault_hint(what, v))       # 道歉說法輪流換
                        apologized = True
                        await self._decision(char, uid, "own_fault_apology", variant=v)
            except Exception:
                log.debug("own fault hint failed", exc_info=True)
        # 1c) 其他小失誤：被糾正、被說誤會、狀態差時回短與事後補解釋
        if not brushed:
            hints += await self._slip_hints(char, uid, rel, appraisal, mode, in_guild, scope, batch_text or "",
                                            apologized=apologized)
        # 2) 劇情弧（依 mention_prob）
        try:
            arcs = getattr(ctx, "arcs", None)
            arc = arcs.cached_arc(char.id) if arcs is not None else None
            if arc and mode != "chime" and ctx.rng.random() < float(arc.get("mention_prob", 0.0)):
                from companion.state.arcs import mention_hint
                hints.append(mention_hint(arc))
        except Exception:
            log.debug("arc hint failed", exc_info=True)
        # 3) 今天是特別的日子
        try:
            sd = getattr(ctx, "special_days", None)
            if sd is not None and not in_guild and self._flag("special_days_enabled"):
                for item in await sd.today(char, uid, now):
                    hints.append(f"今天是{item['text']}。如果對方提到就自然地回應；還沒提過的話，找個自然的時機提一句也可以。")
        except Exception:
            log.debug("special day hint failed", exc_info=True)
        # 4) 對方剛改字 / 剛收回訊息
        if not in_guild:
            try:
                raw = await self._kv_get(f"edithint:{char.id}:{uid}")
                if raw:
                    d = json.loads(raw)
                    await self._kv_del(f"edithint:{char.id}:{uid}")
                    if now - float(d.get("ts", 0)) <= EDIT_HINT_TTL_S and d.get("new"):
                        hints.append(f"對方剛改了上一句為「{str(d['new'])[:80]}」，請以修改後的版本為準，不要回答舊版本。")
            except Exception:
                pass
            try:
                row = await ctx.db.fetchone(
                    "SELECT 1 AS x FROM messages WHERE character_id=? AND scope_key=? AND role='user' "
                    "AND deleted_at IS NOT NULL AND deleted_at>?", (char.id, scope, now - 900.0))
                if row:
                    hints.append("對方剛收回了一則訊息：你不知道也不要猜或引述內容，最多輕輕帶過（例如問一句剛剛怎麼了）。")
            except Exception:
                pass
        # 5) 自己的看法：不用什麼都附和（被敷衍的那輪不做）
        if not brushed:
            hints += await self._opinion_hints(char, uid, rel, appraisal, batch_text or "", mode, in_guild)
        return hints

    async def _apply_edits(self, batch) -> None:
        """批次裡的訊息若在等待期間被改過字，換成最新內容，避免回答過期版本。"""
        for m in batch:
            try:
                raw = await self._kv_get(f"msgedit:{m.discord_id}")
                if raw:
                    d = json.loads(raw)
                    if d.get("new"):
                        m.content = d["new"]
            except Exception:
                return

    # ------------------------------------------------------------------ 特殊日子
    async def _special_day_tick(self, char, uid: int, rel, activity, st: dict, local, lh: float, quiet,
                                make_sender) -> bool:
        ctx = self.ctx
        sd = getattr(ctx, "special_days", None)
        if sd is None or not self._flag("special_days_enabled"):
            return False
        try:
            items = await sd.due(char, uid, ctx.clock.now())
            if not items:
                return False
            from companion.state.calendar import should_greet_now
            in_quiet = in_quiet_hours(lh * 60.0, quiet[0], quiet[1])
            try:
                qe_h = int(str(quiet[1]).split(":")[0]) + int(str(quiet[1]).split(":")[1]) / 60.0
            except Exception:
                qe_h = 8.0
            tension = float(getattr(rel, "tension", 0.0) or 0.0)
            for item in sorted(items, key=lambda i: {"birthday": 0, "anniversary": 1}.get(i["kind"], 2)):
                if tension >= 0.6 and item["kind"] != "birthday":
                    continue      # 還在冷戰：只有生日才主動開口
                if not should_greet_now(item, local_hour=lh, quiet_end_h=qe_h, in_quiet=in_quiet,
                                        activity_name=activity.name, availability=activity.availability,
                                        stage=rel.stage, rng=ctx.rng):
                    continue
                if not hasattr(self, "_sd_items"):
                    self._sd_items = {}
                self._sd_items[(char.id, uid)] = item
                await self._decision(char, uid, "proactive_trigger", kind="special_day", item=item["key"])
                await self.proactive(char, uid, "special_day", make_sender(uid))
                return True
        except Exception:
            log.exception("special day tick failed")
        return False

    async def _shared_memories(self, char, uid: int) -> list[str]:
        """今天要送的是認識紀念日時，挑幾件聊過的事；其他日子或素材太少 → []。"""
        item = getattr(self, "_sd_items", {}).get((char.id, uid))
        if item is None or item.get("kind") != "anniversary":
            return []
        try:
            from companion.memory import milestones
            sd = self.ctx.special_days
            first = await sd.first_contact(char.id, uid)
            if not first:
                return []
            return await milestones.gather(self.ctx.db, char.id, uid, first=first, now=self.ctx.clock.now(),
                                           tz=await sd._user_tz(char, uid))
        except Exception:
            log.exception("shared memories lookup failed")
            return []

    # ------------------------------------------------------------------ 防重複
    async def _own_rows(self, char, scope: str, limit: int = 40) -> list[dict]:
        """角色自己最近在「這個對話」說過的話（舊→新）。"""
        if not self._flag("avoid_repeat"):
            return []
        try:
            rows = await self.ctx.db.fetchall(
                "SELECT content, created_at FROM messages WHERE character_id=? AND scope_key=? AND role='assistant' "
                "ORDER BY id DESC LIMIT ?", (char.id, scope, limit))
            return [dict(r) for r in reversed(list(rows))]
        except Exception:
            log.debug("own messages lookup failed", exc_info=True)
            return []

    def _repeat_hints(self, char, own: list[dict], state, events: list[str], *, batch_text: str = "",
                      names: tuple[str, ...] = ()) -> tuple[list[str], list[str], bool]:
        """→ (提示, 標記過「已說過」的今日事件, 是否有重複的習慣)。"""
        self.__dict__.setdefault("_turn_state", {})[char.get("id")] = (state, self.ctx.clock.now())   # 給 _slip_hints（不重抓狀態，避免動到 rng）
        if not own:
            return [], events, False
        from companion.behavior import repetition as rep
        now = self.ctx.clock.now()
        texts = [r["content"] or "" for r in own]
        cps = _sub(_sub(char, "speech_style"), "catchphrases", []) or []
        ignore = tuple(x for x in (*names, char.get("name", ""), *cps, *(batch_text or "").split("\n")) if x)
        hints: list[str] = []
        style = rep.style_hint(texts, ignore=ignore)
        if style:
            hints.append(style)
        try:
            from companion.state.engine import notable_states
            recent = [r["content"] or "" for r in own if now - float(r["created_at"] or 0) <= 4 * 3600]
            told = rep.told_states([d for d, _t in notable_states(state)], recent)
            if told:
                hints.append(f"你剛剛已經說過自己{'、'.join(told)}了，除非對方問起，這次別再提。")
        except Exception:
            log.debug("told states failed", exc_info=True)
        today = [r["content"] or "" for r in own if now - float(r["created_at"] or 0) <= 18 * 3600]
        return hints, rep.mark_told(list(events), today), bool(style)

    async def _recent_proactive_hint(self, char, uid: int, scope: str) -> str:
        """最近幾次主動開口說了什麼 → 提醒這次換話題。"""
        if not self._flag("avoid_repeat"):
            return ""
        try:
            now = self.ctx.clock.now()
            rows = await self.ctx.db.fetchall(
                "SELECT ts FROM decision_log WHERE character_id=? AND user_id=? AND decision LIKE 'proactive_sent%' "
                "AND ts>=? ORDER BY ts DESC LIMIT 4", (char.id, uid, now - 7 * 86400))
            seen = []
            for r in rows:
                m = await self.ctx.db.fetchone(
                    "SELECT content FROM messages WHERE character_id=? AND scope_key=? AND role='assistant' "
                    "AND created_at<=? AND created_at>=? ORDER BY id DESC LIMIT 1",
                    (char.id, scope, r["ts"], r["ts"] - 180))
                if m and m["content"]:
                    seen.append(m["content"].replace("\n", " ")[:30])
        except Exception:
            log.debug("recent proactive lookup failed", exc_info=True)
            return ""
        if not seen:
            return ""
        return "你最近主動找他時說過：「" + "」「".join(seen) + "」。這次換個話題或切入點。"

    async def _retry_if_repeat(self, char, uid: int, res, messages: list[dict], own: list[dict], *, purpose: str,
                               params: dict, reasoning, session_id: str, critical: bool = False):
        """回覆跟最近說過的幾乎一樣時，請模型換個說法（最多一次）；失敗就用原本的。"""
        from companion.behavior import repetition as rep
        texts = [r["content"] or "" for r in own[-24:]]
        if not texts or not rep.is_repeat(res.text or "", texts):
            return res
        msgs = [dict(m) for m in messages]
        said = rep.clean(res.text)[:60].replace("\n", " ")
        msgs[0]["content"] += f"\n【提醒】你原本想回「{said}」，但這句你最近已經說過了。換個內容或說法，不要解釋。"
        p = dict(params)
        p["frequency_penalty"] = min(2.0, float(p.get("frequency_penalty", 0.3)) + 0.4)
        try:
            new = await self.ctx.llm.chat(msgs, purpose=purpose, character_id=char.id, params=p,
                                          reasoning=reasoning, session_id=session_id, user_id=uid,
                                          critical=critical)   # 危機輪重生成也不能被降級成短回覆
        except Exception as e:  # noqa: BLE001  (含 BudgetExceeded)
            await self._decision(char, uid, "repeat_retry_failed", error=str(e)[:200])
            return res
        await self._decision(char, uid, "repeat_retry", used=bool((new.text or "").strip()))
        return new if (new.text or "").strip() else res

    async def _special_hint(self, char, uid: int, with_memories: bool = False) -> str:
        """proactive(kind='special_day') 的專屬提示；同時記住要標記送出的 key。"""
        item = getattr(self, "_sd_items", {}).get((char.id, uid))
        if item is None:
            sd = getattr(self.ctx, "special_days", None)
            items = await sd.due(char, uid, self.ctx.clock.now()) if sd is not None else []
            item = items[0] if items else None
            if item is not None:
                if not hasattr(self, "_sd_items"):
                    self._sd_items = {}
                self._sd_items[(char.id, uid)] = item
        if item is None:
            return ""
        t = item["text"]
        if item["kind"] == "birthday":
            return "今天是對方的生日，你想主動祝他生日快樂：要有你自己的風格，別太制式，簡短真誠就好。"
        if item["kind"] == "anniversary":
            if with_memories:
                return (f"今天{t}。你想傳一段話給他，聊聊這段時間你們一起聊過的事：從上面「你想起的事」裡挑兩三件最有感覺的，"
                        "用你自己的口吻串起來，要具體，像翻到舊照片那樣自然提起，最後說一句你現在的心情。"
                        "只能提上面真的有的事，不要編；不用每件都講、不要列點、不要像頒獎感言。")
            return f"今天是特別的日子：{t}。你想主動跟他提一下，自然、不肉麻。"
        return f"今天是{t}，你想主動跟對方說句應景的話或打個招呼，簡短自然。"

    async def _special_sent(self, char, uid: int) -> None:
        item = getattr(self, "_sd_items", {}).pop((char.id, uid), None)
        sd = getattr(self.ctx, "special_days", None)
        if item is not None and sd is not None:
            try:
                await sd.mark_sent(char, uid, item["key"])
            except Exception:
                log.exception("mark_sent failed")

    # ------------------------------------------------------------------ 刪除/改字
    def _purge_deleted(self) -> bool:
        return bool(_sub(_sub(self.cfg, "privacy"), "purge_deleted_messages", False))

    async def _find_user_msg(self, char, channel_id, discord_msg_id: int):
        # 群組裡沒 @ 角色、或超過回覆額度的發言存成 role='other'：收回/改字一樣要找得到，不然原文會留在資料庫裡
        return await self.ctx.db.fetchone(
            "SELECT * FROM messages WHERE character_id=? AND discord_msg_id=? AND role IN ('user','other') "
            "ORDER BY id DESC LIMIT 1", (char.id, int(discord_msg_id)))

    async def _drop_overlooked(self, char, scope: str | None, discord_msg_id: int, author_id: int) -> None:
        """收回的訊息若正好在漏看清單（kv 裡存了原文）裡，也一併拿掉；只動這一則，同清單別人的訊息不動。"""
        if not scope:
            return
        key = f"overlook:{char.id}:{scope}"
        try:
            items = json.loads(await self._kv_get(key) or "[]")
            if not isinstance(items, list):
                return
            keep = [i for i in items if not (isinstance(i, dict) and str(i.get("id")) == str(discord_msg_id)
                                             and str(i.get("uid")) == str(author_id))]
            if len(keep) == len(items):
                return
            if keep:
                await self._kv_set(key, json.dumps(keep, ensure_ascii=False))
            else:
                await self._kv_del(key)
        except Exception:
            log.debug("drop overlooked failed", exc_info=True)

    async def handle_deleted(self, char, channel_id, discord_msg_id: int, sender) -> str:
        """使用者收回了一則已被記錄的訊息。回傳結果標籤（測試/除錯用）。"""
        ctx = self.ctx
        row = await self._find_user_msg(char, channel_id, discord_msg_id)
        if not row:
            return "unknown"
        if row.get("deleted_at"):
            return "dup"
        if not ctx.access.user_allowed(row["author_id"], row.get("guild_id")):
            return "ignored"
        now = ctx.clock.now()
        content = row.get("content") or ""
        sensitive = bool(SENSITIVE_RE.search(content))
        # 限定同一個作者、同一個 discord_msg_id，user/other 兩種都清（同一則可能被記了不只一列）
        where = ("character_id=? AND discord_msg_id=? AND author_id=? AND role IN ('user','other') "
                 "AND deleted_at IS NULL")
        wp = (char.id, int(discord_msg_id), row["author_id"])
        if self._purge_deleted():
            await ctx.db.execute(
                f"UPDATE messages SET deleted_at=?, content=?, extracted=1 WHERE {where}",
                (now, DELETED_PLACEHOLDER) + wp)
        else:
            await ctx.db.execute(f"UPDATE messages SET deleted_at=? WHERE {where}", (now,) + wp)
        # 收回的訊息不該之後才被「發現」拿出來講
        await self._drop_overlooked(char, row.get("scope_key"), discord_msg_id, row["author_id"])
        await self._decision(char, row["author_id"], "msg_deleted", discord_msg_id=discord_msg_id,
                             purged=self._purge_deleted())
        msg = SimpleNamespace(author_id=row["author_id"], channel_id=row["channel_id"], guild_id=row["guild_id"],
                              discord_id=discord_msg_id, created_at=row["created_at"])
        return await self.maybe_notice(char, "delete", msg, sender, sensitive=sensitive)

    async def handle_edited(self, char, channel_id, discord_msg_id: int, new_content: str, sender) -> str:
        ctx = self.ctx
        new_content = new_content or ""
        row = await self._find_user_msg(char, channel_id, discord_msg_id)
        if not row:
            # 還沒進 messages（可能還在 debounce/晚回佇列）：記下最新版，pipeline 開始處理時會套用
            await self._kv_set(f"msgedit:{discord_msg_id}", json.dumps({"new": new_content, "ts": ctx.clock.now()}))
            return "pending_stored"
        if row.get("deleted_at"):
            return "deleted"
        if not ctx.access.user_allowed(row["author_id"], row.get("guild_id")):
            return "ignored"
        old = row.get("content") or ""
        if old.strip() == new_content.strip():
            return "same"
        now = ctx.clock.now()
        await ctx.db.execute("UPDATE messages SET content=? WHERE id=?", (new_content, row["id"]))
        await self._kv_set(f"msgedit:{discord_msg_id}", json.dumps({"new": new_content, "ts": now}))
        age = now - float(row["created_at"])
        if age > EDIT_WINDOW_S or not edit_is_meaningful(old, new_content):
            await self._decision(char, row["author_id"], "msg_edited", meaningful=False, age=round(age))
            return "edited_minor"
        uid = row["author_id"]
        await self._kv_set(f"edithint:{char.id}:{uid}", json.dumps({"new": new_content, "ts": now}))
        await self._decision(char, uid, "msg_edited", meaningful=True, age=round(age))
        replied = await ctx.db.fetchone(
            "SELECT 1 AS x FROM messages WHERE character_id=? AND scope_key=? AND role='assistant' AND id>?",
            (char.id, row["scope_key"], row["id"]))
        if not replied:
            return "edited_meaningful"       # 還沒回：下一輪 prompt 會帶最新版
        msg = SimpleNamespace(author_id=uid, channel_id=row["channel_id"], guild_id=row["guild_id"],
                              discord_id=discord_msg_id, created_at=row["created_at"])
        r = await self.maybe_notice(char, "edit", msg, sender, sensitive=bool(SENSITIVE_RE.search(old + new_content)))
        return "edited_noticed" if r == "noticed" else "edited_meaningful"

    async def _notice_blocked(self, char) -> str:
        """角色現在不方便評論（睡覺/工作/上課/很忙）或剛評論過。回傳原因字串，空 = 可以。"""
        ctx = self.ctx
        act = await ctx.sched.current_activity(char)
        if act.name in ("sleep", "work", "class") or act.availability < 0.5:
            return "unavailable"
        cd = float(self._b("notice_cooldown_min", 30)) * 60.0
        last = await ctx.db.fetchone(
            "SELECT ts FROM decision_log WHERE character_id=? AND decision='notice' ORDER BY id DESC LIMIT 1",
            (char.id,))
        if last and ctx.clock.now() - float(last["ts"]) < cd:
            return "cooldown"
        return ""

    async def maybe_notice(self, char, kind: str, msg, sender, *, sensitive: bool = False) -> str:
        """機率閘門 + 1~3 分鐘延遲後呼叫 notice。回傳：noticed/skipped 或略過原因。"""
        ctx = self.ctx
        rate = float(self._b("notice_delete_rate" if kind == "delete" else "notice_edit_rate",
                             0.25 if kind == "delete" else 0.2))
        if rate <= 0:
            return "disabled"
        if msg.guild_id is not None:
            return "guild"            # 只在私訊裡評論
        if sensitive:
            return "sensitive"
        if ctx.clock.now() - float(msg.created_at) > NOTICE_WINDOW_S:
            return "old"
        why = await self._notice_blocked(char)
        if why:
            return why
        rel = await ctx.rel.get(char.id, msg.author_id)
        temp = _sub(char, "temperament")
        cur = float(_sub(temp, "curiosity", 0.5) or 0.5)
        p = max(0.0, min(0.9, rate * (0.7 + 0.6 * min(1.0, rel.affection / 100.0)) * (0.75 + 0.5 * cur)))
        if ctx.rng.random() >= p:
            return "gate"
        await ctx.clock.sleep(ctx.rng.uniform(60.0, 180.0))
        if sender.interrupted():
            return "interrupted"
        if await self._notice_blocked(char):      # 這 1~3 分鐘內狀態可能變了
            return "unavailable"
        return "noticed" if await self.notice(char, kind, msg, sender) else "skipped"

    async def notice(self, char, kind: str, msg, sender) -> bool:
        """用角色自己的 notice_phrases（零成本）；沒有才用主模型短提示。不引述被刪的內容。"""
        ctx = self.ctx
        if msg.guild_id is not None:
            return False
        phrases = _sub(_sub(char, "notice_phrases"), kind, None) or []
        if isinstance(phrases, str):
            phrases = [phrases]
        text = ""
        if phrases:
            text = str(ctx.rng.choice(list(phrases)))
        else:
            hint = ("對方剛剛傳了一則訊息又收回了。你只知道他收回了，不知道內容，也不要猜或引述內容。"
                    "用一句很短、自然、帶點好奇或調侃的話說你注意到了（15 字內）。" if kind == "delete" else
                    "對方剛剛把他傳的字改掉了。用一句很短、自然的話說你注意到他改字了（15 字內），不要引述內容。")
            try:
                res = await ctx.llm.chat(
                    [{"role": "system", "content": f"你是「{char.get('name', '')}」，說自然的台灣口語。{hint}"},
                     {"role": "user", "content": "（你剛注意到了）"}],
                    purpose="notice", character_id=char.id, params={"temperature": 0.9, "max_tokens": 40})
                text = (res.text or "").strip().splitlines()[0][:40] if (res.text or "").strip() else ""
            except Exception:
                log.debug("notice llm failed", exc_info=True)
        if not text:
            return False
        if sender.interrupted():
            return False
        mid = await sender.send(text)
        _store = importlib.import_module("companion.memory.store")
        scope = f"dm:{msg.author_id}"
        await _store.log_message(ctx.db, ctx.clock, character_id=char.id, guild_id=None,
                                 channel_id=msg.channel_id, author_id=0, role="assistant", content=text,
                                 discord_msg_id=mid, scope_key=scope)
        await self._decision(char, msg.author_id, "notice", kind=kind, text=text)
        return True
