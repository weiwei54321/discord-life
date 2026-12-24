"""提醒：聽懂「明天三點提醒我繳費」→ 記下來 → 到時間用自己的口氣叫人。

跟 human.py 一樣以 mixin 形式給 Pipeline 用，分兩半：
- 收（take_reminders）：每則訊息先過便宜的規則，真的像在講提醒才多花一次小呼叫。結果先存在 kv「remnote:」，
  等角色真正開口時才變成提示詞，所以睡著、晚回、被打斷都不會漏；記好的當下就在訊息上加 ⏰。
- 送（deliver_reminder，由 runtime.reminder_loop 呼叫）：提前一點想好台詞，時間到就送。
  模型不能用（故障、預算用完）時改用固定句型：語氣可以差一點，提醒一定要到。
時間換算與儲存在 companion/reminders.py。
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime
from zoneinfo import ZoneInfo

from companion import reminders as R
from companion.behavior.postprocess import postprocess
from companion.prompt.builder import build_chat_messages
from companion.types import Obj

log = logging.getLogger(__name__)

DEFAULTS = {"enabled": True, "max_per_user": 20, "ack_emoji": "⏰", "cancel_emoji": "🔕", "default_time": "10:00",
            "late_max_hours": 72, "max_days_ahead": 400}
LEAD_S = 20.0               # 提前這麼久開始想台詞，才來得及準時送出
LLM_TIMEOUT_S = 25.0        # 想太久就改用固定句型
UNDERSTAND_TIMEOUT_S = 20.0 # 看太久就改用規則：「五分鐘後叫我」等不起
RECENT_S = 1800.0           # 剛設好/剛提醒過的這段時間內，「改四點」「再十分鐘」也聽得懂
NOTE_TTL_S = 86400.0
REPEAT_LATE_S = 7200.0      # 重複提醒晚超過這麼久就跳過這次（下午才叫起床沒有意義）
RETRY_S = (60.0, 120.0, 300.0, 600.0, 1200.0)
NEAR_S = 1200.0

_TELL_LATER = ("created", "changed", "cancelled", "missed")     # 還沒跟對方講之前，不能被後來的結果蓋掉
_ACTIONS = ("create", "change", "cancel")
_REPEATS = ("none", "daily", "weekdays", "weekends", "weekly", "monthly", "yearly", "interval")

SCHEMA = {
    "type": "object",
    "properties": {
        "items": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": list(_ACTIONS)},
                "id": {"type": "integer"},
                "text": {"type": "string"},
                "when": {"type": "string"},
                "when_iso": {"type": "string"},
                "repeat": {"type": "string", "enum": list(_REPEATS)},
            },
            "required": ["action", "id", "text", "when", "when_iso", "repeat"],
            "additionalProperties": False}},
        "asks_list": {"type": "boolean"},
    },
    "required": ["items", "asks_list"],
    "additionalProperties": False,
}

SYSTEM = """你負責看懂對方是不是在請「{name}」到了某個時間提醒他、叫他，或是在更改、取消之前交代的提醒。只輸出 JSON，不要多餘文字。
現在是 {now}（24 小時制，對方當地時間）。

- 只有對方請「{name}」在之後的某個時間提醒/叫/通知他才算。這些都不算，items 給空陣列：別人會提醒他、他去提醒別人、在講過去的事、謝謝你提醒、只是說自己幾點要做什麼、對已經記好的提醒再叮嚀一次。
- action：create = 新的提醒；change = 改「目前記著的提醒」的時間或內容；cancel = 取消目前記著的提醒（全部取消就每個編號各一筆）。剛剛才提醒過、對方說「等等再叫我」「再十分鐘」是 create，text 沿用那件事。
- id：change / cancel 填列表裡的編號；create 填 0。
- text：要提醒的事，用對方的話簡短寫，例如「繳費」「帶健保卡去看牙醫」。不寫時間，不寫「提醒我」。對方沒說是什麼事就給空字串，不要自己編。
- when：對方說的時間，照他的說法寫。要靠前文才完整就補齊，例如前面說明天、這句只說三點，就寫「明天三點」。完全沒提到時間就給空字串，絕對不要自己猜。
- when_iso：你換算出的當地時間，格式 YYYY-MM-DDTHH:MM。沒提到時間或不確定就給空字串。沒說上午下午時選最合理的（起床是早上，繳費、開會是白天）。
- repeat：none 只有一次；daily 每天；weekdays 平日；weekends 週末；weekly 每週；monthly 每月；yearly 每年；interval 每幾分鐘或每幾小時。
- asks_list：對方在問你記得要提醒他什麼、有哪些提醒，就是 true，否則 false。
- 一則訊息可以有好幾件事，最多 5 筆。"""


def _sub(o, key, default=None):
    if o is None:
        return default
    try:
        return o.get(key, default)
    except Exception:
        return default


def _span(seconds: float) -> str:
    if 0 < seconds < 55:
        return f"{max(1, round(seconds))} 秒"
    m = max(1, round(seconds / 60.0))
    if m < 90:
        return f"{m} 分鐘"
    h = seconds / 3600.0
    return f"{h:.0f} 小時" if h < 36 else f"{h / 24:.0f} 天"


class _Counted:
    """包住 sender，數真的送出去幾則：訊息送到之後才出錯（改錯字失敗、資料庫寫不進去）不能當成沒送到。"""

    def __init__(self, sender):
        self._sender, self.n = sender, 0

    def __getattr__(self, name):
        return getattr(self._sender, name)

    async def send(self, text: str, **kw):
        mid = await self._sender.send(text, **kw)
        self.n += 1
        return mid


class RemindMixin:
    # ------------------------------------------------------------------ 小工具
    def _rem(self, key: str):
        return _sub(_sub(self.cfg, "reminders"), key, DEFAULTS[key])

    def _book(self) -> R.ReminderBook:
        return R.ReminderBook(self.ctx.db, self.ctx.clock)

    def _zone(self, name: str, char: Obj) -> tuple[str, ZoneInfo]:
        for n in (name, self._tz(char), "Asia/Taipei"):
            try:
                if n:
                    return n, ZoneInfo(n)
            except Exception:
                continue
        return "UTC", ZoneInfo("UTC")

    def _default_hm(self) -> tuple[int, int]:
        try:
            h, m = str(self._rem("default_time")).split(":")
            return int(h) % 24, int(m) % 60
        except (TypeError, ValueError):
            return 10, 0

    @staticmethod
    def _rem_key(kind: str, char: Obj, uid: int, channel_id: int) -> str:
        return f"{kind}:{char.id}:{uid}:{channel_id}"

    async def _rem_state(self, key: str, ttl: float) -> dict | None:
        try:
            raw = await self._kv_get(key)
            d = json.loads(raw) if raw else None
        except Exception:
            log.debug("reminder state unavailable", exc_info=True)
            return None
        if not isinstance(d, dict) or self.ctx.clock.now() - float(d.get("ts") or 0) > ttl:
            return None
        return d

    # ------------------------------------------------------------------ 收：聽懂並記下來
    async def take_reminders(self, char: Obj, batch, sender) -> bool:
        """把這批訊息裡的提醒先記下來。有動到提醒（記下、更改、取消、需要問清楚…）回 True；出錯不影響正常回覆。
        bot 收到訊息就先呼叫，不跟回覆一起排隊：角色在忙時，上一則可能要等很久才回，「十分鐘後叫我」等不起。
        respond() 也會呼叫（終端機模式用），同一批只處理一次。"""
        if not batch or batch[-1].reminders_taken:
            return False
        batch[-1].reminders_taken = True
        try:
            if not self._rem("enabled"):       # 關掉了：角色要老實說做不到，不能答應了又沒動作
                said = self._reminder_said(batch)
                if R.strong_trigger(said) and R.looks_like_request(said):
                    await self._reminder_note(char, batch[-1].author_id, batch[-1].channel_id, [{"op": "off"}])
                return False
            return await self._take_reminders(char, batch, sender)
        except Exception:
            log.exception("reminder intake failed")
            return False

    @staticmethod
    def _reminder_said(batch) -> str:
        said = "\n".join(m.content or "" for m in batch).strip()
        return said if len(said) <= 600 else f"{said[:300]}\n…\n{said[-300:]}"    # 請求常在長文的最後一句

    async def _take_reminders(self, char, batch, sender) -> bool:
        ctx, last = self.ctx, batch[-1]
        uid, said = last.author_id, self._reminder_said(batch)
        settings = await self._user_settings(uid)
        tz_name, tz = self._zone(settings.get("timezone") or "", char)
        now = datetime.fromtimestamp(ctx.clock.now(), tz)
        strong, weak = R.strong_trigger(said), R.weak_trigger(said)
        timed = R.parse_when(said, now).found
        if not said or not (strong or weak or timed or R.change_words(said)):
            return False
        ask_key = self._rem_key("remask", char, uid, last.channel_id)
        ask = await self._rem_state(ask_key, RECENT_S)
        book, gid = self._book(), last.guild_id
        active = await book.active(char.id, uid, guild_id=gid)
        sent = await book.recent_sent(char.id, uid, RECENT_S, guild_id=gid)
        if not strong and not (weak and timed):
            since = ctx.clock.now() - RECENT_S
            fresh = [r for r in active if float(r["p"].get("touched_at") or r["p"].get("created_at") or 0) >= since]
            if not (ask or fresh or sent):
                return False                       # 平常的「改天」「三點」跟提醒無關，不花錢

        rel = await ctx.rel.get(char.id, uid)
        user_name = settings.get("call_me") or rel.nickname or last.author_name
        history = await self._load_history(char, f"dm:{uid}" if gid is None else f"ch:{last.channel_id}", batch,
                                           user_name, gid is not None)
        items, asks_list = await self._reminder_understand(char, said, history, now, active, sent, ask, user_name)
        single = len(items) == 1
        context = "\n".join(str(h.get("content") or "") for h in history[-6:])
        who = {"char": char, "uid": uid, "last": last, "now": now, "tz": tz, "tz_name": tz_name, "name": user_name,
               "said": said if single else "", "context": context, "active": active, "sent": sent, "ask": ask,
               "ask_key": ask_key, "book": book}
        notes: list[dict] = []
        for it in items[:5]:
            fn = {"create": self._reminder_create, "change": self._reminder_change,
                  "cancel": self._reminder_cancel}[it["action"]]
            n = await fn(who, it)
            if n:
                notes.append(n)
        if asks_list and not notes:
            notes.append({"op": "list"})
        if not notes:
            return False
        await self._reminder_note(char, uid, last.channel_id, notes)
        await self._decision(char, uid, "reminder", ops=[{k: n[k] for k in ("op", "id") if k in n} for n in notes])
        ops = {n["op"] for n in notes}
        emoji = (self._rem("ack_emoji") if ops & {"created", "changed", "dup"}
                 else self._rem("cancel_emoji") if "cancelled" in ops else "")
        if emoji:                                  # 這個表情只在真的記好之後才出現
            try:
                await sender.react(last.discord_id, str(emoji))
            except Exception:
                log.debug("reminder ack reaction failed", exc_info=True)
        return True

    async def _reminder_understand(self, char, said, history, now, active, sent, ask, user_name) -> tuple[list[dict], bool]:
        """交給模型判斷「要做什麼、是什麼事」；模型不能用時退回規則，只處理最明確的說法。"""
        def line(r):
            t = datetime.fromtimestamp(float(r["due_at"]), now.tzinfo)
            return f"#{r['id']} {R.when_label(t, now, r['repeat'])}「{r['text'] or '叫他一聲'}」"
        parts = ["【目前記著的提醒】\n" + ("\n".join(line(r) for r in active) or "（沒有）")]
        if sent:
            parts.append("【剛剛提醒過】\n" + "\n".join(
                f"{_span(self.ctx.clock.now() - float(r['p']['sent_at']))}前「{r['text'] or '叫他一聲'}」" for r in sent[:3]))
        if ask:
            parts.append(f"【你剛剛在問對方】要提醒「{ask.get('text') or '（沒說是什麼事）'}」，在等他說時間")
        parts.append("【最近對話】\n" + ("\n".join(
            f"{h.get('name') or h.get('role')}：{str(h.get('content') or '')[:120]}" for h in history[-6:]) or "（無）"))
        parts.append(f"【{user_name}的最新訊息】\n{said}")
        wd = "一二三四五六日"[now.weekday()]
        messages = [{"role": "system", "content": SYSTEM.format(
            name=char.get("name", "角色"), now=f"{now:%Y-%m-%d}（週{wd}）{now:%H:%M}")},
            {"role": "user", "content": "\n\n".join(parts)}]
        try:
            from companion.llm_params import reasoning_for
            data = await asyncio.wait_for(self.ctx.llm.chat_json(
                messages, SCHEMA, purpose="reminder", character_id=char.id,
                params={"temperature": 0.0, "max_tokens": 600}, reasoning=reasoning_for(self.cfg, "utility")),
                UNDERSTAND_TIMEOUT_S)
            raw = data.get("items")
            if isinstance(raw, list):
                return [self._clean_item(x, said) for x in raw if isinstance(x, dict) and x.get("action") in _ACTIONS], \
                    data.get("asks_list") is True
            log.warning("reminder parse: unexpected answer; using rules")
        except Exception as e:  # noqa: BLE001  （含 BudgetExceeded：預算用完也要記得住提醒）
            log.warning("reminder parse failed (%s); using rules", str(e)[:120] or type(e).__name__)
        return self._reminder_rules(char, said, now, active, sent, ask), False

    @staticmethod
    def _clean_item(x: dict, said: str = "") -> dict:
        try:
            rid = int(x.get("id") or 0)
        except (TypeError, ValueError):
            rid = 0
        rep = x.get("repeat")
        text = R.clean_text(str(x.get("text") or ""))
        # 模型偶爾把「提醒我」也抄進來。「叫我媽起床」「叫他起床」是要提醒的事本身，不能刪
        m = re.match(r"(?:記得)?(?:提醒我|叫我(?![媽爸哥姊姐弟妹爺奶公婆老兒女男朋同室家們])|(?:提醒|叫)[他她])(?:要|去)?", text)
        if m and (m.group()[-1] not in "他她" or m.group() not in said):
            text = text[m.end():]
        return {"action": x["action"], "id": rid, "text": text.strip(),
                "when": str(x.get("when") or "")[:80], "when_iso": str(x.get("when_iso") or "")[:30],
                "repeat": rep if rep in _REPEATS else "none"}

    def _reminder_rules(self, char, said, now, active, sent, ask) -> list[dict]:
        """不用模型的版本：寧可漏掉，也不要亂記。漏掉時沒有 ⏰，對方看得出來。"""
        base = {"id": 0, "when": said, "when_iso": "", "repeat": "none"}
        if R.CANCEL.search(R.norm(said)):
            return [{**base, "action": "cancel", "id": active[0]["id"], "text": ""}] if len(active) == 1 else []
        w = R.parse_when(said, now)
        names = [char.get("name", ""), *(char.get("aliases", []) or [])]
        text = R.strip_request(said, w.spans, names)
        if R.looks_like_request(said):
            if not text and sent:                  # 「再十分鐘叫我」：沿用剛剛那件事
                text = sent[0]["text"]
            return [{**base, "action": "create", "text": text}]
        if ask and w.at is not None and len(said) <= 20:
            return [{**base, "action": "create", "text": str(ask.get("text") or "")}]
        return []

    # ---- 三種動作。回傳要告訴角色的「結果」；真正的時間、內容以資料庫為準
    async def _reminder_create(self, who: dict, it: dict) -> dict | None:
        book, now, active = who["book"], who["now"], who["active"]
        text = it["text"]
        w = R.settle(it["when"], it["when_iso"], it["repeat"], said=who["said"], context=who["context"], now=now,
                     cue=f"{text} {it['when']}", default_hm=self._default_hm())
        if w.unsupported or (it["repeat"] == "interval" and not w.repeat):
            return {"op": "interval", "text": text}
        if w.past:
            return {"op": "past", "text": text, "when": R.when_label(w.at, now) if w.at else ""}
        if w.at is None:
            known = [r for r in active if R.same_thing(r["text"], text)] if text else active[-1:]
            if known and not w.found:              # 只是再叮嚀一次已經記好的事
                return {"op": "dup", "id": known[0]["id"]}
            await self._kv_set(who["ask_key"], json.dumps({"ts": self.ctx.clock.now(), "text": text}, ensure_ascii=False))
            return {"op": "need_time", "text": text, "repeat": w.repeat}
        at = max(w.at.timestamp(), self.ctx.clock.now() + 2.0)
        if at - self.ctx.clock.now() > float(self._rem("max_days_ahead")) * 86400.0:
            return {"op": "far", "text": text}
        for r in active:
            if R.same_thing(r["text"], text) and r["repeat"] == w.repeat and abs(float(r["due_at"]) - at) < 60:
                return {"op": "dup", "id": r["id"]}
        if len(active) >= int(self._rem("max_per_user")):
            return {"op": "full", "text": text}
        last = who["last"]
        rid = await book.add(char_id=who["char"].id, user_id=who["uid"], channel_id=last.channel_id,
                             guild_id=last.guild_id, text=text, at=at, repeat=w.repeat, tz=who["tz_name"],
                             src_msg=last.discord_id, name=who["name"])
        active.append(await book.get(rid))
        await self._kv_del(who["ask_key"])
        return {"op": "created", "id": rid, "relative": w.relative and not w.vague, "guessed": w.vague,
                "after_midnight": w.after_midnight}

    def _reminder_pick(self, who: dict, rid: int) -> dict | None:
        """模型給的編號不在名單上時，只有唯一一筆才敢猜。"""
        hit = [r for r in who["active"] if r["id"] == rid]
        return hit[0] if hit else who["active"][0] if len(who["active"]) == 1 else None

    async def _reminder_change(self, who: dict, it: dict) -> dict | None:
        now, r = who["now"], self._reminder_pick(who, it["id"])
        if r is None:
            if not who["active"] and who["sent"]:  # 已經提醒過了才說要改時間 → 重新記一次
                return await self._reminder_create(who, {**it, "text": it["text"] or who["sent"][0]["text"]})
            return {"op": "which"} if who["active"] else {"op": "none"}
        base = datetime.fromtimestamp(float(r["due_at"]), who["tz"])
        text = it["text"] if it["text"] and not R.same_thing(it["text"], r["text"]) else r["text"]
        w = R.settle(it["when"], it["when_iso"], it["repeat"], said=who["said"], context=who["context"], now=now,
                     base=base, cue=f"{text} {it['when']}", default_hm=self._default_hm())
        if w.unsupported or (it["repeat"] == "interval" and not w.repeat):
            return {"op": "interval", "text": text}
        if w.past:
            return {"op": "past", "text": text, "when": R.when_label(w.at, now) if w.at else ""}
        if w.at is None and text == r["text"]:
            return {"op": "need_change", "id": r["id"]}
        at = max(w.at.timestamp(), self.ctx.clock.now() + 2.0) if w.at is not None else float(r["due_at"])
        await who["book"].save(r, at=at, text=text, repeat=w.repeat or r["repeat"], orig_due=at, attempts=0,
                               touched_at=self.ctx.clock.now())
        return {"op": "changed", "id": r["id"], "guessed": w.vague and w.at is not None}

    async def _reminder_cancel(self, who: dict, it: dict) -> dict | None:
        r = self._reminder_pick(who, it["id"])
        if r is None:
            return {"op": "which"} if who["active"] else {"op": "none"}
        await who["book"].cancel(who["char"].id, who["uid"], r["id"])
        who["active"].remove(r)
        t = datetime.fromtimestamp(float(r["due_at"]), who["tz"])
        return {"op": "cancelled", "text": r["text"], "when": R.when_label(t, who["now"], r["repeat"])}

    # ------------------------------------------------------------------ 結果 → 回覆時的提示
    async def _reminder_note(self, char, uid, channel_id, notes: list[dict]) -> None:
        key = self._rem_key("remnote", char, uid, channel_id)
        old = await self._rem_state(key, NOTE_TTL_S)
        now = self.ctx.clock.now()
        keep = [n for n in (old or {}).get("notes", []) if n.get("op") in _TELL_LATER]
        untold = {n.get("id") for n in keep if n["op"] in ("created", "changed")}
        new = [{**n, "t": now} for n in notes if not (n["op"] == "dup" and n["id"] in untold)]
        await self._kv_set(key, json.dumps({"ts": now, "notes": (keep + new)[-8:]}, ensure_ascii=False))

    async def _reminder_waiting(self, char, uid, channel_id) -> bool:
        """有沒有還沒跟對方講的提醒結果。"""
        return bool(await self._rem_state(self._rem_key("remnote", char, uid, channel_id), NOTE_TTL_S))

    async def _reminder_hints(self, char, uid: int, last, settings: dict) -> tuple[list[str], dict]:
        """(提示, meta)。meta：times = 回覆裡一定要講到的時間；many = 需要多講幾句。"""
        d = await self._rem_state(self._rem_key("remnote", char, uid, last.channel_id), NOTE_TTL_S)
        if not d:
            return [], {}
        book = self._book()
        _n, tz = self._zone(settings.get("timezone") or "", char)
        now = datetime.fromtimestamp(self.ctx.clock.now(), tz)
        hints: list[str] = []
        meta: dict = {"times": [], "many": False, "ts": float(d["ts"])}
        shown: set[int] = set()
        for n in reversed(d["notes"]):             # 同一筆後來又改過，只講最後的結果
            op, text = n.get("op"), n.get("text") or ""
            thing = f"「{text}」" if text else "他（沒說是什麼事）"
            if op in ("created", "changed", "dup"):
                r = await book.get(n["id"])
                if r is None or r["id"] in shown or r["status"] == "cancelled":
                    continue
                shown.add(r["id"])
                hints.insert(0, self._reminder_set_hint(char, op, n, r, now, tz, meta))
            elif op == "missed":
                hints.insert(0, f"你答應過{n.get('when')}要提醒{thing}，但那時候訊息一直傳不出去，沒有提醒到：主動跟他說聲抱歉，"
                                "關心一下事情有沒有耽誤到。")
            elif op == "cancelled":
                hints.insert(0, f"對方說不用提醒「{text or '那件事'}」了（原本是{n.get('when')}），你已經取消了，簡單應一聲就好。")
            elif op == "need_time":
                every = f"（{R.repeat_label(n['repeat'])}）" if n.get("repeat") else ""
                hints.insert(0, f"對方想要你提醒{thing}{every}，但沒說清楚什麼時候。你還沒有記下來：自然地問他哪一天、幾點，不要先答應。")
            elif op == "need_change":
                hints.insert(0, "對方想改提醒的時間，但沒說要改到什麼時候：自然地問他要改幾點。")
            elif op == "past":
                hints.insert(0, f"對方要你{n.get('when')}提醒{thing}，可是那個時間已經過了，你還沒有記下來：告訴他，問要改成什麼時候。")
            elif op == "far":
                hints.insert(0, f"對方要你提醒{thing}，但時間太久以後了，你沒把握記到那時候：老實說，請他近一點再跟你講。")
            elif op == "full":
                hints.insert(0, f"對方要你提醒{thing}，但你已經幫他記了太多件，這件沒有記下來：老實說記不住了，請他先取消幾件。")
            elif op == "interval":
                hints.insert(0, f"對方要你每隔一段時間就提醒{thing}，這種你做不到，也沒有記下來。你可以做到的是每天、每週或每月的固定時間："
                                "老實說，問他要不要改成固定幾點。")
            elif op == "off":
                hints.insert(0, "對方要你到時候提醒他，但你現在沒辦法幫忙記時間：老實說，請他自己設個鬧鐘。")
            elif op == "none":
                hints.insert(0, "對方在講要改或取消提醒，但你手上沒有幫他記任何提醒：老實說沒有，問他是哪一件。")
            elif op in ("which", "list"):
                rows = await book.active(char.id, uid, guild_id=last.guild_id)
                if not rows:
                    hints.insert(0, "對方在問提醒的事，你現在沒有幫他記著任何要提醒的事，照實說就好。")
                    continue
                names = "；".join(f"{self._reminder_when(r, now, tz)}「{r['text'] or '叫他一聲'}」" for r in rows[:8])
                more = f"；還有 {len(rows) - 8} 件" if len(rows) > 8 else ""
                ask = "對方要改或取消提醒，但你不確定是哪一件，問清楚。" if op == "which" else "對方在問你幫他記了哪些提醒，自然地告訴他。"
                hints.insert(0, f"{ask}你目前幫他記著：{names}{more}。")
                meta["many"] = len(rows) >= 3
        if hints:
            hints.append("講提醒的事時，用平常說話的方式，不要說「設定」「系統」「功能」「記錄」這類字眼。")
        return hints, meta

    @staticmethod
    def _reminder_when(r: dict, now: datetime, tz) -> str:
        return R.when_label(datetime.fromtimestamp(float(r["due_at"]), tz), now, r["repeat"])

    def _reminder_set_hint(self, char, op: str, n: dict, r: dict, now: datetime, tz, meta: dict) -> str:
        t = datetime.fromtimestamp(float(r["due_at"]), tz)
        thing = f"提醒他「{r['text']}」" if r["text"] else "叫他一聲"
        if r["status"] != "pending":
            return f"對方之前請你{thing}，那個時間已經到了，你也已經提醒過他了，不用再答應一次。"
        label = R.when_label(t, now, r["repeat"])
        left = (t - now).total_seconds()
        if n.get("relative") and left < 6 * 3600:
            label = f"{_span(left)}後（{R.clock_label(t)}）"
        else:
            meta["times"].append((t.timestamp(), label, r["text"], str(tz)))
            _n, here = self._zone("", char)
            if datetime.fromtimestamp(t.timestamp(), here).utcoffset() != t.utcoffset():
                label += "（他那邊的當地時間）"
        s = {"created": f"對方請你{label}{thing}，你已經答應並記好了，到時候會傳訊息給他。",
             "changed": f"對方要改提醒，你已經改好了：{label}{thing}。",
             "dup": f"對方又提了一次，你本來就記著：{label}{thing}。"}[op]
        s += "自然地回他，一定要把時間講出來，讓他確認你沒聽錯。"
        if n.get("guessed"):
            s += "他沒說確切幾點，這是你自己抓的時間，問他可不可以。"
        if n.get("after_midnight") and now.hour < 6 and t.date() == now.date():
            s += "現在是半夜，他說的「明天」你理解成天亮以後，也就是今天，要講清楚是今天。"
        return s

    @staticmethod
    def _reminder_confirm(bubbles: list[str], meta: dict) -> list[str]:
        """角色答應了卻沒講時間：補一句。時間聽錯是提醒最常見的失敗，要讓對方有機會發現。"""
        said = "\n".join(bubbles)
        out = list(bubbles)
        for ts, label, text, tz in meta.get("times", []):
            if not R.mentions_time(said, datetime.fromtimestamp(ts, ZoneInfo(tz))):
                out.append(re.sub(r"（.*?）", "", label) + (f"提醒你{R.to_you(text)}" if text else "叫你"))
        return out

    async def _reminder_context(self, char, uid: int, last, settings: dict, text: str) -> list[str]:
        """對方在聊跟提醒或時間有關的事時，讓角色知道手上記著什麼，免得又問一次、或以為沒記。"""
        try:
            _n, tz = self._zone(settings.get("timezone") or "", char)
            now = datetime.fromtimestamp(self.ctx.clock.now(), tz)
            if not (R.strong_trigger(text) or R.weak_trigger(text) or R.parse_when(text, now).found):
                return []
            rows = await self._book().active(char.id, uid, guild_id=last.guild_id)
        except Exception:
            log.debug("reminder context unavailable", exc_info=True)
            return []
        if not rows:
            return []
        names = "；".join(f"{self._reminder_when(r, now, tz)}「{r['text'] or '叫他一聲'}」" for r in rows[:5])
        return [f"你已經答應幫他記著：{names}。到時候會提醒他，不用再問他時間；他沒提到就不用特別講。"]

    async def _reminder_clear(self, char, uid, channel_id, meta: dict) -> None:
        """已經跟對方講過的結果刪掉；生成期間又多出來的留到下一次。"""
        key = self._rem_key("remnote", char, uid, channel_id)
        try:
            d = await self._rem_state(key, NOTE_TTL_S)
            newer = [n for n in (d or {}).get("notes", []) if float(n.get("t") or 0) > float(meta["ts"])]
            if newer:
                await self._kv_set(key, json.dumps({"ts": d["ts"], "notes": newer}, ensure_ascii=False))
            else:
                await self._kv_del(key)
        except Exception:
            log.debug("reminder note cleanup failed", exc_info=True)

    async def _reminder_near(self, char_id: str, uid: int) -> bool:
        """前後 20 分鐘內有提醒：先不要主動找人聊天，免得同一件事講兩次。"""
        if not self._rem("enabled"):
            return False
        try:
            now, book = self.ctx.clock.now(), self._book()
            if any(abs(float(r["due_at"]) - now) <= NEAR_S for r in await book.active(char_id, uid)):
                return True
            return bool(await book.recent_sent(char_id, uid, NEAR_S))
        except Exception:
            log.debug("reminder lookup failed", exc_info=True)
            return False

    # ------------------------------------------------------------------ 送：時間到了
    async def deliver_reminder(self, char: Obj, r: dict, sender, *, to_dm: bool = False) -> str:
        """送出一個提醒。回傳 sent / retry / failed / expired / skipped / denied / changed / paused。
        在真的送出之前，資料庫裡都還是 pending：中途當機的話，重開後會再送一次，不會漏。"""
        ctx, clock, book = self.ctx, self.ctx.clock, self._book()
        uid, due = int(r["user_id"]), float(r["due_at"])
        orig = float(r["p"].get("orig_due") or due)
        guild_id = None if to_dm else r["guild_id"]
        late = max(0.0, clock.now() - orig)
        sent_keys = self.__dict__.setdefault("_reminders_sent", set())
        key = (r["id"], orig)                      # 用原訂時間：重試會改 due_at，不會改它
        if key in sent_keys:                       # 上次已經送到、只是資料庫沒寫成功：補寫就好，不能再送一次
            await self._reminder_done(char, r, sent_at=clock.now())
            sent_keys.discard(key)
            return "sent"
        if late > (REPEAT_LATE_S if r["repeat"] else float(self._rem("late_max_hours")) * 3600.0):
            if r["repeat"] and await self._reminder_next(char, r):
                outcome = "skipped"
            else:
                await book.save(r, status="expired")
                await self._reminder_missed(char, r)
                outcome = "expired"
            await self._decision(char, uid, f"reminder_{outcome}", id=r["id"], late_s=round(late))
            return outcome
        ok = await self._reminder_allowed(uid, guild_id, sender)
        if ok is None:
            return await self._reminder_retry(char, r, "member lookup failed")
        if not ok:
            await book.save(r, status="expired")
            await self._decision(char, uid, "reminder_denied", id=r["id"])
            return "denied"

        state = await ctx.state.get(char)
        bubbles, how = await self._reminder_words(char, r, state, late=late, guild_id=guild_id)
        await clock.sleep(max(0.0, due - clock.now()))
        cur = await book.get(r["id"])              # 等待期間可能被取消、改時間、改內容（改了就用新的重想一次）
        if (cur is None or cur["status"] != "pending" or abs(float(cur["due_at"]) - due) > 1.0
                or (cur["text"], cur["repeat"]) != (r["text"], r["repeat"])):
            return "changed"
        if getattr(ctx, "paused", False):
            return "paused"
        if guild_id is not None:
            sender.ping_user_id = uid              # 群組裡要標註他才會跳通知
        channel_id = 0 if to_dm else int(r["channel_id"] or 0)
        scope = f"dm:{uid}" if guild_id is None else f"ch:{channel_id}"
        out = _Counted(sender)
        try:
            for b in bubbles:
                await self._send_bubbles(char, [b], out, state, scope=scope, channel_id=channel_id,
                                         guild_id=guild_id, user_id=uid, reply_to=None)
        except Exception as e:  # noqa: BLE001
            log.warning("reminder %s send failed: %s", r["id"], str(e)[:200])
        said = " ".join(bubbles[:out.n])
        if not out.n or not R.covers(said, r["text"]):      # 沒送到，或還沒講到重點就斷了
            return await self._reminder_retry(char, r, "send failed")
        now = clock.now()
        sent_keys.add(key)
        await self._reminder_done(char, r, sent_at=now, last_text=said[:120])
        sent_keys.discard(key)
        await self._decision(char, uid, "reminder_sent", id=r["id"], how=how, late_s=round(now - orig),
                             where="dm" if guild_id is None else "guild")
        return "sent"

    async def _reminder_done(self, char, r: dict, **done) -> None:
        if not (r["repeat"] and await self._reminder_next(char, r, **done)):
            await self._book().save(r, status="done", attempts=0, **done)

    async def _reminder_missed(self, char, r: dict) -> None:
        """只有一次的提醒最後沒送到：下次聊天時主動說一聲，不能答應了又裝沒事。"""
        try:
            _n, tz = self._zone(r["tz"], char)
            t = datetime.fromtimestamp(float(r["p"].get("orig_due") or r["due_at"]), tz)
            await self._reminder_note(char, int(r["user_id"]), int(r["channel_id"] or 0), [
                {"op": "missed", "id": r["id"], "text": r["text"], "when": f"{t.month}月{t.day}日{R.clock_label(t)}"}])
        except Exception:
            log.exception("could not note missed reminder %s", r["id"])

    async def _reminder_next(self, char, r: dict, **changes) -> bool:
        """重複提醒：排下一次。幾點以原訂時間為準（這次晚送不會讓之後跟著晚）。"""
        _n, tz = self._zone(r["tz"], char)
        orig = datetime.fromtimestamp(float(r["p"].get("orig_due") or r["due_at"]), tz)
        now = datetime.fromtimestamp(self.ctx.clock.now(), tz)
        t = R.next_at(r["repeat"], orig.hour, orig.minute, max(now, orig))
        if t is None:
            return False
        await self._book().save(r, at=t.timestamp(), **{"attempts": 0, **changes, "orig_due": t.timestamp()})
        return True

    async def _reminder_retry(self, char, r: dict, why: str) -> str:
        n = int(r["p"].get("attempts") or 0) + 1
        if n <= len(RETRY_S):
            await self._book().save(r, at=self.ctx.clock.now() + RETRY_S[n - 1], attempts=n)
            return "retry"
        await self._decision(char, int(r["user_id"]), "reminder_failed", id=r["id"], why=why)
        log.error("reminder %s for user %s gave up after %d tries: %s", r["id"], r["user_id"], n, why)
        if not (r["repeat"] and await self._reminder_next(char, r)):
            await self._book().save(r, status="failed", attempts=n)
            await self._reminder_missed(char, r)
        return "failed"

    async def _reminder_allowed(self, uid: int, guild_id, sender) -> bool | None:
        """送之前再確認一次名單。None = 現在查不到，晚點再試。"""
        access = self.ctx.access
        if guild_id is None:
            return bool(access.user_allowed(uid))
        guild_ok = getattr(access, "guild_allowed", None)
        if guild_ok is not None and not guild_ok(guild_id):
            return False
        if access.user_allowed(uid, guild_id):
            return True
        refresh = getattr(sender, "refresh_member", None)   # 靠身分組放行的人：重開機後要重新查他的身分組
        if refresh is None:
            return False
        try:
            await refresh(guild_id)
        except Exception:
            log.warning("cannot look up member %s in guild %s", uid, guild_id, exc_info=True)
            return None
        return bool(access.user_allowed(uid, guild_id))

    async def _reminder_words(self, char, r: dict, state, *, late: float, guild_id) -> tuple[list[str], str]:
        """這次要怎麼叫他。(氣泡, 'llm' | 'template')"""
        text = r["text"]
        try:
            bubbles = await asyncio.wait_for(
                self._reminder_words_llm(char, r, state, late=late, guild_id=guild_id), LLM_TIMEOUT_S)
        except Exception as e:  # noqa: BLE001  （含逾時、BudgetExceeded）
            log.warning("reminder %s: model unavailable (%s); using a plain sentence", r["id"], str(e)[:120] or type(e).__name__)
            bubbles = []
        if bubbles:
            if not R.covers("\n".join(bubbles), text):
                bubbles.append(f"時間到囉，{R.to_you(text)}")
            return bubbles, "llm"
        rng, text = self.ctx.rng, R.to_you(text)
        if late >= 180:
            return [f"抱歉，我晚了一點才想到：{text}" if text else "抱歉晚了，你叫我提醒你一聲的"], "template"
        if not text:
            return [rng.choice(["欸，時間到囉", "時間到了，叫你一聲"])], "template"
        return [rng.choice([f"欸，時間到了，{text}", f"提醒你一下，{text}", f"{text}，時間到囉"])], "template"

    async def _reminder_words_llm(self, char, r: dict, state, *, late: float, guild_id) -> list[str]:
        ctx, uid, in_guild = self.ctx, int(r["user_id"]), guild_id is not None
        rel = await ctx.rel.get(char.id, uid)
        settings = await self._user_settings(uid)
        activity = await ctx.sched.current_activity(char)
        user_name = settings.get("call_me") or rel.nickname or r["p"].get("name") or "對方"
        scope = f"ch:{r['channel_id']}" if in_guild else f"dm:{uid}"
        history = await self._load_history(char, scope, [], user_name, in_guild)
        profile = ""
        if not in_guild:
            try:
                profile = await ctx.mem.profile(char, uid)
            except Exception:
                log.debug("profile unavailable", exc_info=True)
        await self._tension_tick(char, uid, rel)
        state_desc, rel_desc = await self._describe(char, state, rel)
        text = r["text"]
        hints = [(f"現在就是你答應要提醒對方的時間。要提醒的事：「{text}」。這則訊息一定要清楚講到這件事，"
                  if text else "對方請你在這個時間叫他一聲（沒說是什麼事）。現在就叫他，") +
                 "用你平常的口氣，像朋友傳訊息叫他，一兩句就好。不要說「設定」「系統」「功能」這類字眼，也不要聊別的。"]
        if late >= 180:
            _n, tz = self._zone(r["tz"], char)
            orig = datetime.fromtimestamp(float(r["p"].get("orig_due") or r["due_at"]), tz)
            now = datetime.fromtimestamp(ctx.clock.now(), tz)
            hints.append(f"你晚了{_span(late)}才想起來（本來是{R.when_label(orig, now)}要提醒），先簡短說聲抱歉再提醒。")
        if activity.name == "sleep":
            hints.append("你本來在睡覺，是為了這件事特地醒來傳的，還很睏，講完就要繼續睡。")
        elif activity.name != "free":
            hints.append("你正在忙，是抽空傳的，簡短一點。")
        if r["repeat"]:
            last = str(r["p"].get("last_text") or "")
            hints.append(f"這是{R.repeat_label(r['repeat'])}都會提醒的事，換個說法，不要每次都一樣"
                         + (f"（上次你說：「{last}」）。" if last else "。"))
        try:
            from companion.state.quarrel import style_hint
            h = style_hint(float(getattr(rel, "tension", 0.0) or 0.0))
            if h:
                hints.append(h + "但答應過的提醒還是會做到，事情要講清楚。")
        except Exception:
            log.debug("tension hint failed", exc_info=True)
        if in_guild:
            hints.append("這是在群組頻道裡，訊息前面會自動標註他，你不用自己打 @ 或他的名字。")
        plan = "normal"
        messages = build_chat_messages(
            cfg=self.cfg, char=char, user_name=user_name, profile=profile, memories=[], diary="", followups=[],
            state_desc=state_desc, rel_desc=rel_desc, activity=activity, today_events=[],
            now_local=ctx.clock.local(self._tz(char)), plan=plan, hints=hints, history=history,
            batch_text="（對方沒有傳新訊息。時間到了，換你開口提醒他。）", in_guild=in_guild, tool_enabled=False)
        params, reasoning = await self._llm_params(char, state, plan, history, [user_name])
        res = await ctx.llm.chat(messages, purpose="reminder", character_id=char.id, params=params,
                                 reasoning=reasoning, session_id=f"{char.id}:{scope}")
        out = res.text
        media = getattr(ctx, "media", None)
        if media is not None:
            out, _picked = media.extract(out, None)
        return postprocess(out, plan=plan, char=char, state=state, rel=rel, rng=ctx.rng, cfg=self.cfg,
                           truncated=(res.finish_reason == "length"))
