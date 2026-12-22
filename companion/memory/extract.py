"""背景記憶提煉：未提煉訊息 → 記憶項目 → 合併判斷（ADD/DUPLICATE/UPDATE/CONTRADICT）→ 寫入。

單一 asyncio worker；LLM 失敗時訊息保持 extracted=0，並對該 scope 退避重試。
role='other'（非白名單者）的訊息只當上下文，不會成為記憶。
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta

import numpy as np

from companion.types import Obj

from .store import MemoryStore, cfg_tz, normalize, reasoning_cfg

log = logging.getLogger(__name__)

CATEGORIES = ("fact", "event", "preference", "promise", "joke", "self")
BATCH_LIMIT = 60
CONTEXT_PREV = 4
MAX_BACKOFF_S = 3600.0

EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "content": {"type": "string"},
                    "category": {"type": "string", "enum": list(CATEGORIES)},
                    "importance": {"type": "integer", "minimum": 1, "maximum": 5},
                    "sensitivity": {"type": "string", "enum": ["normal", "private"]},
                    "keywords": {"type": "array", "items": {"type": "string"}},
                    "emotion": {"type": "string"},
                    "subject_user_id": {"type": ["integer", "null"]},
                    "follow_up": {
                        "type": ["object", "null"],
                        "properties": {"due_at": {"type": ["string", "null"]},
                                       "question": {"type": "string"}},
                        "required": ["due_at", "question"],
                        "additionalProperties": False,
                    },
                },
                "required": ["content", "category", "importance", "sensitivity", "keywords",
                             "emotion", "subject_user_id", "follow_up"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

MERGE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["ADD", "DUPLICATE", "UPDATE", "CONTRADICT"]},
        "target_id": {"type": ["integer", "null"]},
    },
    "required": ["action", "target_id"],
    "additionalProperties": False,
}

CORRECT_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["UPDATE", "DELETE", "NONE"]},
        "target_id": {"type": ["integer", "null"]},
        "new_content": {"type": "string"},
        "importance": {"type": "integer", "minimum": 1, "maximum": 5},
        "sensitivity": {"type": "string", "enum": ["normal", "private"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["action", "target_id", "new_content", "importance", "sensitivity", "confidence"],
    "additionalProperties": False,
}

CORRECT_SYSTEM = """你負責處理「記憶更正」。使用者剛說了一句話，可能是在更正或否認「{name}」記得的某件事。下面列出目前記得的幾條記憶（附編號）。
判斷：
- UPDATE：使用者明確更正了某條記憶（例如改了事實、狀態已不同）。target_id 填該記憶編號，new_content 寫更正後的完整一句話（第三人稱，主詞用「他/她」，與原記憶同風格）。
- DELETE：使用者否認某條記憶為真（例如「我沒有貓」），而且沒有新資訊可以取代。target_id 填該記憶編號，new_content 留空。
- NONE：沒有在更正任何列出的記憶、只是閒聊、或無法確定是哪一條。寧可選 NONE，不要亂改。
target_id 只能是列表裡出現的編號。confidence 是你對這個判斷的把握（0~1）。importance 1-5、sensitivity 沿用原記憶的性質（健康、感情、家庭、財務等為 private）。
輸出 JSON。"""

EXTRACT_SYSTEM = """你是「{name}」的記憶整理員。下面是一段對話紀錄，請提煉值得長期記住的資訊，輸出 JSON。

規則：
1. 只提煉「使用者」本人說出的、關於使用者的事實/經歷/偏好/承諾/共同的梗；以及「{name}」自己說過的關於自己的設定（category 填 self，例如她提到自己養貓、討厭香菜），讓角色前後一致。
2. 標示為【其他人】的訊息只是上下文，絕對不要把其中的內容寫成記憶。
3. 寒暄、流水帳、沒有資訊量的閒聊、一次性的情緒詞，一律略過。沒有值得記的就回傳空陣列。
4. content 用第三人稱、一句話，主詞用「他/她」或「{name}」，不要出現「使用者」以外的代稱混亂。
5. 相對日期要換成絕對日期。現在是 {now_str}（{weekday}）。例如「明天面試」→「2026-05-03 要面試」。
6. importance 1-5：1 瑣事、3 一般事實/偏好、5 重大（家人、健康、重大事件、承諾）。
7. sensitivity：健康、感情、家庭、財務、心理狀態、親密自述一律 private；一般偏好與公開可說的事實用 normal。{dm_hint}
8. keywords 給 2-5 個之後可能被提到的關鍵詞（原文用詞）。emotion 填當時的情緒（簡短，沒有就空字串）。
9. 如果有未來的待辦/事件值得之後關心（面試、考試、看醫生），填 follow_up：due_at 是事件之後適合追問的本地日期時間（格式 YYYY-MM-DDTHH:MM，不確定時間就寫日期 YYYY-MM-DD），question 是自然的追問；否則 follow_up 填 null。對方請「{name}」到時候提醒他、叫他，這個請求本身不用記（另外有人處理），也不要寫成承諾；但事情本身（例如明天要面試）照常記。
10. subject_user_id：這條記憶是關於哪位使用者（用戶編號）。{subject_hint}"""

MERGE_SYSTEM = """你負責記憶合併。給你一條「新記憶」和幾條「既有記憶」，判斷新記憶與既有記憶的關係：
- ADD：是新資訊，與既有記憶無關。
- DUPLICATE：與某條既有記憶意思相同，沒有新資訊。
- UPDATE：是某條既有記憶的更新或補充（例如更精確、狀態改變），新的取代舊的。
- CONTRADICT：與某條既有記憶矛盾，以新的為準。
除 ADD 外，target_id 必須是被比對的既有記憶 id。輸出 JSON：{"action":..., "target_id":...}"""


class Extractor:
    def __init__(self, store: MemoryStore, llm, clock, cfg) -> None:
        self.store, self.llm, self.clock, self.cfg = store, llm, clock, cfg
        self._q: asyncio.Queue | None = None
        self._pending: set[tuple[str, str]] = set()
        self._retry: dict[tuple[str, str], tuple[float, int]] = {}  # key -> (not_before, attempts)
        self._chars: dict[str, Obj] = {}
        self._run_lock = asyncio.Lock()
        self._bg: set[asyncio.Task] = set()
        self._worker_task: asyncio.Task | None = None
        self._loop_task: asyncio.Task | None = None
        self._last_scan = 0.0

    # ------------------------------------------------------------ settings
    @property
    def every_n(self) -> int:
        return int(self.cfg.memory.get("extract_every_msgs", 10))

    @property
    def idle_s(self) -> float:
        return float(self.cfg.memory.get("extract_idle_min", 15)) * 60.0

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._worker_task:
            return
        self._q = asyncio.Queue()
        self._worker_task = asyncio.create_task(self._worker(), name="memory-extract-worker")
        self._loop_task = asyncio.create_task(self._idle_loop(), name="memory-extract-idle")

    async def stop(self) -> None:
        for t in list(self._bg):
            t.cancel()
        for t in (self._worker_task, self._loop_task):
            if t:
                t.cancel()
        for t in (self._worker_task, self._loop_task):
            if t:
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
        self._worker_task = self._loop_task = None

    async def drain(self) -> None:
        """等佇列處理完（測試/關機用）。"""
        if self._q is not None:
            await self._q.join()
        if self._bg:
            await asyncio.gather(*list(self._bg), return_exceptions=True)

    # ------------------------------------------------------------ correction
    CORRECT_MAX_CHARS = 200

    def correct_async(self, char: Obj, user_id: int, user_text: str, recalled_context: list[dict] | None = None,
                      *, search=None) -> asyncio.Task | None:
        """丟到背景執行 correct()（不阻塞回覆）。search：選用的 async callable，補充檢索候選記憶。"""
        ctx0 = list(recalled_context or [])

        async def job():
            try:
                cands = ctx0
                if search is not None:
                    try:
                        extra = await search()
                    except Exception:
                        log.debug("correction search failed", exc_info=True)
                        extra = []
                    seen = {m.get("id") for m in cands}
                    cands = cands + [m for m in extra if m.get("id") not in seen]
                await self.correct(char, user_id, user_text, cands)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("memory correction failed")

        try:
            t = asyncio.get_running_loop().create_task(job(), name="memory-correct")
        except RuntimeError:
            return None
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)
        return t

    async def correct(self, char: Obj, user_id: int, user_text: str, recalled_context: list[dict]) -> dict:
        """對話中的更正：UPDATE（新增修正版並取代舊的）/ DELETE（軟刪除）/ NONE。

        只接受本輪 recalled_context 內、屬於該使用者、尚未被取代的記憶；低信心或內容不合格一律當 NONE。
        所有變更都寫入 memory_audit。回傳 {"action","target_id","new_id"}。
        """
        none = {"action": "NONE", "target_id": None, "new_id": None}
        text = (user_text or "").strip()
        ctx = []
        for m in recalled_context or []:
            try:
                mid = int(m["id"])
            except (KeyError, TypeError, ValueError):
                continue
            if str(m.get("content") or "").strip():
                ctx.append({"id": mid, "content": str(m["content"])})
        ctx = ctx[:8]
        if not text or not ctx:
            return none
        store, cid = self.store, char.id
        name = str(char.get("name", cid) or cid)
        lines = "\n".join(f"[{m['id']}] {m['content']}" for m in ctx)
        async with self._run_lock:
            data = await self.llm.chat_json(
                [{"role": "system", "content": CORRECT_SYSTEM.format(name=name)},
                 {"role": "user", "content": f"使用者說：{text[:400]}\n\n目前的記憶：\n{lines}"}],
                CORRECT_SCHEMA, purpose="memory_correct", character_id=cid,
                reasoning=reasoning_cfg(self.cfg, "extraction"))
            if not isinstance(data, dict):
                return none
            action = str(data.get("action", "NONE")).upper()
            if action not in ("UPDATE", "DELETE"):
                return none
            try:
                target = int(data.get("target_id"))
            except (TypeError, ValueError):
                log.info("correction rejected: no target id")
                return none
            if target not in {m["id"] for m in ctx}:
                log.warning("correction rejected: target %s not in recalled set", target)
                return none
            try:
                conf = float(data.get("confidence", 0))
            except (TypeError, ValueError):
                conf = 0.0
            if conf < float(self.cfg.memory.get("correction_min_confidence", 0.6)):
                log.info("correction rejected: low confidence %.2f", conf)
                return none
            old = await store.get_memory(cid, user_id, target)
            if not old or (old.get("superseded_by") is not None):
                return none   # 不是他的記憶 / 已被取代
            if action == "DELETE":
                await store.supersede(target, -1)   # -1 = 軟刪除（沒有替代者）；資料保留可稽核
                await store.audit(character_id=cid, user_id=user_id, memory_id=target, action="DELETE",
                                  old_content=old.get("content"), source="correction")
                return {"action": "DELETE", "target_id": target, "new_id": None}
            new_content = str(data.get("new_content") or "").strip()
            if not new_content or len(new_content) > self.CORRECT_MAX_CHARS:
                log.info("correction rejected: bad new_content length")
                return none
            if new_content == str(old.get("content") or "").strip():
                return none
            try:
                imp = max(1, min(5, int(data.get("importance", old.get("importance") or 3))))
            except (TypeError, ValueError):
                imp = int(old.get("importance") or 3)
            sens = "private" if (data.get("sensitivity") == "private" or old.get("sensitivity") == "private") \
                else "normal"   # 不會把 private 降級
            vec = normalize((await self.llm.embed([new_content]))[0])
            new_id = await store.replace_memory(old, new_content, vec=vec, importance=imp, sensitivity=sens,
                                                source="correction", action="UPDATE")
            return {"action": "UPDATE", "target_id": target, "new_id": new_id}

    # ------------------------------------------------------------ triggers
    def _char(self, char_id: str) -> Obj:
        return self._chars.get(char_id) or Obj({"id": char_id, "name": char_id})

    def _enqueue(self, char_id: str, scope_key: str, user_id: int) -> bool:
        key = (char_id, scope_key)
        if self._q is None or key in self._pending:
            return False
        nb = self._retry.get(key)
        if nb and self.clock.now() < nb[0]:
            return False
        self._pending.add(key)
        self._q.put_nowait((char_id, scope_key, user_id))
        return True

    async def note_message(self, char: Obj, user_id: int, scope_key: str) -> None:
        cid = char.id
        self._chars[cid] = char
        row = await self.store.db.fetchone(
            "SELECT COUNT(*) AS c FROM messages WHERE character_id=? AND scope_key=? "
            "AND extracted=0 AND role='user'", (cid, scope_key))
        if int((row or {}).get("c") or 0) >= self.every_n:
            self._enqueue(cid, scope_key, user_id)
        # 惰性檢查其他 scope 的閒置（節流 30 秒）
        if self.clock.now() - self._last_scan >= 30:
            await self.scan_idle()

    async def scan_idle(self) -> int:
        """找出閒置超過門檻、仍有未提煉 user 訊息的 scope 並入列。"""
        now = self.clock.now()
        self._last_scan = now
        rows = await self.store.db.fetchall(
            "SELECT character_id, scope_key, MAX(created_at) AS last_at FROM messages "
            "WHERE extracted=0 AND role='user' GROUP BY character_id, scope_key")
        n = 0
        for r in rows:
            if now - float(r["last_at"]) < self.idle_s:
                continue
            uid = await self._default_user(r["character_id"], r["scope_key"])
            if uid is not None and self._enqueue(r["character_id"], r["scope_key"], uid):
                n += 1
        return n

    async def _default_user(self, char_id: str, scope_key: str) -> int | None:
        if scope_key.startswith("dm:"):
            try:
                return int(scope_key[3:])
            except ValueError:
                return None
        row = await self.store.db.fetchone(
            "SELECT author_id FROM messages WHERE character_id=? AND scope_key=? AND role='user' "
            "ORDER BY id DESC LIMIT 1", (char_id, scope_key))
        return int(row["author_id"]) if row else None

    async def _idle_loop(self) -> None:
        while True:
            try:
                await self.clock.sleep(60)
                await self.scan_idle()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("idle scan failed")
                await asyncio.sleep(5)

    # ------------------------------------------------------------ worker
    async def _worker(self) -> None:
        assert self._q is not None
        while True:
            char_id, scope_key, uid = await self._q.get()
            key = (char_id, scope_key)
            try:
                await self.extract_scope(self._char(char_id), scope_key, uid)
                self._retry.pop(key, None)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # LLM 失敗等：訊息保持未提煉，退避
                att = self._retry.get(key, (0.0, 0))[1] + 1
                delay = min(60.0 * (2 ** (att - 1)), MAX_BACKOFF_S)
                self._retry[key] = (self.clock.now() + delay, att)
                log.warning("extraction failed for %s (attempt %d, retry in %ds): %s", key, att, delay, e)
            finally:
                self._pending.discard(key)
                self._q.task_done()

    # ------------------------------------------------------------ core
    async def extract_scope(self, char: Obj, scope_key: str, default_user_id: int) -> int:
        """提煉單一 scope 的未提煉訊息。回傳新增的記憶數。失敗則 raise（訊息保持未提煉）。"""
        async with self._run_lock:
            return await self._extract_scope(char, scope_key, default_user_id)

    async def _extract_scope(self, char: Obj, scope_key: str, default_user_id: int) -> int:
        db = self.store.db
        cid = char.id
        rows = await db.fetchall(
            "SELECT id, guild_id, author_id, role, content, created_at FROM messages "
            "WHERE character_id=? AND scope_key=? AND extracted=0 ORDER BY id ASC LIMIT ?",
            (cid, scope_key, BATCH_LIMIT))
        if not any(r["role"] == "user" for r in rows):
            return 0
        first_id = rows[0]["id"]
        prev = await db.fetchall(
            "SELECT id, guild_id, author_id, role, content, created_at FROM messages "
            "WHERE character_id=? AND scope_key=? AND extracted=1 AND id<? ORDER BY id DESC LIMIT ?",
            (cid, scope_key, first_id, CONTEXT_PREV))
        prev.reverse()

        is_dm = scope_key.startswith("dm:")
        guild_id = None if is_dm else next((r["guild_id"] for r in rows if r["guild_id"] is not None), None)
        users = {int(r["author_id"]) for r in rows if r["role"] == "user"}
        name = str(char.get("name", cid) or cid)
        transcript = self._transcript(name, prev, rows, is_dm)

        tz = cfg_tz(self.cfg)
        now_dt = datetime.fromtimestamp(self.clock.now(), tz)
        weekday = "週" + "一二三四五六日"[now_dt.weekday()]
        system = EXTRACT_SYSTEM.format(
            name=name, now_str=now_dt.strftime("%Y-%m-%d %H:%M"), weekday=weekday,
            dm_hint="這是私訊，親密的自述傾向 private。" if is_dm else "這是公開頻道，除非明顯公開，否則涉及個人隱私者標 private。",
            subject_hint=self._subject_hint(name, users, is_dm))
        data = await self.llm.chat_json(
            [{"role": "system", "content": system}, {"role": "user", "content": transcript}],
            EXTRACT_SCHEMA, purpose="extract", character_id=cid,
            reasoning=reasoning_cfg(self.cfg, "extraction"))
        items = self._validate(data, users, default_user_id, tz, now_dt, in_channel=not is_dm)

        added = 0
        if items:
            vecs = await self.llm.embed([it["content"] for it in items])
            for it, v in zip(items, vecs):
                if await self._merge_item(cid, guild_id, it, normalize(v)):
                    added += 1

        max_id = rows[-1]["id"]
        await db.execute("UPDATE messages SET extracted=1 WHERE character_id=? AND scope_key=? "
                         "AND extracted=0 AND id<=?", (cid, scope_key, max_id))
        return added

    @staticmethod
    def _transcript(name: str, prev: list[dict], rows: list[dict], is_dm: bool) -> str:
        def line(r: dict) -> str:
            text = (r["content"] or "").replace("\n", " ")[:400]
            if r["role"] == "assistant":
                return f"{name}：{text}"
            if r["role"] == "other":
                return f"【其他人】：{text}"
            return f"使用者：{text}" if is_dm else f"用戶{r['author_id']}：{text}"

        parts = []
        if prev:
            parts.append("（以下為較早的上下文，已處理過，僅供參考）")
            parts += [line(r) for r in prev]
            parts.append("（以下為要提煉的新對話）")
        parts += [line(r) for r in rows]
        return "\n".join(parts)

    @staticmethod
    def _subject_hint(name: str, users: set[int], is_dm: bool) -> str:
        if is_dm:
            return "這是私訊，只有一位使用者，填 null 即可。"
        if len(users) <= 1:
            u = next(iter(users), None)
            return f"這段群組對話只有一位使用者（用戶{u}），填他的編號或 null。"
        ids = "、".join(f"用戶{u}" for u in sorted(users))
        return (f"這是多人頻道（{ids}）。每一條都必須填寫「是關於哪一位」的用戶編號，不可以填 null；"
                f"self 類別填當時{name}在跟誰說話的那位。看不出是誰的事就不要輸出那一條，"
                "絕對不要把 A 說的事記到 B 身上。")

    def _validate(self, data: dict, users: set[int], default_uid: int, tz, now_dt: datetime,
                  *, in_channel: bool = False) -> list[dict]:
        """in_channel（ch: scope）時不再把不明主詞歸給「最近發話者」：
        - subject 是批次內的白名單使用者 → 照用；
        - 只有一位使用者且 subject 為 null → 就是他；
        - 其餘（多人批次的 null、或不在批次內的 id，例如路人）→ 丟掉，避免把 B 的事記成 A 的。
        私訊（dm:）維持舊行為：不明主詞歸給該私訊的使用者。"""
        raw = data.get("items") if isinstance(data, dict) else None
        out: list[dict] = []
        if not isinstance(raw, list):
            return out
        for it in raw:
            if not isinstance(it, dict):
                continue
            content = str(it.get("content") or "").strip()
            if not content:
                continue
            cat = it.get("category") if it.get("category") in CATEGORIES else "fact"
            try:
                imp = max(1, min(5, int(it.get("importance", 3))))
            except (TypeError, ValueError):
                imp = 3
            sens = "private" if it.get("sensitivity") == "private" else "normal"
            kws = it.get("keywords")
            kws = [str(k).strip() for k in kws if str(k).strip()][:6] if isinstance(kws, list) else []
            subj = it.get("subject_user_id")
            try:
                subj = int(subj) if subj is not None else None
            except (TypeError, ValueError):
                subj = None
            if subj not in users:  # 只允許白名單（有 user 訊息者）
                if not in_channel:
                    subj = default_uid
                elif subj is None and len(users) == 1:
                    subj = next(iter(users))
                else:
                    log.info("drop extracted memory with ambiguous subject (%s) in multi-user channel", subj)
                    continue
            due, question = None, None
            fu = it.get("follow_up")
            if not isinstance(fu, dict):  # 容忍扁平寫法
                fu = {"due_at": it.get("due_at"), "question": it.get("question")} if it.get("question") else None
            if fu and str(fu.get("question") or "").strip():
                question = str(fu["question"]).strip()
                due = self._parse_due(fu.get("due_at"), tz, now_dt)
            out.append({"content": content, "category": cat, "importance": imp, "sensitivity": sens,
                        "keywords": kws, "emotion": str(it.get("emotion") or "")[:20], "subject": subj,
                        "due_at": due, "question": question})
        return out

    @staticmethod
    def _parse_due(s, tz, now_dt: datetime) -> float | None:
        if not s or not isinstance(s, str):
            return None
        s = s.strip()
        try:
            if len(s) <= 10:
                d = datetime.strptime(s, "%Y-%m-%d").replace(hour=20, minute=0)
            else:
                d = datetime.fromisoformat(s.replace(" ", "T"))
            d = d.replace(tzinfo=tz) if d.tzinfo is None else d
        except ValueError:
            return None
        if d <= now_dt:  # 已過去的時間：一小時後追問
            d = now_dt + timedelta(hours=1)
        return d.timestamp()

    async def _merge_item(self, cid: str, guild_id: int | None, it: dict, vec: np.ndarray) -> bool:
        """回傳是否新增了一筆記憶。"""
        store = self.store
        action, target = "ADD", None
        cands = self._top_similar(cid, it["subject"], vec)
        if cands:
            lines = "\n".join(f"[{m['id']}] {m['content']}" for _, m in cands)
            data = await self.llm.chat_json(
                [{"role": "system", "content": MERGE_SYSTEM},
                 {"role": "user", "content": f"新記憶：{it['content']}\n\n既有記憶：\n{lines}"}],
                MERGE_SCHEMA, purpose="memory_merge", character_id=cid,
                reasoning=reasoning_cfg(self.cfg, "extraction"))
            a = str((data or {}).get("action", "ADD")).upper()
            t = (data or {}).get("target_id")
            valid = {m["id"] for _, m in cands}
            if a in ("DUPLICATE", "UPDATE", "CONTRADICT") and t in valid:
                action, target = a, t
        if action == "DUPLICATE":
            await store.bump(target, it["importance"])
            return False
        new_id = await store.add(
            character_id=cid, subject_user_id=it["subject"], guild_id=guild_id, category=it["category"],
            content=it["content"], keywords=it["keywords"], importance=it["importance"],
            sensitivity=it["sensitivity"], emotion=it["emotion"], vec=vec, due_at=it["due_at"],
            followup_question=it["question"])
        if action in ("UPDATE", "CONTRADICT"):
            old = await store.get_memory(cid, None, target)
            await store.supersede(target, new_id)
            was_user = (await store.source_of(target)) == "user_edit"
            if was_user:
                log.warning("extraction superseded user-edited memory %s (%s)", target, action)
            await store.audit(character_id=cid, user_id=it["subject"], memory_id=target, action=action,
                              old_content=(old or {}).get("content"), new_content=it["content"],
                              source="extract")
        return True

    def _top_similar(self, cid: str, subject: int, vec: np.ndarray) -> list[tuple[float, dict]]:
        dup = float(self.cfg.memory.get("dup_cos", 0.8))
        metas, mat = self.store.candidates(cid, subject, in_guild=False)  # 合併時含 private
        if not metas or mat.shape[1] != vec.shape[0]:
            return []
        cos = mat @ vec
        order = np.argsort(-cos)[:3]
        return [(float(cos[i]), metas[i]) for i in order if cos[i] > dup]
