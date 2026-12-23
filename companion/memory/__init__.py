"""長期記憶系統（模組 C）。對外介面見 CONTRACT.md 的 C 節。"""
from __future__ import annotations

import logging

from companion.types import Obj

from .diary import DiaryWriter
from .extract import Extractor
from .profile import ProfileBuilder
from .retrieve import Retriever, relative_time
from .store import MemoryStore, cfg_tz, log_message, normalize, recent_messages

__all__ = ["MemorySystem", "log_message", "recent_messages", "relative_time"]

log = logging.getLogger(__name__)


class MemorySystem:
    def __init__(self, db, llm, clock, rng, cfg) -> None:
        self.db, self.llm, self.clock, self.rng, self.cfg = db, llm, clock, rng, cfg
        self.store = MemoryStore(db, llm, clock, cfg)
        self.retriever = Retriever(self.store, llm, clock, cfg)
        self.extractor = Extractor(self.store, llm, clock, cfg)
        self.profiles = ProfileBuilder(self.store, llm, clock, cfg)
        self.diaries = DiaryWriter(self.store, llm, clock, cfg)
        self._last_recall: dict[tuple[str, int], list[dict]] = {}   # 本輪最近一次 recall 的命中（修正用）

    async def start(self) -> None:
        await self.store.load_cache()
        self.extractor.start()

    async def stop(self) -> None:
        await self.extractor.stop()

    async def recall(self, char: Obj, user_id: int, query: str, *, in_guild: bool, k: int | None = None) -> list[str]:
        hits = await self.retriever.search(char.id, user_id, query, in_guild=in_guild, k=k)
        self._last_recall[(char.id, user_id)] = [{"id": h["id"], "content": h["content"]} for h in hits]
        now, tz = self.clock.now(), cfg_tz(self.cfg)
        return [f"{relative_time(h['created_at'], now, tz)}：{h['content']}" for h in hits]

    async def profile(self, char: Obj, user_id: int) -> str:
        return await self.profiles.get(char.id, user_id)

    async def latest_diary(self, char: Obj, user_id: int, *, in_guild: bool = False) -> str:
        """in_guild=True 時回傳 ""（日記取材自私訊，不在公開頻道注入）。這是對契約的相容擴充。"""
        if in_guild:
            return ""
        return await self.diaries.latest(char.id, user_id)

    async def due_followups(self, char: Obj, user_id: int) -> list[dict]:
        rows = await self.db.fetchall(
            "SELECT id, followup_question, content FROM memories WHERE character_id=? AND subject_user_id=? "
            "AND due_at IS NOT NULL AND due_at<=? AND followup_done=0 AND superseded_by IS NULL "
            "ORDER BY due_at ASC", (char.id, user_id, self.clock.now()))
        return [{"id": r["id"], "question": r["followup_question"] or r["content"]} for r in rows]

    async def mark_followup_done(self, memory_id: int) -> None:
        await self.db.execute("UPDATE memories SET followup_done=1 WHERE id=?", (memory_id,))

    async def note_message(self, char: Obj, user_id: int, scope_key: str) -> None:
        try:
            await self.extractor.note_message(char, user_id, scope_key)
        except Exception:
            log.exception("note_message failed")

    async def run_nightly(self, char: Obj, user_id: int) -> None:
        """入睡前：先把待提煉的私訊提煉掉，再重寫核心檔、寫日記、（週日）週回憶錄。各步驟獨立容錯。"""
        steps = (
            ("extract", lambda: self.extractor.extract_scope(char, f"dm:{user_id}", user_id)),
            ("profile", lambda: self.profiles.rewrite(char, user_id)),
            ("diary", lambda: self.diaries.write_day(char, user_id)),
            ("week", lambda: self.diaries.write_week(char, user_id)),
        )
        for name, fn in steps:
            try:
                await fn()
            except Exception:
                log.exception("nightly step %s failed for %s/%s", name, char.id, user_id)

    async def list_memories(self, char_id: str, user_id: int, limit: int = 30) -> list[dict]:
        return await self.store.list_memories(char_id, user_id, limit)

    async def forget(self, char_id: str, user_id: int, memory_id: int) -> bool:
        return await self.store.forget(char_id, user_id, memory_id)

    # ---- 對話中的記憶修正 / 使用者編輯
    EDIT_MAX_CHARS = 200

    def correct_async(self, char: Obj, user_id: int, user_text: str, hint: str = "", *, in_guild: bool = False):
        """被更正時呼叫（不阻塞）：本輪 recall 的命中 + 以更正內容再檢索，交給背景修正。需在事件迴圈內呼叫。"""
        recalled = list(self._last_recall.get((char.id, user_id), []))
        query = f"{user_text} {hint}".strip()

        async def search():
            hits = await self.retriever.search(char.id, user_id, query, in_guild=in_guild, k=6)
            return [{"id": h["id"], "content": h["content"]} for h in hits]

        return self.extractor.correct_async(char, user_id, user_text, recalled, search=search)

    async def edit_memory(self, char_id: str, user_id: int, memory_id: int, new_content: str,
                          *, any_user: bool = False) -> int | None:
        """使用者（或 owner：any_user=True）改寫一條記憶：重新嵌入、以 supersede 保留歷史並寫稽核。
        回傳新記憶 id；找不到/不是自己的/已被取代回 None；內容為空或超過 200 字 raise ValueError。"""
        text = (new_content or "").strip()
        if not text:
            raise ValueError("內容不能是空的")
        if len(text) > self.EDIT_MAX_CHARS:
            raise ValueError(f"內容太長（上限 {self.EDIT_MAX_CHARS} 字）")
        old = await self.store.get_memory(char_id, None if any_user else user_id, memory_id)
        if not old or old.get("superseded_by") is not None:
            return None
        vec = normalize((await self.llm.embed([text]))[0])
        return await self.store.replace_memory(old, text, vec=vec, importance=4,
                                               sensitivity=old.get("sensitivity") or "normal",
                                               source="user_edit", action="EDIT")

    async def get_memory(self, char_id: str, user_id: int, memory_id: int, *, any_user: bool = False) -> dict | None:
        return await self.store.get_memory(char_id, None if any_user else user_id, memory_id)

    async def memory_history(self, char_id: str, user_id: int, memory_id: int, *, any_user: bool = False) -> list[dict]:
        """某條記憶（含它的版本鏈）的稽核紀錄，舊→新。不是自己的記憶回 []。"""
        if await self.store.get_memory(char_id, None if any_user else user_id, memory_id) is None:
            return []
        return await self.store.history(char_id, None if any_user else user_id, memory_id)

    async def forget_all(self, char_id: str, user_id: int) -> int:
        """清 memories 與快取，以及「跟這個人說過哪些心事」；core_profiles / diaries / messages 不動。"""
        for kind in ("secret", "wind", "wxhint"):
            await self.store.db.execute("DELETE FROM kv WHERE key=?", (f"{kind}:{char_id}:{user_id}",))
        return await self.store.forget_all(char_id, user_id)

    async def reembed_all(self) -> int:
        return await self.store.reembed_all()
