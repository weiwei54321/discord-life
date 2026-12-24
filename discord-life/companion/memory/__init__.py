"""長期記憶系統（模組 C）。對外介面見 CONTRACT.md 的 C 節。"""
from __future__ import annotations

import logging

from companion.types import Obj

from .diary import DiaryWriter
from .extract import Extractor
from .nostalgia import Nostalgia
from .nostalgia import render as render_nostalgia
from .profile import ProfileBuilder
from .retrieve import Retriever, mentioned_in, relative_time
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
        self.nostalgia = Nostalgia(self.store, clock, rng, cfg)   # 偶爾想起幾個月前一起經歷的事（nostalgia.py）
        self._last_recall: dict[tuple[str, int], list[dict]] = {}   # 本輪最近一次 recall 的命中（修正用）
        self._injected: dict[tuple[str, int], list[dict]] = {}      # 本輪注入提示詞的記憶（判斷有沒有說出口用）

    async def start(self) -> None:
        await self.store.load_cache()
        self.extractor.start()

    async def stop(self) -> None:
        await self.extractor.stop()

    async def recall(self, char: Obj, user_id: int, query: str, *, in_guild: bool, k: int | None = None,
                     distress: float | None = None) -> list[str]:
        """每輪對話呼叫一次。除了跟話題相關的記憶，偶爾（私訊、每 5–10 輪最多一次）會在最後多一行
        「突然想起的舊事」懷舊提示（見 nostalgia.py）。distress 是相容擴充，沒給就只看查詢文字。"""
        hits = await self.retriever.search(char.id, user_id, query, in_guild=in_guild, k=k)
        old = None
        try:
            old = await self.nostalgia.pick(char.id, user_id, query, in_guild=in_guild,
                                            exclude={h["id"] for h in hits}, distress=distress)
        except Exception:
            log.exception("nostalgia pick failed")
        shown = hits + ([old] if old else [])
        self._last_recall[(char.id, user_id)] = [{"id": h["id"], "content": h["content"]} for h in shown]
        self._injected[(char.id, user_id)] = [
            {"id": h["id"], "content": h["content"], "keywords": list(h.get("keywords") or [])} for h in shown]
        lines = await self.retriever.render(char.id, hits)   # 久遠、不重要的事會記得比較模糊（memory/fuzzy.py）
        if old:
            lines.append(render_nostalgia(old, relative_time(old["created_at"], self.clock.now(), cfg_tz(self.cfg))))
        return lines

    async def note_spoken(self, char: Obj, user_id: int, reply_text: str) -> list[int]:
        """回覆送出後呼叫：本輪注入的記憶裡，回覆真的提到的（輕量關鍵詞/雙字重疊判斷，不呼叫模型）才記為
        「說出口」—— 更新 last_spoken_at（之後幾天少提）並算一次想起（強化）。回傳被記上的記憶 id。"""
        hits = self._injected.pop((char.id, user_id), [])
        if not hits or not (reply_text or "").strip():
            return []
        used = [h["id"] for h in hits if mentioned_in(h, reply_text)]
        if used:
            try:
                await self.store.record_spoken(char.id, used)
            except Exception:
                log.exception("record_spoken failed")
                return []
        return used

    async def remember_event(self, char: Obj, user_id: int, content: str, *, keywords: list[str] | None = None,
                             importance: int = 1, category: str = "event") -> int | None:
        """直接記一條事件記憶（例如吵架後和好）。不經過提煉模型，只做一次嵌入；失敗回 None。"""
        text = (content or "").strip()
        if not text:
            return None
        try:
            vec = normalize((await self.llm.embed([text]))[0])
            return await self.store.add(character_id=char.id, subject_user_id=user_id, guild_id=None,
                                        category=category, content=text, keywords=list(keywords or []),
                                        importance=int(importance), sensitivity="normal", emotion="", vec=vec,
                                        source="event")
        except Exception:
            log.warning("remember_event failed", exc_info=True)
            return None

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
        """把這個人在這個角色的資料清掉（memories、日記、核心檔、關係、訊息、相關 kv…，範圍見 store.forget_all）。"""
        for kind in ("secret", "wind", "wxhint"):
            await self.store.db.execute("DELETE FROM kv WHERE key=?", (f"{kind}:{char_id}:{user_id}",))
        self.nostalgia.reset(char_id, user_id)   # 懷舊的冷卻在 kv（nostalgia:<角色>:<uid>），由 store.forget_all 刪
        return await self.store.forget_all(char_id, user_id)

    async def reembed_all(self) -> int:
        return await self.store.reembed_all()
