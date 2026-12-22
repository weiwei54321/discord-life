"""記憶儲存層：messages 讀寫 + memories 的 numpy 快取。

快取只放「未被取代、有可用 embedding」的記憶；以角色分組，矩陣為 float32 且已 L2 正規化。
add / supersede / forget / reembed 都會同步更新快取。
"""
from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from companion.types import Obj

log = logging.getLogger(__name__)

TW_FALLBACK = timezone(timedelta(hours=8))


# ---------------------------------------------------------------- helpers
def cfg_tz(cfg: Any):
    """設定裡的時區（zoneinfo 不可用時退回 UTC+8）。"""
    name = "Asia/Taipei"
    try:
        name = cfg.behavior.get("timezone", name) or name
    except Exception:
        pass
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(name)
    except Exception:
        return TW_FALLBACK


def reasoning_cfg(cfg: Any, kind: str) -> dict:
    """防禦式讀取 cfg.reasoning.<kind>（不依賴 llm_params）。"""
    default = {"effort": "low"} if kind == "extraction" else {"enabled": False}
    try:
        r = cfg.get("reasoning")
        if r is None:
            return default
        v = r.get(kind)
        if isinstance(v, Obj):
            return dict(v.raw())
        if isinstance(v, dict):
            return dict(v)
    except Exception:
        pass
    return default


def to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes | None) -> np.ndarray | None:
    if not blob:
        return None
    if len(blob) % 4:
        return None
    v = np.frombuffer(blob, dtype=np.float32).copy()
    n = float(np.linalg.norm(v))
    if n == 0 or not np.isfinite(n):
        return None
    return v / n


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def parse_keywords(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if str(x).strip()]
    if not raw:
        return []
    try:
        v = json.loads(raw)
        return [str(x) for x in v if str(x).strip()] if isinstance(v, list) else []
    except Exception:
        return []


# ---------------------------------------------------------------- messages
async def log_message(db, clock, *, character_id: str, guild_id, channel_id: int, author_id: int,
                      role: str, content: str, discord_msg_id, scope_key: str) -> int:
    return await db.execute(
        "INSERT INTO messages(character_id, guild_id, channel_id, author_id, role, content, "
        "discord_msg_id, created_at, extracted, scope_key) VALUES(?,?,?,?,?,?,?,?,0,?)",
        (character_id, guild_id, channel_id, author_id, role, content, discord_msg_id,
         clock.now(), scope_key),
    )


async def recent_messages(db, character_id: str, scope_key: str, limit: int) -> list[dict]:
    """舊→新。"""
    rows = await db.fetchall(
        "SELECT id, role, author_id, content, created_at, channel_id, guild_id, discord_msg_id "
        "FROM messages WHERE character_id=? AND scope_key=? ORDER BY id DESC LIMIT ?",
        (character_id, scope_key, int(limit)),
    )
    rows = list(rows)
    rows.reverse()
    return rows


# ---------------------------------------------------------------- cache
class _CharCache:
    def __init__(self) -> None:
        self.metas: list[dict] = []
        self.mat: np.ndarray | None = None

    def index_of(self, mem_id: int) -> int:
        for i, m in enumerate(self.metas):
            if m["id"] == mem_id:
                return i
        return -1


class MemoryStore:
    SELECT_COLS = ("id, character_id, subject_user_id, guild_id, category, content, keywords, "
                   "importance, sensitivity, emotion, created_at, updated_at, last_accessed_at, "
                   "access_count")

    def __init__(self, db, llm, clock, cfg) -> None:
        self.db, self.llm, self.clock, self.cfg = db, llm, clock, cfg
        self._cache: dict[str, _CharCache] = {}
        self.dim: int | None = None

    # ---- model name
    @property
    def embed_model(self) -> str:
        try:
            return str(self.cfg.models.embed)
        except Exception:
            return ""

    # ---- cache loading
    async def load_cache(self) -> None:
        rows = await self.db.fetchall(
            f"SELECT {self.SELECT_COLS}, embedding FROM memories "
            "WHERE superseded_by IS NULL AND embedding IS NOT NULL")
        parsed = []
        for r in rows:
            v = from_blob(r.get("embedding"))
            if v is not None:
                parsed.append((r, v))
        self._cache = {}
        self.dim = None
        if not parsed:
            return
        self.dim = Counter(len(v) for _, v in parsed).most_common(1)[0][0]
        skipped = 0
        for r, v in parsed:
            if len(v) != self.dim:
                skipped += 1
                continue
            self._cache_add(self._meta(r), v)
        if skipped:
            log.warning("memory cache: %d memories skipped (embedding dim mismatch); run --reembed", skipped)

    @staticmethod
    def _meta(r: dict) -> dict:
        m = {k: r.get(k) for k in ("id", "character_id", "subject_user_id", "guild_id", "category",
                                    "content", "importance", "sensitivity", "emotion", "created_at",
                                    "updated_at", "last_accessed_at", "access_count")}
        m["keywords"] = parse_keywords(r.get("keywords"))
        m["access_count"] = m["access_count"] or 0
        return m

    def _cache_add(self, meta: dict, vec: np.ndarray) -> None:
        c = self._cache.setdefault(meta["character_id"], _CharCache())
        vec = normalize(vec).reshape(1, -1)
        if self.dim is None:
            self.dim = vec.shape[1]
        if vec.shape[1] != self.dim:
            log.warning("memory %s embedding dim %d != cache dim %d; not cached", meta["id"],
                        vec.shape[1], self.dim)
            return
        c.metas.append(meta)
        c.mat = vec if c.mat is None else np.vstack([c.mat, vec])

    def _cache_remove(self, character_id: str, mem_id: int) -> None:
        c = self._cache.get(character_id)
        if not c:
            return
        i = c.index_of(mem_id)
        if i < 0:
            return
        c.metas.pop(i)
        c.mat = np.delete(c.mat, i, axis=0) if c.metas else None

    def cache_size(self, character_id: str | None = None) -> int:
        if character_id is not None:
            c = self._cache.get(character_id)
            return len(c.metas) if c else 0
        return sum(len(c.metas) for c in self._cache.values())

    def candidates(self, character_id: str, user_id: int, in_guild: bool) -> tuple[list[dict], np.ndarray | None]:
        """範圍過濾後的 (metas, matrix)。已取代的記憶不在快取內。"""
        c = self._cache.get(character_id)
        if not c or c.mat is None:
            return [], None
        idx = [i for i, m in enumerate(c.metas)
               if m["subject_user_id"] == user_id
               and not (in_guild and m["sensitivity"] == "private")]
        if not idx:
            return [], None
        return [c.metas[i] for i in idx], c.mat[idx]

    def touch_cache(self, character_id: str, mem_id: int, **fields: Any) -> None:
        c = self._cache.get(character_id)
        if not c:
            return
        i = c.index_of(mem_id)
        if i >= 0:
            c.metas[i].update(fields)

    # ---- writes
    async def add(self, *, character_id: str, subject_user_id: int, guild_id: int | None, category: str,
                  content: str, keywords: list[str], importance: int, sensitivity: str, emotion: str,
                  vec: np.ndarray, due_at: float | None = None, followup_question: str | None = None,
                  source: str | None = None) -> int:
        now = self.clock.now()
        vec = normalize(vec)
        mem_id = await self.db.execute(
            "INSERT INTO memories(character_id, subject_user_id, guild_id, category, content, keywords, "
            "importance, sensitivity, emotion, created_at, updated_at, last_accessed_at, access_count, "
            "superseded_by, embedding, embedding_model, due_at, followup_question, followup_done) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,0,NULL,?,?,?,?,0)",
            (character_id, subject_user_id, guild_id, category, content,
             json.dumps(keywords, ensure_ascii=False), int(importance), sensitivity, emotion, now, now, now,
             to_blob(vec), self.embed_model, due_at, followup_question),
        )
        if source and source != "extract":   # memories.source 於 schema v4 加入；舊結構的測試 DB 沒有此欄就略過
            try:
                await self.db.execute("UPDATE memories SET source=? WHERE id=?", (source, mem_id))
            except Exception:
                log.debug("memories.source column missing", exc_info=True)
        self._cache_add({
            "id": mem_id, "character_id": character_id, "subject_user_id": subject_user_id,
            "guild_id": guild_id, "category": category, "content": content, "keywords": list(keywords),
            "importance": int(importance), "sensitivity": sensitivity, "emotion": emotion,
            "created_at": now, "updated_at": now, "last_accessed_at": now, "access_count": 0,
        }, vec)
        return mem_id

    async def supersede(self, old_id: int, new_id: int) -> None:
        row = await self.db.fetchone("SELECT character_id FROM memories WHERE id=?", (old_id,))
        await self.db.execute("UPDATE memories SET superseded_by=?, updated_at=? WHERE id=?",
                              (new_id, self.clock.now(), old_id))
        if row:
            self._cache_remove(row["character_id"], old_id)

    async def bump(self, mem_id: int, importance: int) -> None:
        """DUPLICATE：提高重要度（取較大）、增加 access。"""
        row = await self.db.fetchone("SELECT character_id, importance, access_count FROM memories WHERE id=?",
                                     (mem_id,))
        if not row:
            return
        now = self.clock.now()
        imp = max(int(row["importance"] or 1), int(importance))
        ac = (row["access_count"] or 0) + 1
        await self.db.execute("UPDATE memories SET importance=?, access_count=?, last_accessed_at=?, "
                              "updated_at=? WHERE id=?", (imp, ac, now, now, mem_id))
        self.touch_cache(row["character_id"], mem_id, importance=imp, access_count=ac,
                         last_accessed_at=now, updated_at=now)

    async def record_access(self, character_id: str, mem_ids: list[int]) -> None:
        now = self.clock.now()
        for mid in mem_ids:
            c = self._cache.get(character_id)
            i = c.index_of(mid) if c else -1
            ac = (c.metas[i]["access_count"] + 1) if i >= 0 else None
            if ac is None:
                row = await self.db.fetchone("SELECT access_count FROM memories WHERE id=?", (mid,))
                ac = ((row or {}).get("access_count") or 0) + 1
            await self.db.execute("UPDATE memories SET last_accessed_at=?, access_count=? WHERE id=?",
                                  (now, ac, mid))
            self.touch_cache(character_id, mid, last_accessed_at=now, access_count=ac)

    # ---- audit / user-facing helpers
    async def audit(self, *, character_id: str, user_id: int, memory_id: int, action: str,
                    old_content: str | None = None, new_content: str | None = None,
                    source: str = "extract") -> None:
        """寫一筆 memory_audit；表不存在（舊結構）時靜默略過，絕不讓主流程失敗。"""
        try:
            await self.db.execute(
                "INSERT INTO memory_audit(ts, character_id, user_id, memory_id, action, old_content, "
                "new_content, source) VALUES(?,?,?,?,?,?,?,?)",
                (self.clock.now(), character_id, user_id, memory_id, action, old_content, new_content, source))
        except Exception:
            log.debug("memory_audit write skipped", exc_info=True)

    async def get_memory(self, character_id: str, user_id: int | None, memory_id: int) -> dict | None:
        """user_id=None（owner）可看任何人的；否則只能看自己的。"""
        row = await self.db.fetchone("SELECT * FROM memories WHERE id=? AND character_id=?",
                                     (memory_id, character_id))
        if not row or (user_id is not None and row.get("subject_user_id") != user_id):
            return None
        row.pop("embedding", None)
        return row

    async def source_of(self, memory_id: int) -> str:
        try:
            row = await self.db.fetchone("SELECT source FROM memories WHERE id=?", (memory_id,))
            return str((row or {}).get("source") or "extract")
        except Exception:
            return "extract"

    async def chain_ids(self, memory_id: int) -> list[int]:
        """沿 superseded_by 前後延伸出整條版本鏈（舊→新）。"""
        ids = [memory_id]
        cur = memory_id
        for _ in range(50):   # 往前（誰被它取代）
            row = await self.db.fetchone("SELECT id FROM memories WHERE superseded_by=? ORDER BY id LIMIT 1", (cur,))
            if not row or row["id"] in ids:
                break
            ids.insert(0, row["id"])
            cur = row["id"]
        cur = memory_id
        for _ in range(50):   # 往後
            row = await self.db.fetchone("SELECT superseded_by FROM memories WHERE id=?", (cur,))
            nxt = (row or {}).get("superseded_by")
            if not nxt or nxt <= 0 or nxt in ids:
                break
            ids.append(nxt)
            cur = nxt
        return ids

    async def history(self, character_id: str, user_id: int | None, memory_id: int) -> list[dict]:
        ids = await self.chain_ids(memory_id)
        q = ",".join("?" * len(ids))
        sql = (f"SELECT id, ts, user_id, memory_id, action, old_content, new_content, source FROM memory_audit "
               f"WHERE character_id=? AND memory_id IN ({q})")
        params: list = [character_id, *ids]
        if user_id is not None:
            sql += " AND user_id=?"
            params.append(user_id)
        try:
            return await self.db.fetchall(sql + " ORDER BY id ASC", params)
        except Exception:
            return []

    async def replace_memory(self, old: dict, new_content: str, *, vec: np.ndarray, importance: int,
                             sensitivity: str, source: str, action: str) -> int:
        """以新內容取代 old（供編輯與對話修正共用）：新增 → supersede → 稽核。"""
        new_id = await self.add(
            character_id=old["character_id"], subject_user_id=old["subject_user_id"], guild_id=old.get("guild_id"),
            category=old.get("category") or "fact", content=new_content, keywords=parse_keywords(old.get("keywords")),
            importance=importance, sensitivity=sensitivity, emotion=old.get("emotion") or "", vec=vec, source=source)
        await self.supersede(old["id"], new_id)
        await self.audit(character_id=old["character_id"], user_id=old["subject_user_id"], memory_id=old["id"],
                         action=action, old_content=old.get("content"), new_content=new_content, source=source)
        return new_id

    async def forget(self, character_id: str, user_id: int, memory_id: int) -> bool:
        row = await self.db.fetchone(
            "SELECT id FROM memories WHERE id=? AND character_id=? AND subject_user_id=?",
            (memory_id, character_id, user_id))
        if not row:
            return False
        # 稽核只記「有人忘了這條」，不留內容：使用者要求忘記就不該在稽核表裡留下明文。
        await self.audit(character_id=character_id, user_id=user_id, memory_id=memory_id,
                         action="FORGET", source="forget")
        await self.db.execute("DELETE FROM memories WHERE id=?", (memory_id,))
        self._cache_remove(character_id, memory_id)
        return True

    async def forget_all(self, character_id: str, user_id: int) -> int:
        """只刪 memories（與快取）。core_profiles / diaries / messages 不動。"""
        row = await self.db.fetchone(
            "SELECT COUNT(*) AS c FROM memories WHERE character_id=? AND subject_user_id=?",
            (character_id, user_id))
        n = int((row or {}).get("c") or 0)
        await self.db.execute("DELETE FROM memories WHERE character_id=? AND subject_user_id=?",
                              (character_id, user_id))
        try:   # 稽核表裡這位使用者的記憶內容也一併抹掉
            await self.db.execute("UPDATE memory_audit SET old_content=NULL, new_content=NULL "
                                  "WHERE character_id=? AND user_id=?", (character_id, user_id))
        except Exception:
            log.debug("memory_audit scrub skipped", exc_info=True)
        await self.audit(character_id=character_id, user_id=user_id, memory_id=0, action="FORGET_ALL",
                         source="forget")
        c = self._cache.get(character_id)
        if c:
            keep = [i for i, m in enumerate(c.metas) if m["subject_user_id"] != user_id]
            c.metas = [c.metas[i] for i in keep]
            c.mat = c.mat[keep] if (keep and c.mat is not None) else None
        return n

    async def list_memories(self, character_id: str, user_id: int, limit: int = 30) -> list[dict]:
        return await self.db.fetchall(
            "SELECT id, content, category, importance, created_at FROM memories "
            "WHERE character_id=? AND subject_user_id=? AND superseded_by IS NULL "
            "ORDER BY created_at DESC, id DESC LIMIT ?", (character_id, user_id, int(limit)))

    async def reembed_all(self) -> int:
        """用目前的 embed 模型重算所有 memories 與 diaries。回傳重算筆數（memories + diaries）。"""
        total = 0
        for table, col in (("memories", "content"), ("diaries", "content")):
            rows = await self.db.fetchall(f"SELECT id, {col} AS text FROM {table} ORDER BY id")
            for i in range(0, len(rows), 64):
                chunk = rows[i:i + 64]
                vecs = await self.llm.embed([r["text"] for r in chunk])
                for r, v in zip(chunk, vecs):
                    if table == "memories":
                        await self.db.execute("UPDATE memories SET embedding=?, embedding_model=? WHERE id=?",
                                              (to_blob(normalize(v)), self.embed_model, r["id"]))
                    else:
                        await self.db.execute("UPDATE diaries SET embedding=? WHERE id=?",
                                              (to_blob(normalize(v)), r["id"]))
                    total += 1
        self.dim = None
        await self.load_cache()
        return total
