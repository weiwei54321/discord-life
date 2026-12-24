"""核心潛意識檔：每個 角色×使用者 一份，≤800 字，每天由 old profile + 重要記憶重寫。"""
from __future__ import annotations

import logging
from datetime import datetime

from companion.types import Obj

from .store import MemoryStore, cfg_tz, reasoning_cfg

log = logging.getLogger(__name__)

MAX_CHARS = 800
PROFILE_SCHEMA = {
    "type": "object",
    "properties": {"profile": {"type": "string"}},
    "required": ["profile"],
    "additionalProperties": False,
}
PROFILE_SYSTEM = """你在替「{name}」維護她對「{user}」的核心印象檔（只有她自己看得到，是她的直覺式認識，不是資料庫）。
根據舊檔與近期記憶，重寫一份新的，繁體中文，{limit} 字以內，用「他」稱呼對方，條列或短段落皆可。
內容：對方是怎樣的人、重要的事實與關係、偏好與雷點、彼此相處的默契與梗、需要小心的地方。
規則：保留舊檔仍然成立的重點；被新記憶推翻的就改掉；瑣事捨棄；不要寫隱私細節（健康、感情、財務等具體內容只可寫「有些事他不太想談」這種程度）。
輸出 JSON：{{"profile": "..."}}"""


class ProfileBuilder:
    def __init__(self, store: MemoryStore, llm, clock, cfg) -> None:
        self.store, self.llm, self.clock, self.cfg = store, llm, clock, cfg

    async def get(self, char_id: str, user_id: int) -> str:
        row = await self.store.db.fetchone(
            "SELECT content FROM core_profiles WHERE character_id=? AND user_id=?", (char_id, user_id))
        return (row or {}).get("content") or ""

    async def rewrite(self, char: Obj, user_id: int) -> bool:
        """回傳是否有更新。只用 sensitivity='normal' 的記憶（核心檔在伺服器也會注入，避免洩漏私密內容）。"""
        db = self.store.db
        mems = await db.fetchall(
            "SELECT content, importance, created_at FROM memories WHERE character_id=? AND subject_user_id=? "
            "AND superseded_by IS NULL AND sensitivity='normal' AND category!='self' AND importance>=3 "
            "ORDER BY importance DESC, created_at DESC LIMIT 40", (char.id, user_id))
        if not mems:
            return False
        old = await self.get(char.id, user_id)
        tz = cfg_tz(self.cfg)
        lines = "\n".join(
            f"- ({datetime.fromtimestamp(m['created_at'], tz):%Y-%m-%d}) {m['content']}" for m in mems)
        user = "對方"
        data = await self.llm.chat_json(
            [{"role": "system", "content": PROFILE_SYSTEM.format(name=char.get("name", char.id),
                                                                  user=user, limit=MAX_CHARS)},
             {"role": "user", "content": f"舊的印象檔：\n{old or '（還沒有）'}\n\n近期與重要的記憶：\n{lines}"}],
            PROFILE_SCHEMA, purpose="profile", character_id=char.id,
            reasoning=reasoning_cfg(self.cfg, "utility"))
        text = str((data or {}).get("profile") or "").strip()
        if not text:
            return False
        text = text[:MAX_CHARS]
        await db.execute(
            "INSERT INTO core_profiles(character_id, user_id, content, updated_at) VALUES(?,?,?,?) "
            "ON CONFLICT(character_id, user_id) DO UPDATE SET content=excluded.content, "
            "updated_at=excluded.updated_at", (char.id, user_id, text, self.clock.now()))
        return True
