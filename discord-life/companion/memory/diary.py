"""第一人稱日記（每天）與週回憶錄（週日）。日記附 embedding。"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

from companion.types import Obj

from .store import MemoryStore, cfg_tz, normalize, reasoning_cfg, to_blob

log = logging.getLogger(__name__)

DIARY_SCHEMA = {
    "type": "object",
    "properties": {"diary": {"type": "string"}},
    "required": ["diary"],
    "additionalProperties": False,
}
DAY_SYSTEM = """你是「{name}」，現在要寫今天的日記，第一人稱，繁體中文，口語、真實、帶情緒，150 字以內。
素材是今天你和「{user}」的對話與你記住的事。只寫你真的會在意的片段與感受，不要流水帳。
涉及隱私的事（健康、感情、財務等）只寫自己的感受，不寫具體細節。
輸出 JSON：{{"diary": "..."}}"""
WEEK_SYSTEM = """你是「{name}」，要為這週寫一篇回憶錄，第一人稱，繁體中文，口語，250 字以內。
素材是這週每天的日記。整理成你對這週與「{user}」相處的整體感受、印象深刻的事、之後想做的事。隱私細節只寫感受。
輸出 JSON：{{"diary": "..."}}"""


class DiaryWriter:
    def __init__(self, store: MemoryStore, llm, clock, cfg) -> None:
        self.store, self.llm, self.clock, self.cfg = store, llm, clock, cfg

    async def latest(self, char_id: str, user_id: int, max_chars: int = 300) -> str:
        row = await self.store.db.fetchone(
            "SELECT content FROM diaries WHERE character_id=? AND user_id=? "
            "ORDER BY created_at DESC, id DESC LIMIT 1", (char_id, user_id))
        text = (row or {}).get("content") or ""
        return text[:max_chars]

    def _day_window(self) -> tuple[float, float, datetime]:
        """「當日」= (現在-3 小時) 所在的本地日；這樣凌晨入睡仍算前一天。"""
        tz = cfg_tz(self.cfg)
        ref = datetime.fromtimestamp(self.clock.now(), tz) - timedelta(hours=3)
        start = ref.replace(hour=0, minute=0, second=0, microsecond=0)
        end = start + timedelta(days=1)
        return start.timestamp(), end.timestamp(), start

    async def _exists(self, char_id, user_id, period, start_at) -> bool:
        r = await self.store.db.fetchone(
            "SELECT id FROM diaries WHERE character_id=? AND user_id=? AND period=? AND start_at=?",
            (char_id, user_id, period, start_at))
        return bool(r)

    async def _save(self, char: Obj, user_id: int, period: str, start_at: float, end_at: float, text: str) -> None:
        vec = (await self.llm.embed([text]))[0]
        await self.store.db.execute(
            "INSERT INTO diaries(character_id, user_id, period, start_at, end_at, content, embedding, created_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (char.id, user_id, period, start_at, end_at, text, to_blob(normalize(vec)), self.clock.now()))

    async def write_day(self, char: Obj, user_id: int) -> bool:
        start, end, _ = self._day_window()
        if await self._exists(char.id, user_id, "day", start):
            return False
        db = self.store.db
        msgs = await db.fetchall(
            "SELECT role, content FROM messages WHERE character_id=? AND scope_key=? AND created_at>=? "
            "AND created_at<? ORDER BY id ASC LIMIT 80", (char.id, f"dm:{user_id}", start, end))
        mems = await db.fetchall(
            "SELECT content FROM memories WHERE character_id=? AND subject_user_id=? AND created_at>=? "
            "AND created_at<? ORDER BY importance DESC LIMIT 15", (char.id, user_id, start, end))
        if not msgs and not mems:
            return False
        name = char.get("name", char.id)
        talk = "\n".join(f"{'我' if m['role'] == 'assistant' else '他'}：{(m['content'] or '')[:120]}" for m in msgs)
        mem_txt = "\n".join(f"- {m['content']}" for m in mems)
        arc_line = ""
        try:   # 劇情弧：日記可以提到最近的生活背景（例如趕案子）
            from companion.state.arcs import arc_diary_context
            arc_line = await arc_diary_context(db, char, self.clock.now())
        except Exception:
            arc_line = ""
        data = await self.llm.chat_json(
            [{"role": "system", "content": DAY_SYSTEM.format(name=name, user="他")},
             {"role": "user", "content": f"今天的對話：\n{talk or '（沒有私訊）'}\n\n今天記住的事：\n{mem_txt or '（無）'}"
                                         + (f"\n\n你最近的生活背景：{arc_line}" if arc_line else "")}],
            DIARY_SCHEMA, purpose="diary", character_id=char.id, reasoning=reasoning_cfg(self.cfg, "utility"))
        text = str((data or {}).get("diary") or "").strip()
        if not text:
            return False
        await self._save(char, user_id, "day", start, end, text)
        return True

    async def write_week(self, char: Obj, user_id: int) -> bool:
        """僅在「當日」為週日時寫；彙整過去七天的日記。"""
        start, end, start_dt = self._day_window()
        if start_dt.weekday() != 6:
            return False
        wk_start = (start_dt - timedelta(days=6)).timestamp()
        if await self._exists(char.id, user_id, "week", wk_start):
            return False
        rows = await self.store.db.fetchall(
            "SELECT start_at, content FROM diaries WHERE character_id=? AND user_id=? AND period='day' "
            "AND start_at>=? AND start_at<? ORDER BY start_at", (char.id, user_id, wk_start, end))
        if not rows:
            return False
        tz = cfg_tz(self.cfg)
        body = "\n".join(f"{datetime.fromtimestamp(r['start_at'], tz):%m/%d}：{r['content']}" for r in rows)
        data = await self.llm.chat_json(
            [{"role": "system", "content": WEEK_SYSTEM.format(name=char.get("name", char.id), user="他")},
             {"role": "user", "content": body}],
            DIARY_SCHEMA, purpose="memoir", character_id=char.id, reasoning=reasoning_cfg(self.cfg, "utility"))
        text = str((data or {}).get("diary") or "").strip()
        if not text:
            return False
        await self._save(char, user_id, "week", wk_start, end, text)
        return True
