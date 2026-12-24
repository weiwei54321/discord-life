"""端對端：真實的 DB/LLM/state/memory/pipeline，只把 OpenRouter 換成假傳輸層。"""
import json
import random
import hashlib

import httpx
import numpy as np
import pytest

from companion.types import AppContext, Msg
from companion.config import load_config, load_characters
from companion.clock import Clock
from companion.db import DB
from companion.llm import LLM
from companion.access import Access
from companion.state.engine import StateEngine
from companion.state.relationship import RelationshipStore
from companion.state.schedule import Scheduler
from companion.memory import MemorySystem
from companion.pipeline import Pipeline

OWNER = 4242
calls = []


def _vec(text: str, dim=1024):
    v = np.zeros(dim, dtype=np.float32)
    for i, ch in enumerate(text):
        h = int(hashlib.md5(ch.encode()).hexdigest(), 16)
        v[h % dim] += 1.0
    n = np.linalg.norm(v) or 1.0
    return (v / n).tolist()


def handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    if request.url.path.endswith("/embeddings"):
        inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
        data = [{"index": i, "embedding": _vec(t)} for i, t in enumerate(inputs)]
        return httpx.Response(200, json={"data": data, "model": body["model"], "usage": {"prompt_tokens": 5, "cost": 1e-7}})
    rf = body.get("response_format") or {}
    calls.append(rf.get("json_schema", {}).get("name") or "chat")
    props = (rf.get("json_schema", {}).get("schema") or {}).get("properties", {})
    if "reply_need" in props:      # appraisal
        out = {"reply_need": "normal", "react_emoji": "", "valence_impact": 0.2, "intensity": 0.4,
               "user_emotion": "疲倦", "distress_level": 0.0, "affection_delta": 0.5,
               "retrieval_query": "最近很累 胃食道逆流 咖啡", "needs_tool": False, "topics": ["累"]}
        text = json.dumps(out)
    elif props:                    # extraction / merge / profile / diary
        text = json.dumps({"items": [{"content": "使用者最近胃食道逆流，醫生交代不能喝咖啡", "category": "fact",
                                      "importance": 4, "sensitivity": "normal", "keywords": ["咖啡", "胃食道逆流"],
                                      "emotion": "", "follow_up": None}]}) if "items" in props else json.dumps(
            {k: ("x" if v.get("type") == "string" else None) for k, v in props.items()})
    else:
        text = "辛苦啦\n今天先別碰咖啡吧"
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                                     "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.0001}})


class Sender:
    def __init__(self):
        self.sent = []
    async def show_typing(self, seconds): pass
    async def send(self, text, *, reply_to=None):
        self.sent.append(text); return len(self.sent)
    async def edit(self, msg_id, text): self.sent[msg_id - 1] = text
    async def delete(self, msg_id): self.__dict__.setdefault("deleted", []).append(msg_id)
    async def react(self, msg_id, emoji): self.sent.append(f"<react {emoji}>")
    def interrupted(self): return False


@pytest.mark.asyncio
async def test_full_reply_flow(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setenv("OWNER_ID", str(OWNER))
    cfg = load_config()
    cfg.raw()["paths"]["db"] = str(tmp_path / "t.db")
    cfg.raw()["paths"]["sandbox"] = str(tmp_path / "sb")
    cfg.raw()["behavior"]["timing"]["late_enabled"] = False   # 這個測試要求每則都立刻回
    chars = load_characters(cfg)
    char = chars["xiaoyu"]
    clock = Clock(speed=10000.0)   # 讓延遲秒睡
    rng = random.Random(1)
    db = await DB.open(cfg.paths.db)
    llm = LLM(cfg, db, clock, transport=httpx.MockTransport(handler))
    access = Access(cfg, db, OWNER); await access.load()
    sched = Scheduler(db, clock, lambda s: random.Random(s))
    state = StateEngine(db, clock, rng, sched)
    rel = RelationshipStore(db, clock)
    mem = MemorySystem(db, llm, clock, rng, cfg); await mem.start()
    ctx = AppContext(cfg=cfg, db=db, llm=llm, clock=clock, rng=rng, access=access, state=state,
                     rel=rel, sched=sched, mem=mem, characters=chars)
    ctx.pipeline = Pipeline(ctx)

    # 強制角色醒著，避免依測試當下時間落在睡眠時段
    from companion.types import Activity
    async def awake(c, at=None):
        return Activity(name="free", availability=1.0, until=clock.now() + 3600, presence="online", label="在家")
    sched.current_activity = awake

    now = clock.now()
    for i in range(10):
        m = Msg(discord_id=1000 + i, channel_id=OWNER, guild_id=None, author_id=OWNER, author_name="我",
                content="我最近胃食道逆流，醫生說不能喝咖啡" if i == 0 else f"今天好累喔 {i}", created_at=now + i, is_dm=True, mentioned=True)
        s = Sender()
        await ctx.pipeline.respond(char, [m], s)
        assert s.sent, "每則訊息都應該有回覆"
        assert all("根據" not in b and "紀錄" not in b for b in s.sent)

    import asyncio
    for _ in range(50):
        if await db.fetchone("SELECT 1 FROM memories"):
            break
        await asyncio.sleep(0.1)
    mems = await db.fetchall("SELECT content FROM memories")
    assert mems and any("咖啡" in r["content"] for r in mems), "背景提煉應該寫入記憶"
    recalled = await mem.recall(char, OWNER, "晚上想喝咖啡提神", in_guild=False)
    assert any("咖啡" in r for r in recalled), "之後應能檢索到"
    await mem.stop()
    rows =await db.fetchall("SELECT role FROM messages")
    assert {r["role"] for r in rows} >= {"user", "assistant"}
    assert await db.fetchone("SELECT COUNT(*) c FROM usage_log WHERE cost>0")
    st = await state.get(char)
    assert -1 <= st.mood <= 1
    await llm.aclose(); await db.close()
