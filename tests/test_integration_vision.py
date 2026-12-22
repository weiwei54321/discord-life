"""真實 Pipeline + 真實 Vision + 假傳輸層：只傳圖片的 DM 也會被回覆，標籤進 DB，主模型看不到 image_url。"""
import io
import json
import random
from types import SimpleNamespace as NS

import httpx
import pytest
from PIL import Image

from companion.access import Access
from companion.bot import CharacterBot
from companion.clock import Clock
from companion.config import load_config, load_characters
from companion.db import DB
from companion.llm import LLM
from companion.memory import MemorySystem
from companion.pipeline import Pipeline
from companion.state.engine import StateEngine
from companion.state.relationship import RelationshipStore
from companion.state.schedule import Scheduler
from companion.types import Activity, AppContext
from companion.vision import Vision
from tests.test_integration_e2e import Sender, _vec

OWNER = 4242
URL = "https://cdn.discordapp.com/attachments/1/2/cat.png"


@pytest.mark.asyncio
async def test_image_only_dm(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.setenv("OWNER_ID", str(OWNER))
    cfg = load_config()
    cfg.raw()["paths"]["db"] = str(tmp_path / "t.db")
    cfg.raw()["paths"]["sandbox"] = str(tmp_path / "sb")
    cfg.raw()["behavior"]["debounce_s"] = 0.0
    chars = load_characters(cfg)
    char = chars["xiaoyu"]
    seen = []

    def or_handler(req: httpx.Request):
        body = json.loads(req.content)
        if req.url.path.endswith("/embeddings"):
            ins = body["input"]
            return httpx.Response(200, json={"data": [{"index": i, "embedding": _vec(t)} for i, t in enumerate(ins)],
                                             "usage": {}})
        seen.append(body)
        has_img = any(isinstance(m.get("content"), list) for m in body["messages"])
        rf = (body.get("response_format") or {}).get("json_schema", {})
        props = (rf.get("schema") or {}).get("properties", {})
        if has_img:
            text = "一隻橘貓趴在窗邊曬太陽"
        elif "reply_need" in props:
            text = json.dumps({"reply_need": "short", "react_emoji": "", "valence_impact": 0.1, "intensity": 0.1,
                               "user_emotion": "開心", "distress_level": 0, "affection_delta": 0,
                               "retrieval_query": "貓", "needs_tool": False, "topics": ["貓"]})
        elif props:
            text = json.dumps({k: ([] if v.get("type") == "array" else "x") for k, v in props.items()})
        else:
            text = "好可愛喔"
        return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 5, "completion_tokens": 5, "cost": 1e-6}})

    def dl_handler(req):
        b = io.BytesIO(); Image.new("RGB", (50, 50), (250, 150, 20)).save(b, "PNG")
        return httpx.Response(200, content=b.getvalue())

    clock = Clock(speed=10000.0)
    rng = random.Random(1)
    db = await DB.open(cfg.paths.db)
    llm = LLM(cfg, db, clock, transport=httpx.MockTransport(or_handler))
    access = Access(cfg, db, OWNER); await access.load()
    sched = Scheduler(db, clock, lambda s: random.Random(s))
    async def awake(c, at=None):
        return Activity(name="free", availability=1.0, until=clock.now() + 3600, presence="online", label="在家")
    sched.current_activity = awake
    mem = MemorySystem(db, llm, clock, rng, cfg); await mem.start()
    ctx = AppContext(cfg=cfg, db=db, llm=llm, clock=clock, rng=rng, access=access,
                     state=StateEngine(db, clock, rng, sched), rel=RelationshipStore(db, clock),
                     sched=sched, mem=mem, characters=chars)
    ctx.pipeline = Pipeline(ctx)
    ctx.vision = Vision(cfg, llm, db, clock, transport=httpx.MockTransport(dl_handler))

    sender = Sender()
    bot = CharacterBot(ctx, char, register_commands=False)
    bot._connection.user = NS(id=999)
    async def fake_batch(batch):   # 直接用 Debouncer 的行為：呼叫 pipeline（不碰 discord channel）
        await ctx.pipeline.respond(char, batch, sender)
    class Deb:
        async def submit(self, key, msg, on_batch): await fake_batch([msg])
    bot.debouncer = Deb()

    message = NS(id=77, author=NS(id=OWNER, bot=False, display_name="我"), content="",
                 channel=NS(id=OWNER), guild=None, mentions=[], reference=None, stickers=[], embeds=[],
                 attachments=[NS(content_type="image/png", url=URL, filename="cat.png", size=100)])
    assert await bot.handle_message(message) == "queued"

    assert sender.sent, "只有圖片也要回覆"
    row = await db.fetchone("SELECT content FROM messages WHERE role='user'")
    assert row["content"] == "[圖片：一隻橘貓趴在窗邊曬太陽]"
    vision_calls = [b for b in seen if any(isinstance(m.get("content"), list) for m in b["messages"])]
    assert len(vision_calls) == 1 and vision_calls[0]["model"] == str(cfg.models.vision)
    for b in seen:
        if b in vision_calls:
            continue
        assert "image_url" not in json.dumps(b["messages"]), "主模型/評估不得收到圖片"
        assert b["model"] != str(cfg.models.vision) or str(cfg.models.vision) == str(cfg.models.chat)
    chat_req = [b for b in seen if "response_format" not in b and b not in vision_calls]
    assert chat_req and "[圖片：一隻橘貓趴在窗邊曬太陽]" in json.dumps(chat_req[-1]["messages"], ensure_ascii=False)
    assert await db.fetchone("SELECT 1 FROM usage_log WHERE purpose='reply_vision'")
    await mem.stop(); await llm.aclose(); await ctx.vision.aclose(); await db.close()
