"""/debug about：用真實的 DB / 作息 / 狀態引擎跑一次報告與圖表（不連 Discord、不呼叫模型）。"""
import io
import os
import random

import pytest

from companion.access import Access
from companion.clock import Clock
from companion.config import load_characters, load_config
from companion.db import DB
from companion.debug_report import _nice, collect, render_chart, render_text
from companion.state.engine import StateEngine
from companion.state.relationship import RelationshipStore
from companion.state.schedule import Scheduler
from companion.types import AppContext

OWNER = 4242


async def _ctx(tmp_path, monkeypatch):
    monkeypatch.setenv("OWNER_ID", str(OWNER))
    cfg = load_config()
    cfg.raw()["paths"]["db"] = str(tmp_path / "t.db")
    chars = load_characters(cfg)
    clock = Clock()
    db = await DB.open(cfg.paths.db)
    access = Access(cfg, db, OWNER)
    await access.load()
    sched = Scheduler(db, clock, lambda s: random.Random(s))
    ctx = AppContext(cfg=cfg, db=db, llm=None, clock=clock, rng=random.Random(1), access=access,
                     state=StateEngine(db, clock, random.Random(2), sched),
                     rel=RelationshipStore(db, clock), sched=sched, mem=None, characters=chars)
    return ctx, chars


@pytest.mark.asyncio
@pytest.mark.parametrize("cid", ["xiaoyu", "ahqing"])
async def test_debug_about_report(tmp_path, monkeypatch, cid):
    ctx, chars = await _ctx(tmp_path, monkeypatch)
    char = chars[cid]
    now = ctx.clock.now()
    for k in range(3):     # 一點花費紀錄
        await ctx.db.execute("INSERT INTO usage_log(ts,character_id,purpose,model,prompt_tokens,completion_tokens,cost)"
                             " VALUES(?,?,?,?,?,?,?)", (now - k * 86400, cid, "chat", "m", 100, 20, 0.01 * (k + 1)))
    await ctx.rel.set_dm_channel(cid, OWNER, 555)
    await ctx.db.execute("UPDATE relationships SET longing=0.7, affection=55 WHERE character_id=? AND user_id=?",
                         (cid, OWNER))

    d = await collect(ctx, char, OWNER)
    tl = d["timeline"]
    assert len(tl) == 49 and tl[0]["label"] and d["state"]["energy"] >= 0
    assert all(0.0 <= r["p_hour"] <= 1.0 for r in tl)
    assert any(r["asleep"] for r in tl), "24 小時內應該有睡覺時段"
    assert any(not r["asleep"] for r in tl)
    assert d["proactive"]["dm_known"] and d["proactive"]["allowed"]
    assert 0 <= d["proactive"]["expected_24h"] <= d["proactive"]["max_day"]
    assert abs(d["cost"]["today"] - 0.01) < 1e-9 and len(d["cost"]["days"]) == 14

    text = render_text(d)
    assert "角色狀態" in text and "預估" in text and len(text) < 4000
    # 23 個狀態都在，時間軸也有細部狀態
    from companion.state.engine import EXTRA_DIMS
    assert set(EXTRA_DIMS) <= set(d["state"]) and len(d["state"]) == 23
    assert all(0.0 <= r[k] <= 1.0 for r in tl for k in EXTRA_DIMS)
    assert "身體" in text and "情緒" in text and "其他" in text and "`餓" in text and "專注" in text

    png = render_chart(d)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    from PIL import Image
    im = Image.open(io.BytesIO(png))
    assert im.size[0] == 1000
    out = os.environ.get("DEBUG_ABOUT_PNG")
    if out:
        with open(out.replace(".png", f"_{cid}.png"), "wb") as f:
            f.write(png)
    await ctx.db.close()


@pytest.mark.asyncio
async def test_debug_about_blocked_user(tmp_path, monkeypatch):
    ctx, chars = await _ctx(tmp_path, monkeypatch)
    d = await collect(ctx, chars["xiaoyu"], 999)      # 不在白名單、沒私訊過
    assert not d["proactive"]["allowed"] and not d["proactive"]["dm_known"]
    assert "不會發" in render_text(d)
    render_chart(d)
    await ctx.db.close()


def test_render_chart_detail_panel_from_minimal_data():
    """細部狀態欄位缺漏（舊資料）也能畫，且多了一個面板（圖變高）。"""
    from datetime import timezone
    now = 1_800_000_000.0
    tl = [{"t": now + i * 1800, "hour": 0, "label": "00:00", "activity": "free", "act_label": "",
           "mood": 0.1, "energy": 0.6, "social": 0.5, "reply_median_min": 1.0, "asleep": False,
           "p_late": 0.1, "p_tick": 0.01, "p_hour": 0.1} for i in range(49)]
    d = {"_tz": timezone.utc, "timeline": tl, "proactive": {"allowed": True, "on": True, "dm_known": True},
         "cost": {"days": [{"label": "01-01", "cost": 0.0, "calls": 0}], "budget": 0.5}}
    from PIL import Image
    im = Image.open(io.BytesIO(render_chart(d)))
    assert im.size[0] == 1000 and im.size[1] > 1200


def test_nice_axis():
    assert _nice(0.37) == 0.5 and _nice(3) == 5 and _nice(0.012) == 0.02 and _nice(0.8, pct=True) == 1.0


class _Resp:
    def __init__(self):
        self.sent, self.deferred = [], False

    async def send_message(self, text, ephemeral=False, **kw):
        self.sent.append((text, ephemeral, kw))

    async def defer(self, ephemeral=False, thinking=False):
        self.deferred = ephemeral


class _Follow:
    def __init__(self):
        self.sent = []

    async def send(self, content=None, **kw):
        self.sent.append((content, kw))


@pytest.mark.asyncio
async def test_debug_about_command(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from companion.bot import CharacterBot
    ctx, chars = await _ctx(tmp_path, monkeypatch)
    bot = CharacterBot(ctx, chars["xiaoyu"], debouncer=NS(submit=None))
    c = bot.tree.get_command("debug").get_command("about")

    i = NS(user=NS(id=5), guild=None, channel=NS(id=1), response=_Resp(), followup=_Follow())
    await c.callback(i, None)                                  # 非 owner
    assert "管理員" in i.response.sent[0][0] and not i.followup.sent

    i = NS(user=NS(id=OWNER), guild=None, channel=NS(id=1), response=_Resp(), followup=_Follow())
    await c.callback(i, None)
    assert i.response.deferred is True
    content, kw = i.followup.sent[0]
    assert kw["ephemeral"] is True and "角色狀態" in kw["embed"].description
    assert kw["file"].filename == "about.png" and kw["embed"].image.url == "attachment://about.png"
    await ctx.db.close()
