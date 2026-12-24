import io
import json
from types import SimpleNamespace as NS

import httpx
import pytest
from PIL import Image

from companion.bot import extract_media
from companion.llm import LLM
from companion.vision import Vision, url_allowed

IMG = "https://cdn.discordapp.com/attachments/1/2/a.png"


def png_bytes(color=(200, 30, 30), size=(64, 48)):
    b = io.BytesIO()
    Image.new("RGB", size, color).save(b, "PNG")
    return b.getvalue()


def gif_bytes(n=6, size=(40, 40)):
    frames = [Image.new("RGB", size, (i * 40, 10, 10)) for i in range(n)]
    b = io.BytesIO()
    frames[0].save(b, "GIF", save_all=True, append_images=frames[1:], duration=50, loop=0)
    return b.getvalue()


class Rig:
    def __init__(self, cfg, db, clock, files, reply="一隻貓在睡覺，很放鬆"):
        self.files, self.reply = files, reply
        self.downloads, self.llm_bodies = [], []
        cfg.raw()["vision"] = {"enabled": True, "max_bytes": 100_000, "max_side": 32, "gif_frames": 3,
                               "max_items_per_message": 4, "max_per_day": 60, "timeout_s": 5}
        cfg.raw()["models"]["vision"] = "vis/model"
        self.llm = LLM(cfg, db, clock, transport=httpx.MockTransport(self.or_handler))
        self.vision = Vision(cfg, self.llm, db, clock, transport=httpx.MockTransport(self.dl_handler))

    def or_handler(self, req):
        body = json.loads(req.content)
        self.llm_bodies.append(body)
        if self.reply == "BOOM":
            return httpx.Response(400, json={"error": "bad"})
        return httpx.Response(200, json={"choices": [{"message": {"content": self.reply}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 1e-6}})

    def dl_handler(self, req):
        self.downloads.append(str(req.url))
        data = self.files.get(str(req.url))
        return httpx.Response(200, content=data) if data is not None else httpx.Response(404)


@pytest.fixture
def mk(cfg, db, clock):
    rigs = []
    def f(files, **kw):
        r = Rig(cfg, db, clock, files, **kw); rigs.append(r); return r
    yield f


def item(url=IMG, kind="image", **kw):
    return {"kind": kind, "url": url, "name": "", "content_type": "", "size": 0, **kw}


# ---------- extraction ----------
def fake_msg(content="", attachments=(), stickers=(), embeds=()):
    return NS(content=content, attachments=list(attachments), stickers=list(stickers), embeds=list(embeds))


def test_extract_all_kinds():
    m = fake_msg(
        "hi <:happy:111> <a:dance:222> <:happy:111>",
        attachments=[NS(content_type="image/png", url="https://cdn.discordapp.com/a.png", filename="a.png", size=5),
                     NS(content_type="image/gif", url="https://cdn.discordapp.com/b.gif", filename="b.gif", size=5),
                     NS(content_type="application/pdf", url="https://cdn.discordapp.com/c.pdf", filename="c.pdf", size=5)],
        stickers=[NS(id=9, name="wave", url="https://media.discordapp.net/stickers/9.png", format=NS(value=1)),
                  NS(id=10, name="lot", url="https://x/10.json", format=NS(value=3))],
        embeds=[NS(type="gifv", url="https://tenor.com/view/x", image=None,
                   thumbnail=NS(url="https://media.tenor.com/abc/x.png")),
                NS(type="link", url="https://example.com", image=None, thumbnail=None)])
    media = extract_media(m)
    kinds = [(x["kind"], x.get("name")) for x in media]
    assert ("image", "a.png") in kinds and ("gif", "b.gif") in kinds
    assert not any("c.pdf" == x.get("name") for x in media)
    assert ("sticker", "wave") in kinds and ("sticker", "lot") in kinds
    assert [x for x in media if x["kind"] == "sticker" and x["name"] == "lot"][0]["lottie"]
    emojis = [x for x in media if x["kind"] == "emoji"]
    assert [e["id"] for e in emojis] == ["111", "222"]            # 去重
    assert emojis[0]["url"] == "https://cdn.discordapp.com/emojis/111.png?size=96"
    assert emojis[1]["url"] == "https://cdn.discordapp.com/emojis/222.gif?size=96" and emojis[1]["animated"]
    assert any(x["kind"] == "gif" and "tenor" in x["url"] for x in media)
    assert len([x for x in media if "example.com" in x["url"]]) == 0


# ---------- vision ----------
@pytest.mark.asyncio
async def test_annotate_formats_and_no_preamble(mk):
    r = mk({IMG: png_bytes(), "https://cdn.discordapp.com/emojis/111.png?size=96": png_bytes((0, 255, 0))},
           reply="這張圖片顯示：一隻貓在睡覺")
    out = await r.vision.annotate("看 <:happy:111> 好可愛", [
        item(), item("https://cdn.discordapp.com/emojis/111.png?size=96", "emoji", name="happy", id="111")])
    assert "[圖片：一隻貓在睡覺]" in out
    assert "[表情 :happy:：一隻貓在睡覺]" in out and "<:happy" not in out
    assert out.startswith("看 [表情")
    body = r.llm_bodies[0]
    assert body["model"] == "vis/model" and body["reasoning"] == {"enabled": False}
    parts = body["messages"][0]["content"]
    assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


@pytest.mark.asyncio
async def test_cache_second_identical_image_no_model_call(mk):
    r = mk({IMG: png_bytes(), "https://cdn.discordapp.com/attachments/other.png": png_bytes()})
    await r.vision.annotate("", [item()])
    out = await r.vision.annotate("", [item("https://cdn.discordapp.com/attachments/other.png")])  # 同內容不同網址
    assert len(r.llm_bodies) == 1 and "一隻貓" in out


@pytest.mark.asyncio
async def test_sticker_cache_by_id_skips_download(mk):
    r = mk({IMG: png_bytes()})
    s = item(kind="sticker", name="wave", id=9)
    await r.vision.annotate("", [s])
    out = await r.vision.annotate("", [s])
    assert len(r.llm_bodies) == 1 and len(r.downloads) == 1
    assert out.startswith("[貼圖「wave」：")


@pytest.mark.asyncio
async def test_gif_frame_sampling(mk):
    url = "https://media.tenor.com/x.gif"
    r = mk({url: gif_bytes(6)})
    out = await r.vision.annotate("", [item(url, "gif")])
    assert out.startswith("[GIF：")
    parts = r.llm_bodies[0]["messages"][0]["content"]
    assert len([p for p in parts if p["type"] == "image_url"]) == 3
    # 縮圖
    import base64
    d = parts[1]["image_url"]["url"].split(",", 1)[1]
    assert max(Image.open(io.BytesIO(base64.b64decode(d))).size) <= 32


@pytest.mark.asyncio
async def test_size_cap_falls_back(mk):
    r = mk({IMG: b"x" * 200_000})
    out = await r.vision.annotate("", [item()])
    assert out == "[圖片：（看不清楚）]" and not r.llm_bodies


def test_private_urls_refused():
    for u in ("http://cdn.discordapp.com/a.png", "https://127.0.0.1/a.png", "https://localhost/a.png",
              "https://10.0.0.5/a.png", "https://192.168.1.1/a.png", "https://[::1]/a.png", "ftp://x/a.png",
              "https://169.254.169.254/x"):
        assert not url_allowed(u), u
    assert url_allowed("https://cdn.discordapp.com/a.png")


@pytest.mark.asyncio
async def test_private_ip_not_downloaded(mk):
    r = mk({})
    out = await r.vision.annotate("", [item("https://127.0.0.1/a.png")])
    assert not r.downloads and "看不清楚" in out


@pytest.mark.asyncio
async def test_daily_cap(mk, cfg, db, clock):
    r = mk({IMG: png_bytes(), "https://cdn.discordapp.com/b.png": png_bytes((1, 2, 3))})
    r.vision.max_per_day = 1
    first = await r.vision.annotate("", [item()])
    second = await r.vision.annotate("", [item("https://cdn.discordapp.com/b.png")])
    assert "一隻貓" in first and "看不清楚" in second and len(r.llm_bodies) == 1
    assert "一隻貓" in await r.vision.annotate("", [item()])   # 快取不受上限影響


@pytest.mark.asyncio
async def test_max_items_per_message(mk):
    files = {f"https://cdn.discordapp.com/{i}.png": png_bytes((i, i, i)) for i in range(6)}
    r = mk(files)
    out = await r.vision.annotate("", [item(u) for u in files])
    assert len(r.llm_bodies) == 4 and out.count("看不清楚") == 2


@pytest.mark.asyncio
async def test_lottie_no_model_call(mk):
    r = mk({})
    out = await r.vision.annotate("", [item(kind="sticker", name="跳舞", id=3, lottie=True)])
    assert out == "[貼圖「跳舞」]" and not r.llm_bodies and not r.downloads


@pytest.mark.asyncio
async def test_failures_never_raise(mk):
    r = mk({IMG: png_bytes()}, reply="BOOM")
    assert await r.vision.annotate("嗨", [item()]) == "嗨 [圖片：（看不清楚）]"
    r2 = mk({IMG: b"not an image"})
    assert "看不清楚" in await r2.vision.annotate("", [item()])
    r3 = mk({})   # 404
    assert "看不清楚" in await r3.vision.annotate("", [item()])


# ---------- bot integration ----------
def _bot_pieces():
    from tests.test_discord_layer import make_ctx, make_bot, make_message
    return make_ctx, make_bot, make_message


class SpyVision:
    enabled = True
    def __init__(self): self.calls = []
    async def annotate(self, text, media):
        self.calls.append((text, media)); return (text + " [圖片：貓]").strip()


@pytest.mark.asyncio
async def test_media_only_dm_reaches_pipeline_annotated(monkeypatch):
    import sys, types
    mod = types.ModuleType("companion.memory.store")
    async def lm(db, clock, **kw): return 1
    mod.log_message = lm
    monkeypatch.setitem(sys.modules, "companion.memory.store", mod)
    make_ctx, make_bot, make_message = _bot_pieces()
    ctx = make_ctx(users=[5]); ctx.vision = SpyVision()
    bot = make_bot(ctx)
    msg = make_message(5, "")
    msg.attachments = [NS(content_type="image/png", url=IMG, filename="a.png", size=3)]
    assert await bot.handle_message(msg) == "queued"
    _, m, cb = bot.debouncer.items[0]
    assert m.content == "[圖片：貓]" and m.annotated and m.attachments == 1 and m.media
    await cb([m])
    assert ctx.pipeline.calls[0][0] == "respond"
    assert len(ctx.vision.calls) == 1


@pytest.mark.asyncio
async def test_non_allowlisted_media_never_downloaded(monkeypatch):
    import sys, types
    logged = []
    mod = types.ModuleType("companion.memory.store")
    async def lm(db, clock, **kw): logged.append(kw); return 1
    mod.log_message = lm
    monkeypatch.setitem(sys.modules, "companion.memory.store", mod)
    make_ctx, make_bot, make_message = _bot_pieces()
    ctx = make_ctx(guilds=[9]); ctx.vision = SpyVision()
    bot = make_bot(ctx)
    msg = make_message(77, "看", guild=9)
    msg.attachments = [NS(content_type="image/png", url=IMG, filename="a.png", size=3)]
    assert await bot.handle_message(msg) == "logged_other"
    assert not ctx.vision.calls and logged[0]["content"] == "看 [圖片]"
    # 白名單者但未被叫 / 頻道未開放插話 → 只留佔位符
    ctx2 = make_ctx(users=[5], guilds=[9]); ctx2.vision = SpyVision()
    bot2 = make_bot(ctx2)
    msg2 = make_message(5, "閒聊", guild=9); msg2.attachments = msg.attachments
    assert await bot2.handle_message(msg2) == "context_only"
    assert not ctx2.vision.calls
