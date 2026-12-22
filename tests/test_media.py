import io
import json
import os
import random
from types import SimpleNamespace as NS

import httpx
import numpy as np
import pytest
import yaml

from companion.media import MediaService
from companion.media import markers as mk
from companion.media import tenor
from companion.types import Appraisal, CharacterState, Obj, Relationship
from companion.vision import split_category

MEDIA_CFG = {"enabled": True, "base_rate": 1.0, "cooldown_min": 8, "max_per_hour": 6, "candidates": 3,
             "dm_custom_emoji": True, "reuse_user_media": True, "reuse_user_media_allow_people": False,
             "max_store_mb": 200, "max_file_mb": 8, "tenor": {"enabled": True, "contentfilter": "medium", "limit": 4}}


class ZeroRng(random.Random):
    def random(self):
        return 0.0


class OneRng(random.Random):
    def random(self):
        return 0.999999


def make_cfg(tmp_path, **over):
    m = dict(MEDIA_CFG)
    m.update(over)
    return Obj({"media": m, "paths": {"media": str(tmp_path / "media"), "media_store": str(tmp_path / "store")}})


class FakeVision:
    enabled = True

    def __init__(self, cat="梗圖/貼圖", desc="一隻貓"):
        self.cat, self.desc = cat, desc

    async def describe_bytes(self, data, kind="image", context_text=""):
        return self.desc, self.cat


class FakeAccess:
    def __init__(self, guilds=(9,), users=(5,)):
        self.g, self.u = set(guilds), set(users)

    def guild_allowed(self, g):
        return g in self.g

    def user_allowed(self, u, g=None):
        return u in self.u


def png(color, noise=False):
    from PIL import Image
    im = Image.new("RGB", (24, 24), color)
    if noise:
        r = random.Random(sum(color))
        im.putdata([(r.randrange(256), r.randrange(256), r.randrange(256)) for _ in range(24 * 24)])
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def cdn(images):
    def handler(req: httpx.Request):
        data = images.get(req.url.path)
        return httpx.Response(200, content=data) if data else httpx.Response(404)
    return httpx.MockTransport(handler)


def make_client(emojis=(), stickers=(), gid=9):
    g = NS(id=gid, emojis=list(emojis), stickers=list(stickers))
    return NS(guilds=[g], get_guild=lambda i: g if i == gid else None)


EMOJI = NS(id=1, name="happy", available=True, animated=False, url="")
STICKER = NS(id=2, name="wave", format=NS(value=1), url="")
CHAR = Obj({"id": "c1", "name": "小雨", "media": {"favorite_tags": ["貓"]}})
STATE = CharacterState("c1", mood=0.2, energy=0.8)
REL = Relationship("c1", 5, affection=60)


def mk_service(tmp_path, db, clock, llm, rng=None, vision=None, access=None, transport=None, **over):
    return MediaService(make_cfg(tmp_path, **over), db, llm, clock, rng or ZeroRng(), vision=vision,
                        access=access, transport=transport, root="")


# ---------------------------------------------------------------- markers
def test_strip_and_validate_markers():
    items = [{"kind": "sticker", "id": "s2", "name": "wave", "description": "wave"},
             {"kind": "library", "id": "L1", "name": "cat", "description": "貓"}]
    clean, found = mk.strip_markers("好啊\n[[貼圖:wave]]\n[[亂寫:x]] 還有 [貼圖：舊的] 和 [[貼圖:")
    assert "[[" not in clean and "[貼圖" not in clean and clean.startswith("好啊")
    assert mk.pick_valid(found, items, False)["id"] == "s2"
    # 不在候選內一律拒絕；gif 未提供時拒絕
    _, f2 = mk.strip_markers("[[貼圖:hack]]\n[[圖庫:L9]]\n[[gif:開心]]")
    assert mk.pick_valid(f2, items, False) is None
    assert mk.pick_valid(f2, items, True) == {"kind": "gif", "name": "開心"}
    _, f3 = mk.strip_markers("[[圖庫:L1]]")
    assert mk.pick_valid(f3, items, False)["id"] == "L1"


def test_media_tags_and_lines():
    assert mk.media_tag({"kind": "sticker", "name": "wave"}) == "[貼圖：wave]"
    assert mk.media_tag({"kind": "emoji", "name": "happy"}) == "[表情 :happy:]"
    assert mk.media_tag({"kind": "gif", "name": "開心"}) == "[GIF：開心]"
    assert mk.media_tag({"kind": "library", "description": "黑貓"}) == "[圖片：黑貓]"
    assert mk.candidate_line({"kind": "sticker", "name": "wave", "description": "wave"}) == "[[貼圖:wave]]"
    assert mk.TAG_START.match("[貼圖：x]") and not mk.TAG_START.match("你好")


def test_split_category():
    assert split_category("一隻貓在睡覺\n類別: 梗圖") == ("一隻貓在睡覺", "梗圖/貼圖")
    assert split_category("自拍照 類別：人像") == ("自拍照", "人像")
    assert split_category("沒有類別") == ("沒有類別", None)


# ---------------------------------------------------------------- gate
def test_probability_and_limits():
    m = dict(MEDIA_CFG, base_rate=0.12)
    lo = mk.send_probability(m, {}, intensity=0.0, affection=0, plan="deep")
    hi = mk.send_probability(m, {}, intensity=1.0, affection=100, plan="deep")
    assert lo < 0.12 < hi <= 1.0
    assert mk.send_probability(m, {}, intensity=0.5, affection=50, plan="short") < \
        mk.send_probability(m, {}, intensity=0.5, affection=50, plan="normal")
    assert mk.send_probability(m, {"base_rate": 0.5}, intensity=0.5, affection=50, plan="normal") > 0.3
    kw = dict(scope="dm:5", last_was_media=False, plan="normal", distress=0.0, mode="normal")
    now = 10_000.0
    assert mk.limit_block(m, now, sent=[], **kw) is None
    assert mk.limit_block(m, now, sent=[], **{**kw, "mode": "wake"}) == "wake"
    assert mk.limit_block(m, now, sent=[], **{**kw, "plan": "none"}) == "plan_none"
    assert mk.limit_block(m, now, sent=[], **{**kw, "distress": 0.5}) == "distress"
    assert mk.limit_block(m, now, sent=[], **{**kw, "last_was_media": True}) == "back_to_back"
    assert mk.limit_block(m, now, sent=[{"ts": now - 60, "scope": "dm:5"}], **kw) == "cooldown"
    assert mk.limit_block(m, now, sent=[{"ts": now - 60, "scope": "dm:6"}], **kw) is None   # 別的頻道不受冷卻影響
    many = [{"ts": now - 1000 - i, "scope": f"dm:{i}"} for i in range(6)]
    assert mk.limit_block(m, now, sent=many, **kw) == "hourly_cap"
    assert mk.limit_block(m, now, sent=[{"ts": now - 700, "scope": "dm:5"}], **kw) is None  # 冷卻已過


# ---------------------------------------------------------------- ranking & offer
class KeywordLLM:
    async def embed(self, texts):
        vocab = ["貓", "狗", "哭", "笑"]
        out = np.array([[float(v in t) + 0.01 for v in vocab] for t in texts], dtype=np.float32)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


async def test_rank_topk_and_similarity(tmp_path, db, clock):
    svc = mk_service(tmp_path, db, clock, KeywordLLM(), rng=random.Random(1))
    items = [{"kind": "sticker", "id": f"s{i}", "name": n, "description": n, "tags": []}
             for i, n in enumerate(["貓咪", "狗狗", "大哭", "大笑", "貓貓笑"])]
    top = await svc.rank(items, "我家的貓", terms=[], fav_tags=[], k=2)
    assert len(top) == 2 and top[0]["name"] in ("貓咪", "貓貓笑")
    assert await svc.rank(items, "x", terms=[], fav_tags=[], k=0) == []
    # 好感標籤加成
    top = await svc.rank(items, "", terms=["哭"], fav_tags=[], k=1)
    assert top[0]["name"] == "大哭"


async def offer(svc, scope="dm:5", guild_id=None, plan="normal", app=None, history=(), mode="normal"):
    return await svc.prepare_offer(CHAR, scope=scope, guild_id=guild_id, plan=plan, appraisal=app or Appraisal(),
                                   rel=REL, state=STATE, mode=mode, history=list(history), query="貓")


async def test_offer_candidates_limit_and_block(tmp_path, db, clock, fake_llm):
    stickers = [NS(id=10 + i, name=f"st{i}", format=NS(value=1), url="") for i in range(6)]
    svc = mk_service(tmp_path, db, clock, fake_llm, access=None)
    svc.register_client("c1", make_client([EMOJI], stickers))
    o = await offer(svc)
    assert o is not None and len(o.items) == 3                      # candidates=3
    assert "[[" in o.block and "gif" not in o.block                 # 沒有 Tenor key
    # 安靜的回合：機率沒中 → 不給候選
    svc.rng = OneRng()
    svc.cfg.raw()["media"]["base_rate"] = 0.1
    assert await offer(svc) is None
    svc.cfg.raw()["media"]["base_rate"] = 1.0
    svc.rng = ZeroRng()
    # 硬性上限
    assert await offer(svc, app=Appraisal(distress_level=0.6)) is None
    assert await offer(svc, mode="wake") is None
    assert await offer(svc, history=[{"role": "assistant", "content": "[貼圖：st1]"}]) is None
    await db.execute("INSERT INTO decision_log(ts,character_id,user_id,decision,detail_json) VALUES(?,?,?,?,?)",
                     (clock.now() - 30, "c1", 5, "media_sent", json.dumps({"scope": "dm:5"})))
    assert await offer(svc) is None                                 # 冷卻中
    assert await offer(svc, scope="dm:6") is not None               # 另一個對象不受影響
    clock.advance(600)
    assert await offer(svc) is not None
    # 角色/全域關閉
    assert await mk_service(tmp_path, db, clock, fake_llm, enabled=False).prepare_offer(
        CHAR, scope="dm:5", guild_id=None, plan="normal", appraisal=Appraisal(), rel=REL, state=STATE,
        mode="normal", history=[], query="") is None


async def test_gif_offered_only_with_key(tmp_path, db, clock, fake_llm, monkeypatch):
    svc = mk_service(tmp_path, db, clock, fake_llm)
    monkeypatch.setenv("TENOR_API_KEY", "k")
    o = await offer(svc)
    assert o is not None and o.items == [] and o.allow_gif and "[[gif:" in o.block
    monkeypatch.delenv("TENOR_API_KEY")
    assert await offer(svc) is None                                 # 沒候選也沒 GIF → 不提供


async def test_offer_dm_vs_guild_emoji_switch(tmp_path, db, clock, fake_llm):
    svc = mk_service(tmp_path, db, clock, fake_llm, dm_custom_emoji=False)
    svc.register_client("c1", make_client([EMOJI]))
    assert await offer(svc) is None
    o = await offer(svc, scope="ch:1", guild_id=9)
    assert o is not None and o.items[0]["kind"] == "emoji" and o.items[0]["text"] == "<:happy:1>"


# ---------------------------------------------------------------- library
def write_lib(tmp_path, entries, files):
    d = tmp_path / "media" / "c1"
    d.mkdir(parents=True)
    for f in files:
        (d / f).write_bytes(png((1, 2, 3)))
    (d / "index.yaml").write_text(yaml.safe_dump(entries, allow_unicode=True), encoding="utf-8")


async def test_library_loading_and_missing(tmp_path, db, clock, fake_llm):
    write_lib(tmp_path, [{"file": "a.png", "tags": ["開心"], "description": "開心的貓"},
                         {"file": "gone.png", "tags": ["x"]},
                         {"file": "../evil.png", "tags": ["x"]},
                         {"file": "b.png", "tags": ["累", "想睡"]}], ["a.png", "b.png"])
    (tmp_path / "media" / "evil.png").write_bytes(b"x")
    svc = mk_service(tmp_path, db, clock, fake_llm, vision=FakeVision(desc="疲憊的貓"))
    items = await svc.library_items("c1")
    assert [i["id"] for i in items] == ["L1", "L4"] and items[0]["description"] == "開心的貓"
    assert items[1]["description"] == "疲憊的貓"                      # 沒描述 → 自動描述
    rows = await svc.check_rows(["c1", "nobody"])
    assert rows[0][0] == "圖庫 c1" and rows[0][1] is None and "gone.png" in rows[0][2] and "evil.png" in rows[0][2]
    assert rows[1][2] == "0 張"
    assert any(r[0] == "TENOR_API_KEY" for r in rows) and any(r[0] == "使用者圖庫容量" for r in rows)


async def test_library_without_vision_falls_back_to_tags(tmp_path, db, clock, fake_llm):
    write_lib(tmp_path, [{"file": "b.png", "tags": ["累", "想睡"]}], ["b.png"])
    svc = mk_service(tmp_path, db, clock, fake_llm)
    assert (await svc.library_items("c1"))[0]["description"] == "累、想睡"


# ---------------------------------------------------------------- tenor
TENOR_OK = {"results": [{"itemurl": "https://tenor.com/view/a-1", "content_description": "a"},
                        {"itemurl": "https://evil.example/x", "media_formats": {"gif": {"url": "https://media.tenor.com/x.gif"}}}]}


async def test_tenor_search_params_and_pick(monkeypatch):
    monkeypatch.setenv("TENOR_API_KEY", "KEY")
    seen = {}

    def handler(req):
        seen.update(dict(req.url.params))
        return httpx.Response(200, json=TENOR_OK)
    hit = await tenor.search("開心", Obj({"limit": 4, "contentfilter": "high"}), random.Random(0),
                             transport=httpx.MockTransport(handler))
    assert hit["url"].startswith("https://") and "tenor" in hit["url"]
    assert seen["key"] == "KEY" and seen["q"] == "開心" and seen["contentfilter"] == "high"
    assert seen["locale"] == "zh_TW" and seen["media_filter"] == "gif,tinygif" and seen["limit"] == "4"
    assert seen["client_key"]


async def test_tenor_failures_are_silent(monkeypatch):
    monkeypatch.delenv("TENOR_API_KEY", raising=False)
    assert await tenor.search("x", None, random.Random(0)) is None            # 沒金鑰
    monkeypatch.setenv("TENOR_API_KEY", "K")
    for h in (lambda r: httpx.Response(403), lambda r: httpx.Response(200, text="not json"),
              lambda r: httpx.Response(200, json={"results": []}),
              lambda r: (_ for _ in ()).throw(httpx.ConnectError("boom"))):
        assert await tenor.search("x", None, random.Random(0), transport=httpx.MockTransport(h)) is None


async def test_resolve_gif_failure_returns_none(tmp_path, db, clock, fake_llm, monkeypatch):
    monkeypatch.setenv("TENOR_API_KEY", "K")
    svc = mk_service(tmp_path, db, clock, fake_llm, transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    assert await svc.resolve({"kind": "gif", "name": "開心"}) is None
    svc2 = mk_service(tmp_path, db, clock, fake_llm, transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json=TENOR_OK)))
    r = await svc2.resolve({"kind": "gif", "name": "開心"})
    assert r["kind"] == "gif" and r["url"].startswith("https://")


# ---------------------------------------------------------------- user media store
URL = "https://cdn.discordapp.com/a/{}.png"


def media_items(*names):
    return [{"kind": "image", "url": URL.format(n), "name": n, "content_type": "image/png", "size": 0} for n in names]


def ingest_env(tmp_path, db, clock, fake_llm, vision=None, **over):
    imgs = {f"/a/{i}.png": png((i * 40, 10, 10), noise=True) for i in range(1, 6)}
    return mk_service(tmp_path, db, clock, fake_llm, vision=vision or FakeVision(), access=FakeAccess(),
                      transport=cdn(imgs), **over)


async def test_ingest_only_allowlisted_guild_user_never_dm(tmp_path, db, clock, fake_llm):
    svc = ingest_env(tmp_path, db, clock, fake_llm)
    assert await svc.ingest_media(guild_id=None, uploader_id=5, media=media_items("1")) == 0   # DM
    assert await svc.ingest_media(guild_id=77, uploader_id=5, media=media_items("1")) == 0     # 非白名單伺服器
    assert await svc.ingest_media(guild_id=9, uploader_id=6, media=media_items("1")) == 0      # 非白名單使用者
    assert (await db.fetchall("SELECT * FROM media_library")) == []
    assert await svc.ingest_media(guild_id=9, uploader_id=5, media=media_items("1", "2")) == 2
    assert await svc.ingest_media(guild_id=9, uploader_id=5, media=media_items("1")) == 0      # sha 重複
    rows = await db.fetchall("SELECT * FROM media_library")
    assert len(rows) == 2 and all(os.path.isfile(r["path"]) and r["guild_id"] == 9 for r in rows)
    assert rows[0]["embedding"] is not None


async def test_ingest_skips_people_screenshots_and_unknown(tmp_path, db, clock, fake_llm):
    for cat in ("人像", "截圖", None):
        svc = ingest_env(tmp_path, db, clock, fake_llm, vision=FakeVision(cat=cat))
        assert await svc.ingest_media(guild_id=9, uploader_id=5, media=media_items("1")) == 0
    assert not os.path.isdir(tmp_path / "store") or not os.listdir(tmp_path / "store")
    svc = ingest_env(tmp_path, db, clock, fake_llm, vision=FakeVision(cat="人像"), reuse_user_media_allow_people=True)
    assert await svc.ingest_media(guild_id=9, uploader_id=5, media=media_items("1")) == 1
    # 無視覺模型 → 不存
    svc = mk_service(tmp_path, db, clock, fake_llm, access=FakeAccess(), transport=cdn({}))
    assert await svc.ingest_media(guild_id=9, uploader_id=5, media=media_items("2")) == 0
    # 非圖片/Lottie 貼圖略過
    svc = ingest_env(tmp_path, db, clock, fake_llm)
    assert await svc.ingest_media(guild_id=9, uploader_id=5, media=[
        {"kind": "sticker", "url": URL.format("3"), "lottie": True}, {"kind": "emoji", "url": URL.format("3")}]) == 0


async def test_optout_and_purge_delete_files(tmp_path, db, clock, fake_llm):
    svc = ingest_env(tmp_path, db, clock, fake_llm)
    await svc.ingest_media(guild_id=9, uploader_id=5, media=media_items("1", "2"))
    paths = [r["path"] for r in await db.fetchall("SELECT path FROM media_library")]
    await db.execute("INSERT INTO user_settings(user_id, media_reuse) VALUES(5, 0)")
    assert await svc.purge_user(5) == 2
    assert not any(os.path.exists(p) for p in paths)
    assert all(r["removed"] == 1 for r in await db.fetchall("SELECT removed FROM media_library"))
    assert await svc.user_items(9) == []
    assert await svc.ingest_media(guild_id=9, uploader_id=5, media=media_items("3")) == 0      # 已退出
    assert await svc.purge_user(5) == 0


async def test_remove_and_list(tmp_path, db, clock, fake_llm):
    svc = ingest_env(tmp_path, db, clock, fake_llm)
    await svc.ingest_media(guild_id=9, uploader_id=5, media=media_items("1"))
    row = (await svc.list_items())[0]
    assert row["uploader_id"] == 5
    path = (await db.fetchone("SELECT path FROM media_library"))["path"]
    assert await svc.remove(row["id"]) and not os.path.exists(path)
    assert not await svc.remove(row["id"]) and await svc.list_items() == []


async def test_same_guild_reuse_only(tmp_path, db, clock, fake_llm):
    svc = ingest_env(tmp_path, db, clock, fake_llm)
    svc.register_client("c1", make_client())
    await svc.ingest_media(guild_id=9, uploader_id=5, media=media_items("1"), channel_id=1)
    assert len(await svc.user_items(9)) == 1 and await svc.user_items(10) == []
    assert len(await svc.user_items(9, 1)) == 1 and await svc.user_items(9, 2) == []
    assert (await svc.user_items(9))[0]["tags"] == ["1"]            # 內部的來源頻道標籤不外露
    o = await offer(svc, scope="ch:1", guild_id=9)
    assert o and o.items[0]["kind"] == "user"
    o2 = await offer(svc, scope="ch:2", guild_id=9)                 # 同伺服器、別的頻道：不給這張使用者圖
    assert not o2 or all(i["kind"] != "user" for i in o2.items)
    assert await offer(svc, scope="ch:2", guild_id=10) is None      # 別的伺服器看不到
    assert await offer(svc) is None                                  # DM 不給使用者圖
    svc2 = ingest_env(tmp_path, db, clock, fake_llm)
    svc2.register_client("c1", make_client())
    assert await offer(svc2, scope="ch:1", guild_id=9) is not None
    chars_off = Obj({"id": "c1", "media": {"allow_user_media": False}})
    assert await svc.prepare_offer(chars_off, scope="ch:3", guild_id=9, plan="normal", appraisal=Appraisal(),
                                   rel=REL, state=STATE, mode="normal", history=[], query="") is None


async def test_people_filter_applies_at_reuse_time(tmp_path, db, clock, fake_llm):
    svc = ingest_env(tmp_path, db, clock, fake_llm, vision=FakeVision(cat="人像"), reuse_user_media_allow_people=True)
    await svc.ingest_media(guild_id=9, uploader_id=5, media=media_items("1"))
    assert len(await svc.user_items(9)) == 1
    svc.cfg.raw()["media"]["reuse_user_media_allow_people"] = False
    assert await svc.user_items(9) == []


async def test_lru_eviction_deletes_files(tmp_path, db, clock, fake_llm):
    svc = ingest_env(tmp_path, db, clock, fake_llm)
    await svc.ingest_media(guild_id=9, uploader_id=5, media=media_items("1"))
    clock.advance(10)
    await svc.ingest_media(guild_id=9, uploader_id=5, media=media_items("2"))
    rows = await db.fetchall("SELECT id, path FROM media_library ORDER BY id")
    size = sum(os.path.getsize(r["path"]) for r in rows)
    clock.advance(5)
    await svc.touch_used({"kind": "user", "row_id": rows[0]["id"]})            # 第 1 張最近用過
    svc.cfg.raw()["media"]["max_store_mb"] = (size + 100) / 1024 / 1024
    clock.advance(10)
    await svc.ingest_media(guild_id=9, uploader_id=5, media=media_items("3"))
    left = await db.fetchall("SELECT id, path FROM media_library ORDER BY id")
    assert [r["id"] for r in left] == [rows[0]["id"], 3] and not os.path.exists(rows[1]["path"])
    assert os.path.exists(left[0]["path"])
    assert await svc.store_bytes() <= svc.cfg.raw()["media"]["max_store_mb"] * 1024 * 1024


async def test_migration_adds_media_reuse(db):
    await db.execute("INSERT INTO user_settings(user_id) VALUES(1)")
    assert (await db.fetchone("SELECT media_reuse FROM user_settings WHERE user_id=1"))["media_reuse"] == 1


# ---------------------------------------------------------------- DiscordSender
class FakeChannel:
    id = 100

    def __init__(self, fail_ref=False):
        self.calls, self.fail_ref = [], fail_ref

    async def send(self, *args, **kw):
        import discord
        if self.fail_ref and "reference" in kw:
            raise discord.HTTPException(NS(status=400, reason="x"), "bad ref")
        self.calls.append((args, kw))
        return NS(id=500 + len(self.calls))


async def test_discord_sender_send_media_all_kinds(tmp_path):
    import discord
    from companion.bot import DiscordSender
    f = tmp_path / "x.png"
    f.write_bytes(png((9, 9, 9)))
    ch = FakeChannel()
    s = DiscordSender(NS(), channel=ch)
    assert await s.send_media({"kind": "emoji", "name": "happy", "text": "<:happy:1>"}, reply_to=7) == 501
    assert ch.calls[0][0] == ("<:happy:1>",) and ch.calls[0][1]["reference"].message_id == 7
    assert ch.calls[0][1]["allowed_mentions"].everyone is False
    assert await s.send_media({"kind": "sticker", "name": "wave", "sticker_id": 2}) == 502
    assert ch.calls[1][0] == () and [x.id for x in ch.calls[1][1]["stickers"]] == [2]
    assert await s.send_media({"kind": "library", "path": str(f)}) == 503
    assert isinstance(ch.calls[2][1]["file"], discord.File)
    assert await s.send_media({"kind": "user", "path": str(f)}) == 504
    assert await s.send_media({"kind": "gif", "name": "x", "url": "https://tenor.com/view/a-1"}) == 505
    assert ch.calls[4][0] == ("https://tenor.com/view/a-1",)
    # 失敗吞掉：壞的 kind、缺檔
    assert await s.send_media({"kind": "weird"}) == 0
    assert await s.send_media({"kind": "library", "path": str(tmp_path / "nope.png")}) == 0
    # reference 失敗時退回不回覆
    ch2 = FakeChannel(fail_ref=True)
    assert await DiscordSender(NS(), channel=ch2).send_media({"kind": "library", "path": str(f)}, reply_to=3) == 501
    assert "reference" not in ch2.calls[0][1]


async def test_console_sender_send_media():
    from companion.console import ConsoleSender
    out = io.StringIO()
    s = ConsoleSender("小雨", out=out)
    assert await s.send_media({"kind": "sticker", "name": "wave"}) > 0
    await s.send_media({"kind": "emoji", "name": "happy"})
    await s.send_media({"kind": "gif", "name": "開心", "url": "https://tenor.com/x"})
    await s.send_media({"kind": "library", "description": "黑貓"})
    t = out.getvalue()
    assert "[小雨] <貼圖:wave>" in t and "<表情:happy>" in t and "<GIF:開心>" in t and "<圖庫:黑貓>" in t


# ---------------------------------------------------------------- pipeline (real Pipeline + fakes)
from test_pipeline_flow import CHAR as PCHAR, FakeSender, decisions, env, msg  # noqa: E402,F401


class MediaSender(FakeSender):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.media = []

    async def send_media(self, item, *, reply_to=None):
        self.media.append(item)
        return 2000 + len(self.media)


def attach_media(env, tmp_path, rng=None, vision=None, **over):
    write_lib(tmp_path, [{"file": "a.png", "tags": ["可愛"], "description": "開心的貓"}], ["a.png"])
    svc = mk_service(tmp_path, env.db, env.clock, env.llm, rng=rng or ZeroRng(), **over)
    svc.register_client(PCHAR.id, make_client([EMOJI], [STICKER]))
    p = env.make(rng=ZeroRng())
    p.ctx.media = svc
    return p, svc


def pchar(**kw):
    d = dict(PCHAR.raw())
    d.update(kw)
    return Obj(d)


async def test_e2e_library_marker_sent_and_logged(env, tmp_path):
    p, svc = attach_media(env, tmp_path)
    env.llm.script = ["好可愛\n[[圖庫:L1]]", "嗯嗯"]
    s = MediaSender()
    await p.respond(pchar(), [msg()], s)
    assert [t for t, _ in s.sent] == ["好可愛"]
    assert len(s.media) == 1 and s.media[0]["kind"] == "library" and s.media[0]["id"] == "L1"
    sys_prompt = env.llm.calls[0]["messages"][0]["content"]
    assert "[[圖庫:L1]] 開心的貓" in sys_prompt and "傳圖規則" in sys_prompt
    rows = await env.db.fetchall("SELECT role, content FROM messages ORDER BY id")
    assert [r["content"] for r in rows if r["role"] == "assistant"] == ["好可愛", "[圖片：開心的貓]"]
    assert "media_sent" in await decisions(env)
    # 下一則：冷卻 + 不連續兩次 → 不給候選、不顯示規則，標籤也不會被當成標記
    await p.respond(pchar(), [msg(2, "再一張")], s)
    assert "傳圖規則" not in env.llm.calls[1]["messages"][0]["content"]
    assert len(s.media) == 1
    hist_assistant = [m["content"] for m in env.llm.calls[1]["messages"] if m["role"] == "assistant"]
    assert "[圖片：開心的貓]" in hist_assistant


async def test_e2e_marker_only_reply_and_sticker(env, tmp_path):
    p, svc = attach_media(env, tmp_path)
    env.llm.script = ["[[貼圖:wave]]"]
    s = MediaSender()
    await p.respond(pchar(), [msg(guild=None)], s)
    assert s.sent == [] and s.media[0]["kind"] == "sticker" and s.media[0]["sticker_id"] == 2
    rows = await env.db.fetchall("SELECT content FROM messages WHERE role='assistant'")
    assert [r["content"] for r in rows] == ["[貼圖：wave]"]


async def test_e2e_gate_probability_blocks_text_plus_marker(env, tmp_path):
    p, svc = attach_media(env, tmp_path)
    svc.rng = OneRng()             # 讓 offer 擲骰失敗 → 不給候選；模型即使亂放標記也被剝掉
    svc.cfg.raw()["media"]["base_rate"] = 0.1
    env.llm.script = ["好喔\n[[貼圖:wave]]"]
    s = MediaSender()
    await p.respond(pchar(), [msg()], s)
    assert [t for t, _ in s.sent] == ["好喔"] and s.media == []
    assert "傳圖規則" not in env.llm.calls[0]["messages"][0]["content"]


async def test_e2e_second_roll_skips_media_but_keeps_text(env, tmp_path):
    p, svc = attach_media(env, tmp_path)
    svc.rng = ZeroRng()            # 提供候選
    p.ctx.rng = ZeroRng()
    orig = svc.prepare_offer

    async def forced(*a, **k):
        o = await orig(*a, **k)
        o.p_send = 0.0             # 第二關一定不過
        return o
    svc.prepare_offer = forced
    env.llm.script = ["好喔\n[[貼圖:wave]]"]
    s = MediaSender()
    await p.respond(pchar(), [msg()], s)
    assert [t for t, _ in s.sent] == ["好喔"] and s.media == []
    assert "media_gate_skip" in await decisions(env)


async def test_e2e_rejects_unoffered_marker(env, tmp_path):
    p, svc = attach_media(env, tmp_path)
    env.llm.script = ["好喔\n[[貼圖:不存在]]\n[[圖庫:L99]]"]
    s = MediaSender()
    await p.respond(pchar(), [msg()], s)
    assert [t for t, _ in s.sent] == ["好喔"] and s.media == []


async def test_e2e_sender_without_send_media_falls_back(env, tmp_path):
    p, svc = attach_media(env, tmp_path)
    env.llm.script = ["[[表情:happy]]"]
    s = FakeSender()                                  # 沒有 send_media
    await p.respond(pchar(), [msg()], s)
    assert [t for t, _ in s.sent] == ["<:happy:1>"]   # emoji → 純文字
    rows = await env.db.fetchall("SELECT content FROM messages WHERE role='assistant'")
    assert [r["content"] for r in rows] == ["[表情 :happy:]"]
    # 貼圖/圖庫在不支援的 sender 上：略過，文字照送
    env.clock.t += 3600
    env.db.c.execute("DELETE FROM messages")
    env.llm.script = ["好喔\n[[貼圖:wave]]"]
    s2 = FakeSender()
    await p.respond(pchar(), [msg(3)], s2)
    assert [t for t, _ in s2.sent] == ["好喔"]
    assert "media_unsupported" in await decisions(env)


async def test_e2e_distress_blocks_offer(env, tmp_path):
    p, svc = attach_media(env, tmp_path)
    env.appraisal = Appraisal(reply_need="normal", distress_level=0.6)
    env.llm.script = ["我在\n[[貼圖:wave]]"]
    s = MediaSender()
    await p.respond(pchar(), [msg()], s)
    assert s.media == [] and [t for t, _ in s.sent] == ["我在"]


async def test_e2e_gif_failure_is_silent(env, tmp_path, monkeypatch):
    monkeypatch.setenv("TENOR_API_KEY", "K")
    p, svc = attach_media(env, tmp_path, transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    env.llm.script = ["哈哈\n[[gif:大笑]]"]
    s = MediaSender()
    await p.respond(pchar(), [msg()], s)
    assert [t for t, _ in s.sent] == ["哈哈"] and s.media == []
    assert "[[" not in s.sent[0][0]


async def test_e2e_gif_success_sends_url(env, tmp_path, monkeypatch):
    monkeypatch.setenv("TENOR_API_KEY", "K")
    p, svc = attach_media(env, tmp_path, transport=httpx.MockTransport(lambda r: httpx.Response(200, json=TENOR_OK)))
    env.llm.script = ["[[gif:大笑]]"]
    s = FakeSender()
    await p.respond(pchar(), [msg()], s)
    assert len(s.sent) == 1 and s.sent[0][0].startswith("https://") and "tenor" in s.sent[0][0]
    rows = await env.db.fetchall("SELECT content FROM messages WHERE role='assistant'")
    assert rows[0]["content"] == "[GIF：大笑]"
