"""/memory forget-all 的漏網之魚：群組漏看紀錄、待補發的危機專線（crisis_owed）、媒體圖庫描述。
多使用者資料庫，確認只刪他的、別人的都還在。"""
from __future__ import annotations

import json
import random

from companion.memory import MemorySystem
from companion.memory import store
from companion.pipeline import Pipeline

CID, U, O = "xiaoyu", 1001, 2002


async def _seed(db, clock):
    for uid, nm in ((U, "阿明"), (O, "小華")):
        await store.log_message(db, clock, character_id=CID, guild_id=9, channel_id=9, author_id=uid, role="user",
                                content=f"{nm}說話", discord_msg_id=uid * 10, scope_key="ch:9")
        await store.log_message(db, clock, character_id=CID, guild_id=9, channel_id=9, author_id=uid, role="other",
                                content=f"{nm}旁白", discord_msg_id=uid * 10 + 5, scope_key="ch:9")
    # 實際寫入用的格式（pipeline._owed_kv_key）：私訊 (角色, scope)、群組 (角色, scope, uid)
    owed = {
        "dm_u": Pipeline._owed_kv_key((CID, f"dm:{U}")),
        "ch_u": Pipeline._owed_kv_key((CID, "ch:9", U)),
        "ch_o": Pipeline._owed_kv_key((CID, "ch:9", O)),
        "dm_o": Pipeline._owed_kv_key((CID, f"dm:{O}")),
        "other_char": Pipeline._owed_kv_key(("boyu", "ch:9", U)),
        "ch_uid_like_o": Pipeline._owed_kv_key((CID, f"ch:{U}", O)),   # 頻道 id 剛好等於他的 uid：不是他的
    }
    for k in owed.values():
        await db.execute("INSERT INTO kv VALUES(?,?)", (k, "1"))
    mixed = [{"id": U * 10 + 5, "uid": U, "text": "阿明的祕密", "ts": clock.now()},
             {"id": O * 10 + 5, "uid": O, "text": "小華的話", "ts": clock.now()}]
    only_u = [{"id": U * 10 + 6, "uid": U, "text": "阿明另一句", "ts": clock.now()}]
    await db.execute("INSERT INTO kv VALUES(?,?)", (f"overlook:{CID}:ch:9", json.dumps(mixed, ensure_ascii=False)))
    await db.execute("INSERT INTO kv VALUES(?,?)", (f"overlook:{CID}:ch:10", json.dumps(only_u, ensure_ascii=False)))
    await db.execute("INSERT INTO kv VALUES(?,?)", (f"overlook:boyu:ch:9", json.dumps(mixed, ensure_ascii=False)))
    for uid, sha, desc in ((U, "h1", "阿明家的貓"), (U, "h2", "阿明的病歷"), (O, "h3", "小華的狗")):
        await db.execute("INSERT INTO media_library(guild_id,uploader_id,sha256,path,description,tags,embedding,removed) "
                         "VALUES(9,?,?,'p',?,'[\"ch:9\"]',x'00',0)", (uid, sha, desc))
    return owed


async def test_forget_all_scrubs_owed_overlook_media_only_for_him(db, clock, cfg):
    owed = await _seed(db, clock)
    ms = MemorySystem(db, None, clock, random.Random(1), cfg)
    await ms.forget_all(CID, U)
    keys = {r["key"]: r["value"] for r in await db.fetchall("SELECT key, value FROM kv")}

    # crisis_owed：他的私訊/群組都刪，別人的、別的角色的、頻道 id 撞號的都留
    assert owed["dm_u"] not in keys and owed["ch_u"] not in keys
    for name in ("ch_o", "dm_o", "other_char", "ch_uid_like_o"):
        assert owed[name] in keys, name

    # 漏看：混在一起的那筆只拿掉他的；只有他的那筆整個刪；別的角色不動
    left = json.loads(keys[f"overlook:{CID}:ch:9"])
    assert [i["uid"] for i in left] == [O] and "阿明" not in keys[f"overlook:{CID}:ch:9"]
    assert f"overlook:{CID}:ch:10" not in keys
    assert len(json.loads(keys[f"overlook:boyu:ch:9"])) == 2

    # 媒體圖庫：他的描述/標籤/向量清掉；removed 留給 media.purge_user 刪檔
    rows = await db.fetchall("SELECT uploader_id, description, tags, embedding, removed FROM media_library ORDER BY id")
    mine = [r for r in rows if r["uploader_id"] == U]
    assert all(r["description"] is None and r["tags"] is None and r["embedding"] is None for r in mine)
    assert all(r["removed"] == 0 for r in mine)
    other = [r for r in rows if r["uploader_id"] == O]
    assert other[0]["description"] == "小華的狗" and other[0]["tags"] == '["ch:9"]'

    rep = ms.store.last_forget_report
    assert rep["overlook"] == 2 and rep["media_library"] == 2

    # 他在群組的 user/other 訊息都刪，別人的還在
    msgs = await db.fetchall("SELECT author_id FROM messages WHERE character_id=?", (CID,))
    assert {r["author_id"] for r in msgs} == {O}


async def test_forget_all_owed_survives_garbage_key(db, clock, cfg):
    await db.execute("INSERT INTO kv VALUES(?,?)", ("crisis_owed:{壞掉", "1"))
    await db.execute("INSERT INTO kv VALUES(?,?)", (f"overlook:{CID}:ch:9", "不是 json"))
    ms = MemorySystem(db, None, clock, random.Random(1), cfg)
    await ms.forget_all(CID, U)       # 不會因為壞資料整個失敗
    keys = {r["key"] for r in await db.fetchall("SELECT key FROM kv")}
    assert "crisis_owed:{壞掉" in keys and f"overlook:{CID}:ch:9" in keys
