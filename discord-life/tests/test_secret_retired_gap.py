"""心事間隔要算 retired 舊段落；改寫自舊段落的新段落（replaces）聽過舊版的人永久跳過（審查員 t_secret.py 改寫）。

以前：舊使用者昨天剛聽完 dad_and_gundam（舊版），今天就可能聽到 friend_and_gundam（同一台鋼彈換了來歷），
200 次觸發中出現 70 次。"""
from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path

import yaml

from companion.behavior import life
from companion.types import Appraisal, Obj, Relationship
from human_helpers import make_char, make_ctx, ts

DAY = 86400.0
ROOT = Path(__file__).resolve().parent.parent

SECRETS = [
    {"id": "first", "when": {"trust": 0}, "surface": "s1", "text": "第一段", "keys": ["第一"]},
    {"id": "new_story", "replaces": "old_story", "when": {"trust": 0}, "surface": "s2", "text": "新版的故事",
     "keys": ["新版"]},
    {"id": "after", "when": {"trust": 0}, "surface": "s3", "text": "之後那段", "keys": ["之後"]},
    {"id": "old_story", "retired": True, "when": {"trust": 0}, "surface": "s0", "text": "舊版的故事", "keys": ["舊版"]},
]


async def _setup(db, clock, told):
    clock.t = ts(2026, 12, 22, 23)
    ctx = make_ctx(db, clock, arcs=False, special=False)
    p = ctx.pipeline
    p._is_lean = _false
    p._user_shared = _shared
    await db.execute("INSERT INTO kv(key,value) VALUES('secret:c1:1',?)", (json.dumps({"told": told}),))
    return ctx, p


async def _false(*a):
    return False


async def _shared(*a):
    return (True, False)


async def _fires(p, ctx, ch, rel, n=200):
    hits = []
    for sd in range(n):
        ctx.rng = random.Random(sd)
        h, meta = await p._secret_turn(ch, 1, rel, None, None, Appraisal(reply_need="deep"),
                                       "那你呢？你最近有什麼心事嗎", scope="dm:1",
                                       now_local=datetime(2027, 1, 1, 23), turns=8, force=False)
        if meta:
            hits.append(meta["id"])
    return hits


async def test_gap_counts_retired_told_at(db, clock):
    rel = Relationship("c1", 1, trust=80, familiarity=80, stage="close")
    told = {"first": ts(2026, 12, 22, 23) - 200 * DAY, "old_story": ts(2026, 12, 22, 23) - 1 * DAY}
    ctx, p = await _setup(db, clock, told)
    ch = make_char(secrets=SECRETS)
    assert await _fires(p, ctx, ch, rel) == []          # 昨天才聽完舊版：間隔還沒到，一次都不說


async def test_replaced_secret_skipped_forever_for_old_listeners(db, clock):
    rel = Relationship("c1", 1, trust=80, familiarity=80, stage="close")
    told = {"first": ts(2026, 12, 22, 23) - 300 * DAY, "old_story": ts(2026, 12, 22, 23) - 200 * DAY}
    ctx, p = await _setup(db, clock, told)
    ch = make_char(secrets=SECRETS)
    items = await p.secret_progress(ch, 1, rel)
    assert [s["id"] for s in items] == ["first", "after"]     # 新版不出現在他的進度裡
    hits = await _fires(p, ctx, ch, rel)
    assert hits and set(hits) == {"after"}                     # 間隔夠了：直接跳到下一段，永遠不講新版
    text = await p._secret_context(ch, 1, rel)
    assert "舊版的故事" in text and "新版的故事" not in text and "s2" not in text


async def test_new_listener_still_gets_new_version(db, clock):
    rel = Relationship("c1", 1, trust=80, familiarity=80, stage="close")
    told = {"first": ts(2026, 12, 22, 23) - 300 * DAY}
    ctx, p = await _setup(db, clock, told)
    ch = make_char(secrets=SECRETS)
    assert [s["id"] for s in await p.secret_progress(ch, 1, rel)] == ["first", "new_story", "after"]
    assert set(await _fires(p, ctx, ch, rel)) == {"new_story"}


async def test_boyu_yaml_marks_friend_and_gundam_replaces_dad():
    d = yaml.safe_load((ROOT / "characters/boyu.yaml").read_text("utf-8"))
    by = {s["id"]: s for s in d["secrets"]}
    assert by["dad_and_gundam"].get("retired") is True
    assert by["friend_and_gundam"].get("replaces") == "dad_and_gundam"
    assert life._replaces(by["friend_and_gundam"]) == ["dad_and_gundam"]
    assert life._replaces({"replaces": ["a", "b"]}) == ["a", "b"] and life._replaces({}) == []


async def test_boyu_real_yaml_old_listener_never_hears_friend_and_gundam(db, clock):
    """用真的 boyu.yaml：聽過 comparing/quit_draft 和昨天的 dad_and_gundam → 200 次一次都不觸發；
    之後很久也只會講 three_days_in_room，不會講 friend_and_gundam。"""
    from companion.config import load_characters, load_config
    chars = load_characters(load_config(str(ROOT / "config.yaml")))
    boyu = chars["boyu"] if isinstance(chars, dict) else [c for c in chars if c["id"] == "boyu"][0]
    if not isinstance(boyu, Obj):
        boyu = Obj(boyu)
    now = ts(2026, 12, 22, 23)
    told = {"comparing_with_labmates": now - 200 * DAY, "quit_draft": now - 150 * DAY, "dad_and_gundam": now - 1 * DAY}
    clock.t = now
    ctx = make_ctx(db, clock, arcs=False, special=False)
    p = ctx.pipeline
    p._is_lean = _false
    p._user_shared = _shared
    await db.execute("INSERT INTO kv(key,value) VALUES(?,?)", ("secret:boyu:1", json.dumps({"told": told})))
    rel = Relationship("boyu", 1, trust=90, familiarity=90, stage="close")
    assert await _fires(p, ctx, boyu, rel) == []
    clock.t = now + 120 * DAY
    hits = await _fires(p, ctx, boyu, rel, n=50)
    assert "friend_and_gundam" not in hits and set(hits) <= {"three_days_in_room"} and hits
