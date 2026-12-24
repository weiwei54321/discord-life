"""劇情弧觸發的心事：角色經歷某段日子（趕稿、論文卡關、豆花生病…）之後才長出來的新心事。

- 條件：after_arc（弧 id）／after_arc_kind（弧的 kinds），只看 story_arcs 已存的紀錄，決定性。
- 時效：弧過完的隔天起 within_days 天內（預設 30）；沒說出口就過期。
- 不受「固定 5 段說完就結束」限制，但間隔、互惠、每輪機率照舊；固定清單下一段夠熟時先說固定的。
- 一年模擬：每天認真聊的人，第 173 天以後仍會聽到 2–4 段弧心事；只回「嗯」的人聽不到。
"""
from __future__ import annotations

import json
import random
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml

from companion.behavior import life
from companion.config import load_characters, load_config
from companion.db import DB
from companion.types import Appraisal, Relationship
from human_helpers import make_char, make_ctx, ts

TZ = ZoneInfo("Asia/Taipei")
DAY = 86400.0
ROOT = Path(__file__).resolve().parent.parent
MAIN = ("ahqing", "boyu", "xiaoyu", "yiheng", "yunjie")

ARCS = [
    {"id": "crunch", "text": "在趕稿", "kinds": ["busy"], "prob_per_week": 0.0,
     "phases": [{"text": "開始趕", "days": 2}, {"text": "交稿了", "days": 1, "kinds": ["relief"]}]},
    {"id": "cat_sick", "text": "貓生病", "prob_per_week": 0.0,
     "phases": [{"text": "帶去看醫生", "days": 2, "kinds": ["worry"]}]},
]
FIXED = [{"id": "f1", "when": {"trust": 0}, "surface": "固定表面", "text": "固定第一段", "keys": ["固定"]}]
ARC_SECRETS = [
    {"id": "after_crunch", "after_arc": "crunch", "when": {"trust": 0}, "surface": "趕完稿後怪怪的",
     "text": "那次趕完稿其實有想過不要再接案了", "keys": ["接案"]},
    {"id": "after_worry", "after_arc_kind": "worry", "within_days": 10, "when": {"trust": 0},
     "text": "貓生病那幾天我好怕", "keys": ["好怕"]},
    {"id": "after_crunch_deep", "after_arc": "crunch", "when": {"trust": 60, "stage": "close"},
     "text": "交稿那天客戶只回一個 OK", "keys": ["OK"]},
]
START = ts(2027, 3, 1, 21)        # 週一晚上


def _char(secrets=None):
    return make_char(arcs=ARCS, secrets=FIXED + ARC_SECRETS if secrets is None else secrets)


async def _no(*a):
    return False


async def _shared(*a):
    return (True, False)


async def _ctx(db, clock, told=None):
    clock.t = START
    ctx = make_ctx(db, clock, special=False, tension=False)
    p = ctx.pipeline
    p._is_lean = _no
    p._user_shared = _shared
    if told is not None:
        await db.execute("INSERT INTO kv(key,value) VALUES('secret:c1:1',?)", (json.dumps({"told": told}),))
    return ctx, p


async def _arc(db, arc_id, started, ended=None):
    await db.execute("INSERT INTO story_arcs(character_id, arc_id, started_at, phase_idx, phase_started_at, ended_at) "
                     "VALUES (?,?,?,?,?,?)", ("c1", arc_id, started, 0, started, ended))


async def _fires(p, ctx, ch, rel, n=150, text="那你呢？最近還好嗎", need="deep"):
    hits = []
    for sd in range(n):
        ctx.rng = random.Random(sd)
        h, meta = await p._secret_turn(ch, 1, rel, None, None, Appraisal(reply_need=need), text, scope="dm:1",
                                       now_local=datetime.fromtimestamp(ctx.clock.now(), TZ), turns=8, force=False)
        if meta:
            hits.append(meta["id"])
    return hits


CLOSE = Relationship("c1", 1, trust=80, familiarity=80, stage="close")


# ================================================================ 純函式：條件判斷
def test_arc_secrets_kept_out_of_fixed_list():
    ch = _char()
    assert [s["id"] for s in life.secrets_of(ch)] == ["f1"]                    # 進度 x/5 不受影響
    assert [s["id"] for s in life.arc_secrets_of(ch)] == ["after_crunch", "after_worry", "after_crunch_deep"]
    assert life.is_arc_secret({"after_arc_kind": "busy"}) and not life.is_arc_secret({"id": "x"})


def test_condition_matches_id_kind_and_phase_kind():
    tm = {t["id"]: t for t in life._arc_templates(_char())}
    crunch, sick = tm["crunch"], tm["cat_sick"]
    assert life.arc_secret_matches({"after_arc": "crunch"}, crunch)
    assert not life.arc_secret_matches({"after_arc": "crunch"}, sick)
    assert life.arc_secret_matches({"after_arc_kind": "busy"}, crunch)
    assert life.arc_secret_matches({"after_arc_kind": "relief"}, crunch)        # 階段的 kinds 也算
    assert life.arc_secret_matches({"after_arc_kind": "worry"}, sick)           # 只有階段寫了 kinds
    assert life.arc_secret_matches({"after_arc_kind": ["sick", "worry"]}, sick)
    assert not life.arc_secret_matches({"after_arc_kind": "hobby"}, crunch)
    assert life.arc_secret_days({}) == life.ARC_SECRET_DAYS == 30
    assert life.arc_secret_days({"within_days": 10}) == 10 and life.arc_secret_days({"within_days": "x"}) == 30


def test_windows_start_day_after_last_phase_and_respect_early_end():
    tm = {t["id"]: t for t in life._arc_templates(_char())}
    rows = [{"arc_id": "crunch", "started_at": START, "ended_at": None},
            {"arc_id": "crunch", "started_at": START + 30 * DAY, "ended_at": START + 30 * DAY + 3600},
            {"arc_id": "gone", "started_at": START, "ended_at": None}]           # 範本已刪掉的弧：略過
    w = life.arc_windows(rows, tm, TZ)
    assert len(w) == 2
    assert w[0]["last_day"] == date(2027, 3, 3)                                  # 三天的弧：3/1–3/3
    assert w[0]["start"] == datetime(2027, 3, 4, tzinfo=TZ).timestamp()
    assert w[1]["last_day"] == date(2027, 3, 31)                                 # 當天就被提早結束


# ================================================================ 時機與過期
async def test_open_only_after_arc_and_expires(db, clock):
    ctx, p = await _ctx(db, clock)
    ch = _char()
    assert await p.open_arc_secrets(ch, 1, CLOSE) == []                          # 沒經歷過：沒有
    await _arc(db, "crunch", START)
    clock.t = START + 1 * DAY                                                    # 還在趕：不算
    assert await p.open_arc_secrets(ch, 1, CLOSE) == []
    clock.t = START + 3 * DAY                                                    # 3/4 晚上：剛過完
    got = await p.open_arc_secrets(ch, 1, CLOSE)
    assert [s["id"] for s in got] == ["after_crunch", "after_crunch_deep"]
    assert got[0]["arc_text"] == "在趕稿" and got[0]["unlocked"]
    clock.t = datetime(2027, 4, 2, 23, tzinfo=TZ).timestamp()                    # 過完後第 29 天：還在
    assert len(await p.open_arc_secrets(ch, 1, CLOSE)) == 2
    clock.t = datetime(2027, 4, 3, 0, 1, tzinfo=TZ).timestamp()                  # 滿 30 天：過期
    assert await p.open_arc_secrets(ch, 1, CLOSE) == []
    assert "after_crunch" not in await _fires(p, ctx, ch, CLOSE, n=30)


async def test_within_days_and_kind_trigger(db, clock):
    ctx, p = await _ctx(db, clock)
    ch = _char()
    await _arc(db, "cat_sick", START)                                            # 3/1–3/2
    clock.t = START + 2 * DAY
    assert [s["id"] for s in await p.open_arc_secrets(ch, 1, CLOSE)] == ["after_worry"]
    clock.t = datetime(2027, 3, 12, 23, tzinfo=TZ).timestamp()                   # within_days: 10 → 3/13 0 點過期
    assert len(await p.open_arc_secrets(ch, 1, CLOSE)) == 1
    clock.t = datetime(2027, 3, 13, 1, tzinfo=TZ).timestamp()
    assert await p.open_arc_secrets(ch, 1, CLOSE) == []


async def test_expired_then_same_arc_again_reopens(db, clock):
    """時機過了就不提；之後又經歷一次同樣的弧，才會再有機會。"""
    ctx, p = await _ctx(db, clock, told={"f1": START - 300 * DAY})
    ch = _char()
    await _arc(db, "crunch", START - 80 * DAY, START - 77 * DAY)
    assert await _fires(p, ctx, ch, CLOSE, n=40) == []                           # 上次的已經過期
    await _arc(db, "crunch", START - 5 * DAY)
    hits = await _fires(p, ctx, ch, CLOSE, n=40)
    assert hits and set(hits) == {"after_crunch"}


async def test_trust_threshold_still_applies(db, clock):
    ctx, p = await _ctx(db, clock, told={"f1": START - 300 * DAY, "after_crunch": START - 200 * DAY})
    ch = _char()
    await _arc(db, "crunch", START - 5 * DAY)
    shallow = Relationship("c1", 1, trust=40, familiarity=40, stage="acquaintance")
    got = await p.open_arc_secrets(ch, 1, shallow)
    assert [(s["id"], s["unlocked"]) for s in got] == [("after_crunch_deep", False)]
    assert await _fires(p, ctx, ch, shallow, n=40) == []
    assert set(await _fires(p, ctx, ch, CLOSE, n=40)) == {"after_crunch_deep"}


# ================================================================ 說完固定的也還會有；間隔與互惠
async def test_fires_after_all_fixed_told_and_records_once(db, clock):
    ctx, p = await _ctx(db, clock, told={"f1": START - 300 * DAY})
    ch = _char()
    assert await p._force_impossible(ch, 1, CLOSE, "secret")                      # 固定的說完、沒有弧心事
    await _arc(db, "crunch", START - 5 * DAY)
    assert not await p._force_impossible(ch, 1, CLOSE, "secret")
    hits = await _fires(p, ctx, ch, CLOSE)
    assert hits and set(hits) == {"after_crunch"}
    ctx.rng = random.Random(0)
    h, meta = await p._secret_turn(ch, 1, CLOSE, None, None, Appraisal(reply_need="deep"), "你最近還好嗎",
                                   scope="dm:1", now_local=datetime(2027, 3, 1, 23), turns=8, force=True)
    assert "在趕稿" in h and "接案" in h and meta["id"] == "after_crunch"
    await p._life_sent(ch, 1, {"kind": "secret", **meta}, ["其實我有想過不要再接案了"])
    st = json.loads((await db.fetchone("SELECT value FROM kv WHERE key='secret:c1:1'"))["value"])
    assert "after_crunch" in st["told"]
    ctx_text = await p._secret_context(ch, 1, CLOSE)
    assert "不要再接案" in ctx_text                                               # 說過的要記得
    clock.t += 60 * DAY                                                           # 間隔過了，但已說過：不會再說
    await _arc(db, "crunch", clock.t - 5 * DAY)
    assert "after_crunch" not in await _fires(p, ctx, ch, CLOSE, n=40)


async def test_fixed_next_first_arc_fills_when_locked(db, clock):
    """固定清單下一段夠熟 → 先說固定的；下一段還不夠熟 → 由時機內的弧心事補上。"""
    ctx, p = await _ctx(db, clock)
    await _arc(db, "crunch", START - 5 * DAY)
    ch = _char()
    assert set(await _fires(p, ctx, ch, CLOSE, n=40)) == {"f1"}
    locked = [{**FIXED[0], "when": {"trust": 95}}]
    ch2 = _char(locked + ARC_SECRETS)
    assert set(await _fires(p, ctx, ch2, CLOSE, n=40)) == {"after_crunch"}
    text = await p._secret_context(ch2, 1, CLOSE)
    assert "趕完稿後怪怪的" in text and "固定表面" not in text and "接案" not in text   # 只給表面，不給內容


async def test_gap_shared_between_fixed_and_arc(db, clock):
    ch = _char()
    # 剛說完固定的 → 弧心事也要等間隔
    ctx, p = await _ctx(db, clock, told={"f1": START - 3 * DAY})
    await _arc(db, "crunch", START - 5 * DAY)
    assert await _fires(p, ctx, ch, CLOSE, n=60) == []
    clock.t = START + 40 * DAY                                                    # 間隔過了但那次弧也過期了
    assert await _fires(p, ctx, ch, CLOSE, n=60) == []


async def test_gap_after_arc_secret_blocks_next(db, clock):
    ctx, p = await _ctx(db, clock, told={"after_crunch": START - 2 * DAY})
    await _arc(db, "crunch", START - 6 * DAY)
    assert await _fires(p, ctx, _char(), CLOSE, n=60) == []                       # 固定的、另一段弧心事都要等


async def test_reciprocity_applies_and_counts_arc_secrets(db, clock):
    ctx, p = await _ctx(db, clock, told={"f1": START - 300 * DAY, "after_worry": START - 200 * DAY})
    await _arc(db, "crunch", START - 5 * DAY)
    ch = _char()
    seen = []

    async def one_sided(char, uid, told_n):
        seen.append(told_n)
        return (False, True)
    p._user_shared = one_sided
    low = await _fires(p, ctx, ch, CLOSE, n=300, text="今天好熱", need="normal")
    assert seen and set(seen) == {2}                                              # 弧心事也算「單方面說了幾段」
    p._user_shared = _shared
    high = await _fires(p, ctx, ch, CLOSE, n=300, text="今天好熱", need="normal")
    assert len(high) > 3 * max(1, len(low))                                       # 對方都不分享：明顯比較少說
    assert await _fires(p, ctx, ch, CLOSE, n=100, text="嗯", need="short") == []    # 只回短句：不說


async def test_same_state_same_answer(db, clock):
    """決定性：同樣的紀錄與時間 → 同樣的時機判斷與觸發結果。"""
    ctx, p = await _ctx(db, clock, told={"f1": START - 300 * DAY})
    ch = _char()
    await _arc(db, "crunch", START - 5 * DAY)
    await _arc(db, "cat_sick", START - 3 * DAY)
    a = await p.open_arc_secrets(ch, 1, CLOSE)
    b = await p.open_arc_secrets(ch, 1, CLOSE)
    assert a == b and [s["id"] for s in a][0] == "after_worry"                    # 快過期的排前面
    assert await _fires(p, ctx, ch, CLOSE, n=50) == await _fires(p, ctx, ch, CLOSE, n=50)


# ================================================================ 真的角色 yaml
@pytest.fixture(scope="module")
def chars():
    return load_characters(load_config())


def test_main_characters_have_arc_secrets_bound_to_real_arcs(chars):
    for cid in MAIN:
        ch = chars[cid]
        items = life.arc_secrets_of(ch)
        assert 3 <= len(items) <= 4, cid
        tm = {t["id"]: t for t in life._arc_templates(ch)}
        for s in items:
            assert any(life.arc_secret_matches(s, t) for t in tm.values()), (cid, s["id"])
            if s.get("after_arc"):
                assert s["after_arc"] in tm, (cid, s["id"])
            assert s.get("keys") and s.get("surface") and s.get("when"), (cid, s["id"])
        assert len(life.secrets_of(ch)) == 5, cid                                # 固定清單沒變
        raw = yaml.safe_load((ROOT / f"characters/{cid}.yaml").read_text("utf-8"))
        ids = [s["id"] for s in raw["secrets"]]
        assert len(ids) == len(set(ids)), cid


# ================================================================ 一年模擬（真的 ArcManager＋真的 _secret_turn）
DEEP = ["我今天在公司被老闆唸了一頓，其實有點難過", "跟你說，我最近一直在想要不要換工作", "哈哈今天吃到超好吃的拉麵，排了半小時",
        "我媽又打來問我什麼時候結婚，好煩喔", "下班好累，想直接躺平", "你今天在幹嘛"]


class _SyncDB:
    """一年模擬用：跟正式 DB 同一份 schema（先用 DB.open 建好），但直接用 sqlite3 同步讀寫，
    省掉 aiosqlite 每次查詢的執行緒往返（不然五個角色跑一年要一分多鐘）。"""

    def __init__(self, path):
        self.c = sqlite3.connect(str(path))
        self.c.row_factory = sqlite3.Row
        self.c.execute("PRAGMA synchronous=OFF")

    async def execute(self, sql, params=()):
        cur = self.c.execute(sql, params)
        self.c.commit()
        return cur.lastrowid

    async def executemany(self, sql, seq):
        self.c.executemany(sql, seq)
        self.c.commit()

    async def fetchone(self, sql, params=()):
        r = self.c.execute(sql, params).fetchone()
        return dict(r) if r else None

    async def fetchall(self, sql, params=()):
        return [dict(r) for r in self.c.execute(sql, params).fetchall()]

    async def close(self):
        self.c.close()


async def _year(path, char, profile, *, days=365, seed=0):
    """每天晚上 9 點聊 12 則；弧每天推進一次（正式環境由作息每天推進）。回傳 [(第幾天, 心事 id, 是不是弧心事)]。"""
    from conftest import FakeClock
    await (await DB.open(str(path))).close()
    db = _SyncDB(path)
    try:
        t0 = datetime(2027, 1, 1, 21, tzinfo=TZ).timestamp()
        clock = FakeClock(t0)
        ctx = make_ctx(db, clock, special=False, tension=False, seed=seed)
        p = ctx.pipeline
        p._is_lean = _no
        p._user_shared = _shared
        turns = {"n": 0}

        async def recent_turns(cid, uid):
            return turns["n"]
        ctx.rel._recent_turns = recent_turns
        rng, arc_ids, told = random.Random(seed), {s["id"] for s in life.arc_secrets_of(char)}, []
        for day in range(days):
            base = t0 + day * DAY
            clock.t = base
            await ctx.arcs.advance(char)
            for i in range(12):
                clock.t, turns["n"] = base + i * 90, min(i // 2, 5)
                if profile == "short":
                    text, ap = "嗯", Appraisal(reply_need="short", intensity=0.05)
                else:
                    text = rng.choice(DEEP)
                    deep = "跟你說" in text or "難過" in text or "煩" in text
                    ap = Appraisal(reply_need="deep" if deep else "normal", intensity=0.4 if deep else 0.2,
                                   affection_delta=0.6 if deep else 0.3)
                rel = await ctx.rel.on_interaction(char, 1, ap, text=text)
                if i < 6:                      # _secret_turn 在 turns < 6 時一律不說（也不擲骰）
                    continue
                h, meta = await p._secret_turn(char, 1, rel, None, None, ap, text, scope="dm:1",
                                               now_local=datetime.fromtimestamp(clock.t, TZ), turns=i, force=False)
                if h:
                    await p._life_sent(char, 1, {"kind": "secret", **meta}, [" ".join(meta["keys"])])
                    told.append((day, meta["id"], meta["id"] in arc_ids))
        return told
    finally:
        await db.close()


async def test_year_engaged_keeps_hearing_new_secrets_after_day_173(chars, tmp_path):
    summary = {}
    for cid in MAIN:
        told = await _year(tmp_path / f"{cid}.db", chars[cid], "engaged")
        fixed = [d for d, _, arc in told if not arc]
        after = [x for x in told if x[0] > 173]
        arc_after = [x for x in after if x[2]]
        summary[cid] = (len(fixed), len(after), len(arc_after))
        assert len(fixed) == 5, (cid, told)                                       # 固定的照樣說完
        assert 2 <= len(arc_after) <= 4, (cid, told)                              # 下半年還有新的
        days = [d for d, _, _ in told]
        assert all(b - a >= 21 for a, b in zip(days, days[1:])), (cid, told)      # 間隔照舊（弧心事也算）
        assert len({i for _, i, _ in told}) == len(told), (cid, told)             # 每段只說一次
    assert summary


async def test_year_short_replies_hear_nothing(chars, tmp_path):
    for cid in ("xiaoyu", "yunjie"):
        assert await _year(tmp_path / f"{cid}.db", chars[cid], "short") == []


async def test_year_simulation_is_deterministic(chars, tmp_path):
    a = await _year(tmp_path / "a.db", chars["boyu"], "engaged")
    b = await _year(tmp_path / "b.db", chars["boyu"], "engaged")
    assert a == b and any(arc for _, _, arc in a)
