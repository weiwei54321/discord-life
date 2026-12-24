"""新角色（以恆、芸姐、柏宇）與全部角色檔的資料一致性：載入、互相認識、事件標籤、角色專屬事件、作息模擬、打字習慣。"""
import asyncio
import random
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from state_helpers import FakeDB, FakeClock  # noqa: E402

from companion.config import load_config, load_characters
from companion.state.engine import StateEngine, describe_state
from companion.state.relationship import RelationshipStore
from companion.state.schedule import Scheduler
from companion.behavior.postprocess import postprocess
from companion.behavior.typing import typing_delay, maybe_typo

ROOT = Path(__file__).resolve().parent.parent
NEW_IDS = ("yiheng", "yunjie", "boyu")
ALL_IDS = ("xiaoyu", "ahqing") + NEW_IDS

EVENT_TAG_VOCAB = {
    "any", "student", "worker", "office", "freelancer", "creative", "pet", "cat", "dog",
    "night_owl", "early_bird", "cooking", "gaming", "music", "sports", "outdoors", "introvert",
    "extrovert", "lives_alone", "family", "female", "scooter", "coffee", "reader", "anime",
}
EFFECT_KEYS = {
    "mood", "energy", "social", "hunger", "sleepiness", "sickness", "stress", "anxiety",
    "irritability", "excitement", "loneliness", "boredom", "focus",
    "soreness", "chilly", "sweaty", "relaxed", "playful", "shy", "touched", "proud", "curious", "insecure",
}
HM = re.compile(r"^([01]\d|2[0-4]):[0-5]\d$")
TZ = ZoneInfo("Asia/Taipei")


@pytest.fixture(scope="module")
def chars():
    import os
    old = os.environ.get("OWNER_ID")
    os.environ["OWNER_ID"] = "1"
    try:
        cfg = load_config()
        return cfg, load_characters(cfg)
    finally:
        if old is None:
            os.environ.pop("OWNER_ID", None)
        else:
            os.environ["OWNER_ID"] = old


def _raw(c):
    return c.raw() if hasattr(c, "raw") else c


def _yaml_files():
    return [f for f in sorted((ROOT / "characters").glob("*.yaml")) if not f.name.startswith("_")]


# ---------- 載入與基本欄位 ----------

def test_all_characters_load(chars):
    _, cs = chars
    assert set(ALL_IDS) <= set(cs)
    assert len(cs) == len(_yaml_files())


def test_ids_tokens_unique(chars):
    _, cs = chars
    ids = [str(_raw(c)["id"]) for c in cs.values()]
    tokens = [_raw(c)["token_env"] for c in cs.values()]
    names = [_raw(c)["name"] for c in cs.values()]
    assert len(set(ids)) == len(ids)
    assert len(set(tokens)) == len(tokens)
    assert len(set(names)) == len(names)
    for cid, c in cs.items():
        assert _raw(c)["token_env"] == f"TOKEN_{cid.upper()}"
        assert re.fullmatch(r"[a-z][a-z0-9_]*", cid)


def test_aliases_do_not_collide(chars):
    _, cs = chars
    seen = {}
    for cid, c in cs.items():
        for a in _raw(c)["aliases"]:
            assert a not in seen, f"{cid} 和 {seen.get(a)} 的別名重複：{a}"
            seen[a] = cid


def test_env_example_lists_every_token(chars):
    _, cs = chars
    env = (ROOT / ".env.example").read_text(encoding="utf-8")
    for c in cs.values():
        assert re.search(rf"^{_raw(c)['token_env']}=\s*$", env, re.M), _raw(c)["token_env"]


@pytest.mark.parametrize("cid", NEW_IDS)
def test_new_character_shape(chars, cid):
    _, cs = chars
    c = _raw(cs[cid])
    th = c["texting_habits"]
    for k in ("period_drop", "exclaim_collapse", "tilde", "bubble_split", "haha_len", "typo", "description"):
        assert k in th
    for k in ("period_drop", "exclaim_collapse", "tilde", "bubble_split", "typo"):
        assert 0.0 <= float(th[k]) <= 1.0
    t = c["temperament"]
    assert t["chronotype"] in ("morning", "night", "neutral")
    assert t["attachment"] in ("secure", "anxious", "avoidant")
    assert -1 <= t["mood_baseline"] <= 1
    for k in ("mood_volatility", "sociability", "grudge", "curiosity",
              "stress_baseline", "anxiety_baseline", "appetite"):
        assert 0.0 <= float(t[k]) <= 1.0, k
    s = c["schedule"]
    assert s["weekday"] and s["weekend"] and s["timezone"]
    for seg in list(s["weekday"]) + list(s["weekend"]):
        assert {"from", "to", "activity", "jitter_min", "availability", "label"} <= set(seg)
        assert seg["activity"] in ("sleep", "work", "class", "free")
        assert HM.match(seg["from"]) and HM.match(seg["to"])
    for m in s.get("meals") or []:
        assert HM.match(m)
    assert c["interests"] and c["presence"] and c["stance"]["default"] and c["stance"]["owner"]
    assert len(c["example_dialogues"]) >= 12
    for d in c["example_dialogues"]:
        assert d["user"] and d["char"]
        for line in d["char"]:
            assert isinstance(line, str) and line.strip()
            assert not line.endswith("。")
            assert len(line) <= 40
    assert c["arcs"] and 1 <= len(c["arcs"]) <= 3
    assert c["notice_phrases"]["delete"] and c["notice_phrases"]["edit"]


def test_new_characters_are_distinct(chars):
    _, cs = chars
    combos = set()
    for cid in ALL_IDS:
        c = _raw(cs[cid])
        t = c["temperament"]
        combos.add((t["chronotype"], t["attachment"], round(float(t["sociability"]), 2),
                    float(c["texting_habits"]["period_drop"])))
    assert len(combos) == len(ALL_IDS)


def test_arcs_parse(chars):
    from companion.state.arcs import templates
    _, cs = chars
    for cid, c in cs.items():
        arcs = _raw(c).get("arcs") or []
        assert len(templates(c)) == len(arcs), cid
        assert len({a["id"] for a in arcs}) == len(arcs)


# ---------- 互相認識 ----------

def test_knows_covers_everyone(chars):
    _, cs = chars
    for cid, c in cs.items():
        knows = _raw(c).get("knows") or {}
        others = set(cs) - {cid}
        assert others <= set(knows), f"{cid} 不認識：{others - set(knows)}"
        assert cid not in knows
        for v in knows.values():
            assert isinstance(v, str) and len(v) >= 8


# ---------- 事件標籤與角色專屬事件 ----------

def test_event_tags_vocab(chars):
    _, cs = chars
    for cid, c in cs.items():
        c = _raw(c)
        tags = c.get("event_tags")
        assert isinstance(tags, list) and tags, cid
        assert set(tags) <= EVENT_TAG_VOCAB, f"{cid}：{set(tags) - EVENT_TAG_VOCAB}"
        assert len(set(tags)) == len(tags)
        assert float(c.get("event_rate")) == 1.0


def _window_hours(w):
    lo = int(w[0][:2]) + int(w[0][3:]) / 60
    hi = int(w[1][:2]) + int(w[1][3:]) / 60
    return lo, hi


def test_random_events_valid(chars):
    _, cs = chars
    all_ids = {}
    for cid, c in cs.items():
        evs = _raw(c)["schedule"].get("random_events") or []
        assert 10 <= len(evs) <= 15, f"{cid} 有 {len(evs)} 個專屬事件"
        total = 0.0
        for ev in evs:
            assert ev.get("id") and re.fullmatch(r"[a-z][a-z0-9_]*", ev["id"]), ev
            assert ev["id"] not in all_ids, f"事件 id 重複：{ev['id']}（{cid} / {all_ids.get(ev['id'])}）"
            all_ids[ev["id"]] = cid
            assert isinstance(ev.get("text"), str) and ev["text"].strip()
            p = float(ev["prob"])
            assert 0.0 < p <= 1.0
            days = ev.get("days", "any")
            assert days in ("any", "weekday", "weekend")
            if not ev.get("after"):     # 有前置條件的（例如過稿）只在條件成立那幾天才擲，不算進每天期望值
                total += p * {"any": 1.0, "weekday": 5 / 7, "weekend": 2 / 7}[days]
            w = ev["window"]
            assert isinstance(w, list) and len(w) == 2
            assert HM.match(w[0]) and HM.match(w[1]), w
            lo, hi = _window_hours(w)
            assert lo <= 24 and hi <= 24 and lo != hi
            eff = ev.get("effects") or {}
            assert eff and set(eff) <= EFFECT_KEYS, f"{cid}/{ev['id']}：{set(eff) - EFFECT_KEYS}"
            for v in eff.values():
                assert -1.0 <= float(v) <= 1.0
            if "status" in ev:
                st = ev["status"]
                assert isinstance(st, str) and 0 < len(st) <= 20, st
                assert not st[0].isalnum() and not ("\u4e00" <= st[0] <= "\u9fff"), f"status 要 emoji 開頭：{st}"
        assert 0.6 <= total <= 1.2, f"{cid} 專屬事件每天期望值 {total:.2f}"


def test_random_events_raw_yaml_has_ids():
    """直接讀 yaml（不經 Obj），確認每個角色檔的事件格式都是新的擴充格式。"""
    for f in _yaml_files():
        d = yaml.safe_load(f.read_text(encoding="utf-8"))
        for ev in d["schedule"]["random_events"]:
            assert "id" in ev and "effects" in ev and "window" in ev, f"{f.name}: {ev}"


# ---------- 圖庫 ----------

@pytest.mark.parametrize("cid", NEW_IDS)
def test_media_index_exists(cid):
    p = ROOT / "media" / cid / "index.yaml"
    assert p.is_file()
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    assert isinstance(data, list)


# ---------- 作息模擬（14 天 × 每 30 分鐘） ----------

@pytest.mark.parametrize("cid", NEW_IDS)
def test_scheduler_two_weeks(chars, cid):
    _, cs = chars
    char = cs[cid]

    async def run():
        start = datetime(2027, 3, 1, 0, 0, tzinfo=TZ).timestamp()   # 週一
        clock = FakeClock(start)
        db = FakeDB()
        sched = Scheduler(db, clock, lambda s: random.Random(s))
        eng = StateEngine(db, clock, random.Random(7), sched)
        slept = {}
        seen = set()
        for step in range(14 * 48):
            at = start + step * 1800
            clock.t = at
            act = await sched.current_activity(char, at)
            assert act.name in ("sleep", "work", "class", "free")
            assert 0.0 <= act.availability <= 1.0
            assert act.until > at
            assert act.label
            seen.add(act.name)
            day = datetime.fromtimestamp(at, TZ).date()
            slept.setdefault(day, 0)
            if act.name == "sleep":
                slept[day] += 1
            if step % 6 == 0:
                await sched.today_events(char)
                st = await eng.get(char)
                assert -1.0 <= st.mood <= 1.0 and 0.0 <= st.energy <= 1.0
                m, e, s = sched.baseline(char, at)
                assert -1.0 <= m <= 1.0 and 0.0 <= e <= 1.0 and 0.0 <= s <= 1.0
        for day, n in slept.items():
            assert n >= 8, f"{cid} 在 {day} 只睡了 {n * 0.5} 小時"
        assert "sleep" in seen and "free" in seen and ({"work", "class"} & seen)

    asyncio.run(run())


@pytest.mark.parametrize("cid", NEW_IDS)
def test_scheduler_events_fire_over_month(chars, cid):
    _, cs = chars
    char = cs[cid]
    sched = Scheduler(FakeDB(), FakeClock(0), lambda s: random.Random(s))
    d0 = datetime(2027, 3, 1).date()
    own_ids = {ev["id"] for ev in _raw(char)["schedule"]["random_events"]}
    n = 0
    for i in range(60):
        plan = sched._generate(char, (d0 + timedelta(days=i)).isoformat())
        for ev in plan["events"]:
            assert ev["text"] and ev["hi"] > ev["lo"]
            # 共用事件庫（_events.yaml）的事件另外算，這裡只數角色專屬事件
            if ev.get("src", "own") == "own" and ev.get("id", next(iter(own_ids))) in own_ids:
                n += 1
    assert 20 <= n <= 110, n     # 每天約 0.6~1.2 個專屬事件（上限可能被每日事件數上限截掉）


# ---------- 狀態、後處理與打字習慣 ----------

@pytest.mark.parametrize("cid", NEW_IDS)
@pytest.mark.parametrize("hour", [2, 8, 14, 20])
def test_postprocess_and_typing(chars, cid, hour):
    cfg, cs = chars
    char = cs[cid]

    async def run():
        clock = FakeClock(datetime(2027, 3, 3, hour, tzinfo=TZ).timestamp())
        db = FakeDB()
        rng = random.Random(hour)
        sched = Scheduler(db, clock, lambda s: random.Random(s))
        eng = StateEngine(db, clock, rng, sched)
        rels = RelationshipStore(db, clock)
        await sched.current_activity(char)
        st = await eng.get(char)
        rel = await rels.get(cid, 7)
        assert describe_state(st, rel) and rels.describe(char, rel)
        for text in ("今天有點累。\n早點睡！！！", "哈哈哈哈哈好啦。我知道了，等等去吃飯！"):
            for plan in ("short", "normal", "deep"):
                out = postprocess(text, plan=plan, char=char, state=st, rel=rel, rng=rng, cfg=cfg)
                assert out and all(o.strip() for o in out)
                assert typing_delay(out[0], char, st, rng) >= 0
                maybe_typo(out[0], char, st, rng)

    asyncio.run(run())
