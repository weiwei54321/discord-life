"""共用生活事件庫（characters/_events.yaml）與 Scheduler 的事件功能。"""
import asyncio
import json
import random
from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml

from companion.state.schedule import (EVENT_TAGS, STATE_KEYS, WINDOWS, Scheduler,
                                      load_event_library)
from companion.types import Obj
from state_helpers import FakeClock, FakeDB, make_char, rng_factory, ts

ROOT = Path(__file__).resolve().parents[1]
LIB_PATH = ROOT / "characters" / "_events.yaml"
ALLOWED_KEYS = {"id", "text", "prob", "window", "effects", "status", "tags", "days", "excludes",
                "months", "show_when_sleeping", "weather",
                # 因果與連續性（見 schedule.py 的 ARC_KIND_RULES 等）
                "kinds", "off_arc", "avoid_state", "scope", "lasts_days", "followups", "variants", "n",
                "memorable",
                # 不會一再發生（見 schedule.Scheduler._hist_ok）
                "cooldown_days", "max_per_year", "once", "after", "within_days"}
EVENT_KINDS = {"sick", "sick_onset", "outdoor", "active", "social", "party", "busy", "work", "leisure",
               "homebody", "bad_weather", "worry", "hobby", "relief"}


def run(c):
    return asyncio.run(c)


def plain_char(**over):
    """沒有自己的 random_events、全天自由（除非覆寫）的角色。"""
    d = {"id": "pp", "name": "測試", "temperament": {"chronotype": "night"},
         "schedule": {"timezone": "Asia/Taipei", "jitter_min": 0, "weekday": [], "weekend": []}}
    d.update(over)
    return Obj(d)


def ev(id, **kw):
    base = {"id": id, "text": f"事件{id}", "prob": 1.0, "window": ["14:00", "16:00"], "tags": ["any"]}
    base.update(kw)
    return base


def sched(lib=None, t=0.0, **kw):
    return Scheduler(FakeDB(), FakeClock(t), rng_factory, event_library=lib, **kw)


def days_of(n=365, start=date(2026, 1, 1)):
    return [(start + timedelta(days=i)).isoformat() for i in range(n)]


# ---------- 事件庫內容 ----------
@pytest.fixture(scope="module")
def lib():
    raw = yaml.safe_load(LIB_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw, dict) and isinstance(raw["events"], list)
    return raw["events"]


def test_library_size_and_unique_ids(lib):
    ids = [e["id"] for e in lib]
    assert len(ids) >= 100
    assert len(set(ids)) == len(ids)
    assert sum(1 for e in lib if "any" in e["tags"]) >= 50
    texts = [e["text"] for e in lib]
    assert len(set(texts)) == len(texts)


def test_library_entries_valid(lib):
    ids = {e["id"] for e in lib}
    for e in lib:
        assert set(e) <= ALLOWED_KEYS, (e["id"], set(e) - ALLOWED_KEYS)
        assert e["id"].replace("_", "").isalnum() and e["id"] == e["id"].lower()
        assert isinstance(e["text"], str) and 4 <= len(e["text"]) <= 60
        assert 0.0 < float(e["prob"]) <= 0.1, e["id"]
        assert e["tags"] and set(e["tags"]) <= set(EVENT_TAGS), e["id"]
        assert e["effects"] and set(e["effects"]) <= set(STATE_KEYS), e["id"]
        for v in e["effects"].values():
            assert -0.5 <= float(v) <= 0.5 and v != 0, e["id"]
        if "window" in e:
            w = e["window"]
            if isinstance(w, list):
                assert len(w) == 2 and all(len(x.split(":")) == 2 for x in w), e["id"]
            else:
                assert w in WINDOWS, e["id"]
        if "status" in e:
            st = e["status"]
            assert 2 <= len(st) <= 20 and not st[0].isalnum(), e["id"]   # 表情符號開頭
        from companion.state.weather import KINDS
        assert e.get("weather", "rain") in KINDS, e["id"]
        assert e.get("days", "any") in ("any", "weekday", "weekend")
        for m in e.get("months", []):
            assert 1 <= int(m) <= 12
        for x in e.get("excludes", []):
            assert x in ids and x != e["id"], (e["id"], x)
        assert isinstance(e.get("show_when_sleeping", False), bool)
        assert set(e.get("kinds", [])) <= EVENT_KINDS, e["id"]
        assert e.get("scope", "building") in ("building", "area"), e["id"]
        assert 1 <= int(e.get("lasts_days", 1)) <= 4, e["id"]
        assert len(e.get("followups", [])) <= int(e.get("lasts_days", 1)) - 1, e["id"]
        for t in e.get("variants", []):
            assert isinstance(t, str) and 4 <= len(t) <= 60, e["id"]
        if "{n}" in e["text"] or any("{n}" in t for t in e.get("variants", [])):
            assert len(e.get("n", [])) == 2, e["id"]


def test_loader_matches_file(lib):
    loaded = load_event_library(LIB_PATH)
    assert [e["id"] for e in loaded] == [e["id"] for e in lib]
    assert load_event_library(ROOT / "nope.yaml") == []
    # 預設路徑就是 repo 的事件庫
    assert [e["id"] for e in Scheduler(None, None, rng_factory).library] == [e["id"] for e in lib]


def test_underscore_file_not_loaded_as_character():
    from companion.config import load_characters
    chars = load_characters(Obj({"paths": {"characters": str(ROOT / "characters")}}))
    assert all(not cid.startswith("_") for cid in chars)
    assert "insomnia" not in chars


# ---------- 每日計畫 ----------
def test_events_per_day_average_real_library():
    s = Scheduler(None, None, rng_factory)
    for ch in (plain_char(), plain_char(id="rich", event_tags=["freelancer", "cat", "night_owl", "coffee",
                                                               "introvert", "lives_alone", "female"])):
        n = sum(len(s._generate(ch, ds)["events"]) for ds in days_of())
        assert 0.5 <= n / 365 <= 3.0, (ch.id, n / 365)


def test_real_characters_events_per_day():
    from companion.config import load_characters
    chars = load_characters(Obj({"paths": {"characters": str(ROOT / "characters")}}))
    s = Scheduler(None, None, rng_factory)
    for cid, ch in chars.items():
        plans = [s._generate(ch, ds) for ds in days_of()]
        avg = sum(len(p["events"]) for p in plans) / 365
        assert 0.5 <= avg <= 3.0, (cid, avg)
        for p in plans:   # 共用事件只會補到上限為止
            if any(e["src"] == "lib" for e in p["events"]):
                assert len(p["events"]) <= 4


def test_tag_filtering_real_library(lib):
    tag_only = {e["id"] for e in lib if "any" not in e["tags"]}
    cat_ids = {e["id"] for e in lib if "cat" in e["tags"] and "any" not in e["tags"]}
    assert cat_ids
    s = Scheduler(None, None, rng_factory)
    got = set()
    for ds in days_of():
        got |= {e["id"] for e in s._generate(plain_char(), ds)["events"]}
    assert got and not (got & tag_only)   # 沒有 event_tags = 只有 any
    got = set()
    for ds in days_of():
        got |= {e["id"] for e in s._generate(plain_char(event_tags=["cat"], event_rate=3), ds)["events"]}
    assert got & cat_ids
    female = {e["id"] for e in lib if e["tags"] == ["female"]}
    got = set()
    for ds in days_of():
        got |= {e["id"] for e in s._generate(plain_char(event_tags=["student", "cat"]), ds)["events"]}
    assert not (got & female)


def test_tag_filtering_injected():
    s = sched([ev("c", tags=["cat"]), ev("a"), ev("d", tags=["dog", "student"])])
    ids = [e["id"] for e in s._generate(plain_char(), "2026-12-21")["events"]]
    assert ids == ["a"]
    ids = {e["id"] for e in s._generate(plain_char(event_tags=["student"]), "2026-12-21")["events"]}
    assert ids == {"a", "d"}


def test_days_and_months_respected():
    s = sched([ev("we", days="weekend"), ev("wd", days="weekday"), ev("summer", months=[7, 8])])
    for ds in days_of(60, date(2026, 6, 15)):
        ids = {e["id"] for e in s._generate(plain_char(), ds)["events"]}
        is_weekend = date.fromisoformat(ds).weekday() >= 5
        assert ("we" in ids) == is_weekend and ("wd" in ids) == (not is_weekend)
        assert ("summer" in ids) == (date.fromisoformat(ds).month in (7, 8))


def test_excludes_respected():
    s = sched([ev("a", excludes=["b"]), ev("b"), ev("c"), ev("d", excludes=["c"])])
    for ds in days_of(50):
        ids = {e["id"] for e in s._generate(plain_char(), ds)["events"]}
        assert not {"a", "b"} <= ids and not {"c", "d"} <= ids
        assert len(ids) == 2


def test_daily_cap_and_switches():
    big = [ev(f"e{i}") for i in range(10)]
    assert len(sched(big)._generate(plain_char(), "2026-12-21")["events"]) == 4
    assert len(sched(big, max_events_per_day=2)._generate(plain_char(), "2026-12-21")["events"]) == 2
    ch = plain_char(schedule={"timezone": "Asia/Taipei", "max_events_per_day": 1})
    assert len(sched(big)._generate(ch, "2026-12-21")["events"]) == 1
    assert sched(big)._generate(plain_char(shared_events=False), "2026-12-21")["events"] == []
    assert sched(big)._generate(plain_char(event_rate=0), "2026-12-21")["events"] == []
    assert sched(big, event_rate=0)._generate(plain_char(), "2026-12-21")["events"] == []


def test_own_events_unchanged_and_first():
    ch = make_char()
    with_lib = sched([ev(f"e{i}") for i in range(10)])._generate(ch, "2026-12-21")
    no_lib = sched([])._generate(ch, "2026-12-21")
    own = [e for e in with_lib["events"] if e["src"] == "own"]
    assert own == no_lib["events"] and with_lib["jitter"] == no_lib["jitter"]
    assert with_lib["events"][:len(own)] == own


def test_deterministic_same_seed():
    s1, s2 = Scheduler(None, None, rng_factory), Scheduler(None, None, rng_factory)
    ch = plain_char(event_tags=["cat", "coffee"])
    a = [s1._generate(ch, ds) for ds in days_of(30)]
    b = [s2._generate(ch, ds) for ds in days_of(30)]
    assert a == b
    assert json.loads(json.dumps(a, ensure_ascii=False)) == a   # 可存 DB
    assert len({json.dumps(p["events"]) for p in a}) > 5        # 不同日子不同


# ---------- 生效中的事件 ----------
def test_event_effects_and_status_in_window():
    lib = [ev("x", effects={"mood": -0.2, "stress": 0.3}, status="😵 測試中"),
           ev("y", window=["15:00", "18:00"], effects={"mood": 0.1, "social": 0.1, "focus": 0.2})]
    ch = plain_char()
    s = sched(lib, ts(2026, 12, 21, 14, 30))
    act = run(s.current_activity(ch))
    assert act.status == "😵 測試中" and act.name == "free"
    assert s.event_effects(ch, ts(2026, 12, 21, 14, 30)) == pytest.approx({"mood": -0.2, "stress": 0.3})
    both = s.event_effects(ch, ts(2026, 12, 21, 15, 30))
    assert both == pytest.approx({"mood": -0.1, "stress": 0.3, "social": 0.1, "focus": 0.2})
    assert s.event_effects(ch, ts(2026, 12, 21, 13)) == {}
    assert s.event_effects(ch, ts(2026, 12, 21, 19)) == {}
    act = run(s.current_activity(ch, ts(2026, 12, 21, 16, 30)))   # y 沒 status
    assert act.status == ""
    act = run(s.current_activity(ch, ts(2026, 12, 21, 12)))
    assert act.status == ""
    ae = s.active_events(ch, ts(2026, 12, 21, 15, 30))
    assert [e["id"] for e in ae] == ["x", "y"] and ae[0]["status"] == "😵 測試中"
    assert s.active_events(ch) == [e for e in s.active_events(ch, ts(2026, 12, 21, 14, 30))]
    # baseline 也吃到 mood/social
    m_in, _e, so_in = s.baseline(ch, ts(2026, 12, 21, 15, 30))
    s0 = sched([], ts(2026, 12, 21, 14, 30))
    run(s0.current_activity(ch))
    m0, _e0, so0 = s0.baseline(ch, ts(2026, 12, 21, 15, 30))
    assert m_in == pytest.approx(m0 - 0.1) and so_in == pytest.approx(so0 + 0.1)


def test_status_picks_most_recent():
    lib = [ev("a", window=["10:00", "20:00"], status="🅰️ 早的"),
           ev("b", window=["15:00", "17:00"], status="🅱️ 晚的")]
    s = sched(lib, ts(2026, 12, 21, 12))
    ch = plain_char()
    assert run(s.current_activity(ch)).status == "🅰️ 早的"
    assert run(s.current_activity(ch, ts(2026, 12, 21, 16))).status == "🅱️ 晚的"


def test_cross_midnight_event():
    lib = [ev("n", window=["22:00", "03:00"], effects={"anxiety": 0.2}, status="🌙 深夜")]
    s = sched(lib, ts(2026, 12, 22, 1))
    ch = plain_char()
    assert run(s.current_activity(ch)).status == "🌙 深夜"
    # 昨天 22:00 開始的那筆在 01:00 仍生效；今天的那筆 22:00 才開始
    assert s.event_effects(ch, ts(2026, 12, 22, 1)) == pytest.approx({"anxiety": 0.2})
    assert len(s.active_events(ch, ts(2026, 12, 22, 1))) == 1
    assert s.event_effects(ch, ts(2026, 12, 22, 23)) == pytest.approx({"anxiety": 0.2})
    assert s.event_effects(ch, ts(2026, 12, 22, 12)) == {}
    assert "事件n" in run(s.today_events(ch))


def test_status_while_sleeping_only_if_flagged():
    sleep_sched = {"timezone": "Asia/Taipei", "jitter_min": 0,
                   "weekday": [{"start": "00:00", "end": "08:00", "activity": "sleep"}],
                   "weekend": [{"start": "00:00", "end": "08:00", "activity": "sleep"}]}
    ch = plain_char(schedule=sleep_sched)
    s = sched([ev("plain", window=["01:00", "10:00"], status="🙂 一般")], ts(2026, 12, 21, 3))
    a = run(s.current_activity(ch))
    assert a.name == "sleep" and a.status == ""
    assert run(s.current_activity(ch, ts(2026, 12, 21, 9))).status == "🙂 一般"
    s = sched([ev("ins", window=["01:00", "10:00"], status="😵 失眠中", show_when_sleeping=True)],
              ts(2026, 12, 21, 3))
    a = run(s.current_activity(ch))
    assert a.name == "sleep" and a.status == "😵 失眠中"


def test_old_format_stored_plan_still_works():
    ch = plain_char()
    db = FakeDB()
    old = {"date": "2026-12-21", "day_type": "weekday", "jitter": [],
           "events": [{"text": "今天被主管盯", "window": "afternoon", "lo": 12, "hi": 18, "mood": -0.2, "energy": -0.1},
                      {"text": "舊格式沒 lo", "window": "evening", "mood": 0.1, "energy": 0.0}]}
    run(db.execute("INSERT INTO daily_plans(character_id, date, plan_json) VALUES (?,?,?)",
                   ("pp", "2026-12-21", json.dumps(old, ensure_ascii=False))))
    s = Scheduler(db, FakeClock(ts(2026, 12, 21, 19)), rng_factory,
                  event_library=[ev("new", status="✨ 新的")])
    act = run(s.current_activity(ch))
    assert act.status == ""          # 舊計畫沒有 status
    assert run(s.plan_for(ch, "2026-12-21")) == {**old, "cross": []}     # 只多了「交集算過了」的記號
    assert s.event_effects(ch, ts(2026, 12, 21, 15)) == pytest.approx({"mood": -0.2, "energy": -0.1})
    assert s.event_effects(ch, ts(2026, 12, 21, 19)) == pytest.approx({"mood": 0.1})
    assert run(s.today_events(ch)) == ["今天被主管盯", "舊格式沒 lo"]
    m, e, so = s.baseline(ch, ts(2026, 12, 21, 15))
    assert -1 <= m <= 1 and 0 <= e <= 1 and 0 <= so <= 1
    assert [x["text"] for x in s.active_events(ch, ts(2026, 12, 21, 15))] == ["今天被主管盯"]


def test_today_events_includes_library_events():
    s = sched([ev("a", window=["09:00", "10:00"]), ev("b", window=["20:00", "21:00"])], ts(2026, 12, 21, 12))
    ch = plain_char()
    assert run(s.today_events(ch)) == ["事件a"]
    s.clock.t = ts(2026, 12, 21, 20, 30)
    assert run(s.today_events(ch)) == ["事件a", "事件b"]


def test_plan_json_has_new_fields():
    s = sched([ev("x", effects={"sleepiness": 0.3, "energy": -0.2}, status="😪 睏")])
    e = s._generate(plain_char(), "2026-12-21")["events"][0]
    assert e["id"] == "x" and e["src"] == "lib" and e["status"] == "😪 睏"
    assert e["effects"] == {"sleepiness": 0.3, "energy": -0.2} and e["energy"] == -0.2 and e["mood"] == 0.0
    assert (e["lo"], e["hi"]) == (14.0, 16.0)


def test_random_window_when_missing():
    s = sched([ev("r", window=None)])
    seen = set()
    for ds in days_of(40):
        e = s._generate(plain_char(), ds)["events"][0]
        assert e["window"] in WINDOWS
        seen.add(e["window"])
    assert len(seen) >= 2
