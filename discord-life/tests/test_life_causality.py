"""生活事件的因果與連續性：劇情弧 ↔ 每日事件、狀態、前置交集、多日事件、說法變體、大樓/區域事件、兩週回想。"""
import json
import random
from datetime import date, timedelta
from pathlib import Path

import pytest

from companion.state.arcs import ArcManager, templates
from companion.state.crossover import load_crossovers, pick_for_day
from companion.state.engine import StateEngine
from companion.state.schedule import Scheduler, load_buildings
from companion.types import Obj
from human_helpers import make_char, ts

ROOT = Path(__file__).resolve().parents[1]
DAY = 86400.0


def rf(k):
    return random.Random(k)


def plain(cid="pp", **over):
    d = {"id": cid, "name": "測試", "temperament": {"chronotype": "night"},
         "schedule": {"timezone": "Asia/Taipei", "jitter_min": 0, "weekday": [], "weekend": []}}
    d.update(over)
    return Obj(d)


def ev(id, **kw):
    base = {"id": id, "text": f"事件{id}", "prob": 0.5, "window": ["14:00", "16:00"], "tags": ["any"]}
    base.update(kw)
    return base


def days(n, start=date(2026, 1, 1)):
    return [(start + timedelta(days=i)).isoformat() for i in range(n)]


def count(s, ch, eid, ctx, n=400):
    return sum(any(e["id"] == eid for e in s._generate(ch, ds, ctx)["events"]) for ds in days(n))


SICK_ARC = {"arc_id": "sick_cold", "text": "感冒了", "phase_text": "發燒", "kinds": ["sick"],
            "effects": {"sickness": 0.5, "energy": -0.3}}
BUSY_ARC = {"arc_id": "deadline", "text": "趕稿", "phase_text": "忙", "kinds": ["busy"], "effects": {"stress": 0.3}}


# ---------- 1. 每日事件看劇情弧與狀態 ----------
def test_sick_arc_blocks_active_and_suppresses_outdoor():
    lib = [ev("hike", kinds=["outdoor", "active"]), ev("walk", kinds=["outdoor"]), ev("tv", kinds=["homebody"])]
    s = Scheduler(None, None, rf, event_library=lib)
    ch = plain()
    none = {"arc": None}
    sick = {"arc": SICK_ARC}
    assert count(s, ch, "hike", none) > 150
    assert count(s, ch, "hike", sick) == 0                       # 生病不會去爬山
    assert count(s, ch, "walk", sick) < count(s, ch, "walk", none) * 0.2
    assert count(s, ch, "tv", sick) > count(s, ch, "tv", none)   # 窩在家的事變多


def test_busy_arc_boosts_and_off_arc_reduces():
    own = [{"id": "crunch", "text": "截稿壓力很大", "prob": 0.2, "window": ["13:00", "22:00"],
            "kinds": ["busy"], "off_arc": 0.25}]
    ch = plain(schedule={"timezone": "Asia/Taipei", "jitter_min": 0, "random_events": own})
    s = Scheduler(None, None, rf, event_library=[])
    no_arcs = count(s, ch, "crunch", {})                          # 沒啟用劇情弧：照舊機率
    off = count(s, ch, "crunch", {"arc": None, "arc_kinds_possible": {"busy"}})
    on = count(s, ch, "crunch", {"arc": BUSY_ARC, "arc_kinds_possible": {"busy"}})
    assert 50 < no_arcs < 115
    assert off < no_arcs * 0.45                                    # 沒在趕大案子時少很多
    assert on > no_arcs * 2                                        # 趕稿弧期間更常出現


def test_state_from_lasting_event_and_avoid_state():
    lib = [ev("gym", kinds=["active"], prob=0.9), ev("bad", avoid_state={"sickness": 0.3}, prob=0.9)]
    s = Scheduler(None, None, rf, event_library=lib)
    prev = {"events": [{"id": "cold", "src": "lib", "text": "感冒了", "lo": 7, "hi": 23, "lasts": 3, "day": 1,
                        "effects": {"sickness": 0.45}, "kinds": ["sick"]}]}
    for ds in days(60):
        ids = [e["id"] for e in s._generate(plain(), ds, {"prev": prev})["events"]]
        assert "cold" in ids and "gym" not in ids and "bad" not in ids


def test_same_day_sick_event_drops_outdoor():
    lib = [ev("flu", effects={"sickness": 0.45}, kinds=["sick"], prob=1.0),
           ev("run", kinds=["active", "outdoor"], prob=1.0), ev("cafe", kinds=["outdoor"], prob=1.0)]
    s = Scheduler(None, None, rf, event_library=lib)
    runs = cafes = 0
    for ds in days(200):
        ids = {e["id"] for e in s._generate(plain(), ds)["events"]}
        assert "flu" in ids
        runs += "run" in ids
        cafes += "cafe" in ids
    assert runs == 0 and cafes < 40          # 運動一定不去；出門偶爾硬撐


async def test_plan_for_uses_arc_started_today(db, clock):
    """今天的計畫在劇情弧推進之後才排：感冒弧當天不會有出門事件；未來的計畫不存檔。"""
    clock.t = ts(2026, 12, 22, 14)
    arc_t = {"id": "flu", "text": "感冒", "prob_per_week": 7.0, "cooldown_days": 0, "kinds": ["sick"],
             "phases": [{"text": "發燒", "days": 3, "effects": {"sickness": 0.5}}]}
    ch = make_char(arcs=[arc_t], schedule={"timezone": "Asia/Taipei", "jitter_min": 0, "weekday": [], "weekend": []})
    s = Scheduler(db, clock, rf, event_library=[ev("hike", kinds=["outdoor", "active"], prob=1.0)])
    s.arcs = ArcManager(db, clock, rf)
    await s.current_activity(ch)
    assert s.arcs.cached_arc(ch.id)["arc_id"] == "flu"
    plan = await s.plan_for(ch, "2026-12-22")
    assert not any(e["id"] == "hike" for e in plan["events"])
    tomorrow = await s.plan_for(ch, "2026-12-23")
    assert not any(e["id"] == "hike" for e in tomorrow["events"])   # 弧往後推，明天也還在感冒
    row = await db.fetchone("SELECT 1 FROM daily_plans WHERE character_id=? AND date='2026-12-23'", (ch.id,))
    assert row is None


# ---------- 2. 劇情弧影響其他狀態 ----------
async def test_arc_effects_reach_engine_states(db, clock):
    clock.t = ts(2026, 12, 22, 14)
    arc_t = {"id": "flu", "text": "感冒", "prob_per_week": 7.0, "cooldown_days": 0,
             "phases": [{"text": "發燒", "days": 2, "effects": {"mood": -0.1, "sickness": 0.5, "stress": 0.2,
                                                               "bogus": 9}}]}
    ch = make_char(arcs=[arc_t])
    assert templates(ch)[0]["phases"][0]["effects"] == {"mood": -0.1, "sickness": 0.5, "stress": 0.2}
    s = Scheduler(db, clock, rf, event_library=[])
    base = StateEngine(db, clock, random.Random(1), s).extra_baseline(ch, clock.t)
    s.arcs = ArcManager(db, clock, rf)
    await s.current_activity(ch)
    eff = s.event_effects(ch, clock.t)
    assert eff["sickness"] == pytest.approx(0.5) and eff["stress"] == pytest.approx(0.2) and "mood" not in eff
    with_arc = StateEngine(db, clock, random.Random(1), s).extra_baseline(ch, clock.t)
    assert with_arc["sickness"] > base["sickness"] + 0.4
    assert with_arc["stress"] > base["stress"]


def test_real_arcs_have_kinds_and_extra_effects():
    from companion.config import load_characters
    chars = load_characters(Obj({"paths": {"characters": str(ROOT / "characters")}}))
    sick = [t for ch in chars.values() for t in templates(ch) if "sick" in t["kinds"]]
    busy = [t for ch in chars.values() for t in templates(ch) if "busy" in t["kinds"]]
    assert sick and busy
    assert all(any(p["effects"].get("sickness", 0) > 0 for p in t["phases"]) for t in sick)
    assert all(any(p["effects"].get("stress", 0) > 0 for p in t["phases"]) for t in busy)


# ---------- 3a. 前置交集：還便當盒要先收過晚餐 ----------
def _day_ok(e, d):
    return True


def test_crossover_after_requires_prior_event_and_only_once():
    lib = [{"id": "dinner", "prob": 0.08, "texts": {"a": "送晚餐", "b": "收到晚餐"}},
           {"id": "giveback", "prob": 0.6, "after": {"id": "dinner", "within_days": 3},
            "texts": {"a": "收到盒子", "b": "還盒子"}},
           {"id": "chat", "prob": 0.1, "texts": {"a": "聊天", "b": "聊天"}}]
    ds = days(500)
    picks = {d: {e["id"] for e, _ in pick_for_day(lib, d, rf, _day_ok)} for d in ds}
    n_back = 0
    for i, d in enumerate(ds):
        if "giveback" in picks[d]:
            n_back += 1
            window = [picks[ds[j]] for j in range(max(0, i - 3), i)]
            assert any("dinner" in w for w in window), d
            last = max(j for j in range(max(0, i - 3), i) if "dinner" in picks[ds[j]])
            assert not any("giveback" in picks[ds[j]] for j in range(last + 1, i))   # 一盒只還一次
    assert n_back >= 10
    # 決定性：重算（新的 memo）結果一樣
    assert all({e["id"] for e, _ in pick_for_day(lib, d, rf, _day_ok)} == picks[d] for d in ds[:120])


def test_real_lunchbox_has_prerequisite():
    lib = load_crossovers(ROOT / "characters" / "_crossovers.yaml")
    lb = next(e for e in lib if e["id"] == "yiheng_returns_lunchbox")
    assert lb["after"]["id"] == "yiheng_extra_dinner"
    ds = days(730)
    picks = {d: {e["id"] for e, _ in pick_for_day(lib, d, rf, _day_ok)} for d in ds}
    for i, d in enumerate(ds):
        if "yiheng_returns_lunchbox" in picks[d]:
            assert any("yiheng_extra_dinner" in picks[ds[j]] for j in range(max(0, i - 4), i))


# ---------- 3b. 多日事件 ----------
async def test_lasting_event_continues_next_days(db):
    clock = type("C", (), {"t": ts(2026, 3, 1, 23), "now": lambda self: self.t})()
    lib = [ev("flu", prob=1.0, text="感冒了", effects={"sickness": 0.4, "mood": -0.2}, kinds=["sick"],
              lasts_days=3, followups=["感冒第二天"], memorable=True)]
    s = Scheduler(db, clock, rf, event_library=lib, max_events_per_day=4)
    ch = plain()
    p1 = await s.plan_for(ch, "2026-03-01")
    assert [e["id"] for e in p1["events"]] == ["flu"] and p1["events"][0]["day"] == 1
    lib[0]["prob"] = 0.0                     # 之後不會再重新抽到，只剩延續
    clock.t += DAY
    p2 = await s.plan_for(ch, "2026-03-02")
    c2 = next(e for e in p2["events"] if e["id"] == "flu")
    assert c2["src"] == "cont" and c2["text"] == "感冒第二天" and c2["day"] == 2
    assert 0 < c2["effects"]["sickness"] < 0.4
    clock.t += DAY
    p3 = await s.plan_for(ch, "2026-03-03")
    c3 = next(e for e in p3["events"] if e["id"] == "flu")
    assert c3["day"] == 3 and "第 3 天" in c3["text"] and c3["effects"]["sickness"] < c2["effects"]["sickness"]
    clock.t += DAY
    p4 = await s.plan_for(ch, "2026-03-04")
    assert not any(e["id"] == "flu" for e in p4["events"])


# ---------- 3c. 說法變體 ----------
def test_variants_and_number_placeholder():
    own = [{"id": "rev", "text": "客戶要改第{n}版", "variants": ["客戶又傳來修改意見（第{n}版）", "客戶說感覺再對一點"],
            "n": [3, 7], "prob": 1.0, "window": ["14:00", "18:00"]}]
    ch = plain(schedule={"timezone": "Asia/Taipei", "jitter_min": 0, "random_events": own})
    s = Scheduler(None, None, rf, event_library=[])
    texts = [s._generate(ch, ds)["events"][0]["text"] for ds in days(120)]
    assert len(set(texts)) >= 6 and all("{n}" not in t for t in texts)
    assert any("第5版" in t for t in texts)
    assert texts == [s._generate(ch, ds)["events"][0]["text"] for ds in days(120)]   # 決定性


def test_real_top_events_have_variants():
    import yaml
    lib = yaml.safe_load((ROOT / "characters" / "_events.yaml").read_text(encoding="utf-8"))["events"]
    with_var = [e["id"] for e in lib if e.get("variants")]
    assert len(with_var) >= 10
    for cid in ("xiaoyu", "ahqing", "boyu", "yiheng", "yunjie"):
        raw = yaml.safe_load((ROOT / "characters" / f"{cid}.yaml").read_text(encoding="utf-8"))
        own = sorted(raw["schedule"]["random_events"], key=lambda e: -float(e.get("prob", 0)))
        top_daily = [e for e in own if e.get("days", "any") == "any"][:2]
        assert all(e.get("variants") for e in top_daily), cid


# ---------- 4. 大樓/區域事件 ----------
BLD = {"a": "old", "b": "old", "c": "old", "z": "far"}


def scoped_sched(lib, **kw):
    return Scheduler(None, None, rf, event_library=lib, buildings=BLD, **kw)


def test_building_events_shared_by_residents():
    lib = [ev("outage", scope="building", prob=0.05, window=None),
           ev("quake", scope="area", prob=0.03)] + [ev(f"x{i}", prob=0.3) for i in range(8)]
    s = scoped_sched(lib)
    hit_days, far_same = set(), 0
    for ds in days(365):
        got = {cid: {e["id"] for e in s._generate(plain(cid), ds)["events"]} for cid in "abcz"}
        win = {cid: next(((e["lo"], e["hi"]) for e in s._generate(plain(cid), ds)["events"] if e["id"] == "outage"),
                         None) for cid in "abc"}
        o = {cid for cid in "abc" if "outage" in got[cid]}
        assert o in (set(), set("abc")), (ds, o)                   # 同棟要嘛都有、要嘛都沒有
        if o:
            hit_days.add(ds)
            assert len(set(win.values())) == 1                       # 時段也一樣
            far_same += "outage" in got["z"]
        q = {cid for cid in "abcz" if "quake" in got[cid]}
        assert q in (set(), set("abcz"))                             # 地震全區一起
        for cid in "abcz":
            assert len(got[cid]) <= 4                                # 仍受每日上限控制
    assert 5 <= len(hit_days) <= 40                                  # 不同天有變化
    assert far_same < len(hit_days)                                  # 別棟的獨立擲骰
    s2 = scoped_sched(lib)
    assert all(s2._generate(plain("b"), d) == s._generate(plain("b"), d) for d in sorted(hit_days))


def test_real_library_building_config():
    blds = load_buildings(ROOT / "characters" / "_events.yaml")
    assert blds["ahqing"] == blds["boyu"] == blds["xiaoyu"] == blds["yiheng"] != blds.get("yunjie")
    import yaml
    lib = yaml.safe_load((ROOT / "characters" / "_events.yaml").read_text(encoding="utf-8"))["events"]
    sc = {e["id"]: e.get("scope") for e in lib}
    assert sc["power_outage"] == sc["water_outage"] == "building" and sc["earthquake"] == "area"


async def test_cross_events_do_not_push_over_cap(db, clock):
    clock.t = ts(2026, 12, 22, 23)
    cross = [{"id": "c1", "prob": 1.0, "window": ["20:00", "21:00"], "texts": {"pp": "一起吃飯", "qq": "一起吃飯"}}]
    s = Scheduler(db, clock, rf, event_library=[ev(f"e{i}", prob=1.0) for i in range(8)], crossovers=cross)
    plan = await s.plan_for(plain(), "2026-12-22")
    assert len(plan["events"]) == 4 and plan["events"][-1]["src"] == "cross"


# ---------- 5. 兩週內的回想 ----------
async def test_recent_life_recalls_memorable_events_and_arcs(db, clock):
    clock.t = ts(2026, 12, 23, 20)            # 週三
    ch = make_char(arcs=[{"id": "launch", "text": "在趕新功能上線", "phases": [{"text": "上線了", "days": 2}]}])
    s = Scheduler(db, clock, rf, event_library=[])
    s.arcs = ArcManager(db, clock, rf)

    async def put(ds, events):
        await db.execute("INSERT OR REPLACE INTO daily_plans(character_id,date,plan_json) VALUES (?,?,?)",
                         (ch.id, ds, json.dumps({"date": ds, "jitter": [], "cross": [], "events": events},
                                                ensure_ascii=False)))
    flu = {"id": "cold", "src": "lib", "text": "感冒了，喉嚨痛", "lo": 7, "hi": 23, "memo": True, "lasts": 3, "day": 1}
    await put("2026-12-16", [flu, {"id": "tea", "src": "lib", "text": "喝珍奶", "lo": 14, "hi": 15}])
    await put("2026-12-17", [{**flu, "src": "cont", "day": 2, "text": "感冒第二天"}])
    await put("2026-12-18", [{**flu, "src": "cont", "day": 3, "text": "感冒第三天"}])
    await put("2026-12-01", [{"id": "old", "src": "lib", "text": "很久以前的事", "lo": 9, "hi": 10, "memo": True}])
    await put("2026-12-21", [{"id": "viral", "src": "own", "text": "圖被轉爆了", "lo": 18, "hi": 23, "memo": True}])
    await db.execute("INSERT INTO story_arcs(character_id, arc_id, started_at, phase_idx, phase_started_at, ended_at)"
                     " VALUES (?,?,?,?,?,?)", (ch.id, "launch", ts(2026, 12, 12, 10), 1, ts(2026, 12, 13, 10),
                                               ts(2026, 12, 14, 9)))
    lines = await s.recent_life(ch)
    assert len(lines) == 3
    assert "前天" in lines[0] and "圖被轉爆了" in lines[0]
    assert "上禮拜三起連續 3 天" in lines[1] and "感冒了，喉嚨痛" in lines[1]
    assert "在趕新功能上線" in lines[2] and "已經結束" in lines[2]
    assert not any("珍奶" in x or "很久以前" in x for x in lines)
    te = await s.today_events(ch)
    assert sum("已經" in x for x in te) <= 3 and any("感冒" in x for x in te)
    assert await s.recent_life(ch, limit=1) == lines[:1]
