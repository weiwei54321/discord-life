"""一年後還像人：大事不會一再發生、結果類事件要有前置、說法輪流換、交集看身體狀況。"""
import collections
import json
import random
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from companion.config import load_characters, load_config
from companion.state.arcs import ArcManager
from companion.state.crossover import load_crossovers, pick_for_day, pick_text
from companion.state.schedule import Scheduler
from companion.types import Obj
from human_helpers import TZ, ts

ROOT = Path(__file__).resolve().parents[1]


def rf(k):
    return random.Random(k)


def plain(cid="pp", events=None, arcs=None):
    d = {"id": cid, "name": "測試", "temperament": {"chronotype": "night"},
         "schedule": {"timezone": "Asia/Taipei", "jitter_min": 0, "weekday": [], "weekend": [],
                      "random_events": events or []}}
    if arcs:
        d["arcs"] = arcs
    return Obj(d)


def own(id, **kw):
    base = {"id": id, "text": f"事件{id}", "prob": 1.0, "window": ["14:00", "16:00"]}
    base.update(kw)
    return base


def iso(d0, i):
    return (d0 + timedelta(days=i)).isoformat()


async def run_days(s, clock, ch, n, d0=date(2026, 1, 1)):
    """一天一天往前走（每天晚上排當天的計畫），回傳 [(日期, 事件 id 清單, 事件)]。"""
    out = []
    for i in range(n):
        d = d0 + timedelta(days=i)
        clock.t = ts(d.year, d.month, d.day, 23)
        plan = await s.plan_for(ch, d.isoformat())
        out.append((d.isoformat(), [e["id"] for e in plan["events"]], plan["events"]))
    return out


# ---------- 冷卻、每年上限、只發生一次 ----------
async def test_cooldown_cap_and_once(db, clock):
    ch = plain(events=[own("milestone", cooldown_days=10, max_per_year=3),
                       own("lifetime", once=True, window=["17:00", "18:00"]),
                       own("normal", window=["19:00", "20:00"])])
    s = Scheduler(db, clock, rf, event_library=[], max_events_per_day=8)
    days = await run_days(s, clock, ch, 120)
    hit = [i for i, (_d, ids, _e) in enumerate(days) if "milestone" in ids]
    assert hit == [0, 11, 22]                                  # 隔 10 天冷卻、一年最多 3 次
    assert sum("lifetime" in ids for _d, ids, _e in days) == 1
    assert all("normal" in ids for _d, ids, _e in days)       # 沒設的照舊
    # 重開機（新的 Scheduler、同一個 DB）往後排，結果跟一路排下來一樣
    s2 = Scheduler(db, clock, rf, event_library=[], max_events_per_day=8)
    more = await run_days(s2, clock, ch, 30, date(2026, 5, 1))
    assert not any("lifetime" in ids or "milestone" in ids for _d, ids, _e in more)


async def test_shared_library_cooldown_and_own_id_overrides_library(db, clock):
    lib = [{"id": "prize", "text": "集點換到公仔", "prob": 1.0, "window": ["10:00", "11:00"], "tags": ["any"],
            "cooldown_days": 5},
           {"id": "crunch", "text": "共用版的趕工", "prob": 1.0, "window": ["10:00", "11:00"], "tags": ["any"]}]
    ch = plain(events=[own("crunch", text="自己的趕稿", prob=0.0)])
    s = Scheduler(db, clock, rf, event_library=lib)
    days = await run_days(s, clock, ch, 20)
    assert [i for i, (_d, ids, _e) in enumerate(days) if "prize" in ids] == [0, 6, 12, 18]
    assert not any("crunch" in ids for _d, ids, _e in days)    # 角色自己有同 id 的事件 → 不擲共用版


# ---------- 前置條件（after） ----------
async def test_after_needs_precondition_and_happens_once_per_run(db, clock):
    ch = plain(events=[own("approved", after={"ids": ["crunch"], "within_days": 3})])
    s = Scheduler(db, clock, rf, event_library=[])

    async def put(ds, ids):
        await db.execute("INSERT INTO daily_plans(character_id,date,plan_json) VALUES (?,?,?)",
                         (ch.id, ds, json.dumps({"date": ds, "cross": [], "events": [
                             {"id": i, "src": "own", "text": i, "lo": 14, "hi": 15} for i in ids]})))
    await put("2026-01-03", ["crunch"])
    await put("2026-01-04", ["crunch"])
    got = {}
    for i in range(14):
        ds = iso(date(2026, 1, 1), i)
        d = date.fromisoformat(ds)
        clock.t = ts(d.year, d.month, d.day, 23)
        got[ds] = [e["id"] for e in (await s.plan_for(ch, ds))["events"]]
    approved = [ds for ds, ids in got.items() if "approved" in ids]
    assert approved == ["2026-01-05"]                          # 趕過稿之後才過稿，一次趕稿只過一次


async def test_after_can_point_to_arc_phase(db, clock):
    arc = {"id": "deadline", "text": "趕大案子", "prob_per_week": 0.0, "kinds": ["busy"],
           "phases": [{"text": "剛接", "days": 2}, {"text": "快交了", "days": 2}, {"text": "交了", "days": 1}]}
    ch = plain(events=[own("approved", after={"ids": ["deadline#1"], "within_days": 2})], arcs=[arc])
    s = Scheduler(db, clock, rf, event_library=[])
    s.arcs = ArcManager(db, clock, rf)
    await db.execute("INSERT INTO story_arcs(character_id, arc_id, started_at, phase_idx, phase_started_at)"
                     " VALUES (?,?,?,?,?)", (ch.id, "deadline", ts(2026, 1, 5, 9), 0, ts(2026, 1, 5, 9)))
    days = await run_days(s, clock, ch, 20)
    assert [d for d, ids, _e in days if "approved" in ids] == ["2026-01-07"]   # 弧的第 2 階段才會，而且只一次


# ---------- 說法輪流 ----------
async def test_variants_rotate_evenly(db, clock):
    ch = plain(events=[own("cat", text="貓 A", variants=["貓 B", "貓 C", "貓 D"])])
    s = Scheduler(db, clock, rf, event_library=[])
    days = await run_days(s, clock, ch, 40)
    texts = collections.Counter(e["text"] for _d, _i, evs in days for e in evs)
    assert texts == {"貓 A": 10, "貓 B": 10, "貓 C": 10, "貓 D": 10}
    # 同一天重排（新程序）得到同一句
    s2 = Scheduler(db, clock, rf, event_library=[])
    clock.t = ts(2026, 2, 9, 23)
    assert (await s2.plan_for(ch, "2026-02-09"))["events"][0]["text"] == \
        s._generate(ch, "2026-02-09", await s._gen_ctx(ch, "2026-02-09"))["events"][0]["text"]


# ---------- 劇情弧階段的說法變體 ----------
async def test_arc_phase_variants_stable_within_one_arc(db, clock):
    arc = {"id": "crunch", "text": "趕報告", "prob_per_week": 0.0,
           "phases": [{"text": "開始慌", "variants": ["打開進度才發現什麼都沒有", "看到行事曆才想起來"], "days": 2},
                      {"text": "報告完了", "variants": ["撐完了，倒頭就睡"], "days": 1}]}
    ch = plain(arcs=[arc])
    s = Scheduler(db, clock, rf, event_library=[])
    s.arcs = ArcManager(db, clock, rf)
    clock.t = ts(2026, 3, 2, 10)
    await s.arcs.force_start(ch, "crunch")
    lines1 = [x for x in await s.today_events(ch) if x.startswith("（這幾天）")]
    clock.t = ts(2026, 3, 2, 21)
    assert [x for x in await s.today_events(ch) if x.startswith("（這幾天）")] == lines1
    assert s.arcs.cached_arc(ch.id)["phase_text"] in lines1[0]       # 提示詞的 mention_hint 也拿到同一句
    seen = {s._phase_text(ch, "crunch", 0, iso(date(2026, 1, 1), i * 9), "開始慌") for i in range(30)}
    assert seen == {"開始慌", "打開進度才發現什麼都沒有", "看到行事曆才想起來"}   # 下一次同一個弧才換說法


# ---------- 交集：生病/很累就不出現、冷卻、說法變體 ----------
CROSS = [{"id": "snack", "prob": 1.0, "window": ["21:00", "22:00"],
          "texts": {"pp": "跟 qq 吃鹹酥雞", "qq": "跟 pp 吃鹹酥雞"}}]


async def test_crossover_skipped_for_both_when_one_is_sick(db, clock):
    pp = plain("pp")
    qq = plain("qq", events=[own("flu", text="發燒", effects={"sickness": 0.5}, kinds=["sick"], days="weekday")])
    s = Scheduler(db, clock, rf, event_library=[], crossovers=CROSS)
    clock.t = ts(2026, 1, 1, 23)
    await s.plan_for(qq, "2026-01-01")                         # 兩個角色都排過計畫（交集要看另一方）
    got = {}
    for i in range(1, 8):
        ds = iso(date(2026, 1, 1), i)
        d = date.fromisoformat(ds)
        clock.t = ts(d.year, d.month, d.day, 23)
        a = await s.plan_for(pp, ds)
        b = await s.plan_for(qq, ds)
        has = ["x_snack" in [e["id"] for e in p["events"]] for p in (a, b)]
        assert has[0] == has[1], ds                             # 兩邊一致
        got[ds] = has[0]
    for ds, has in got.items():
        assert has == (date.fromisoformat(ds).weekday() >= 5)   # qq 平日發燒 → 只剩週末會一起吃
    # 新的程序（沒見過 qq）照存下來的決定，不會變卦
    s2 = Scheduler(db, clock, rf, event_library=[], crossovers=CROSS)
    await db.execute("DELETE FROM daily_plans WHERE character_id='pp' AND date='2026-01-05'")
    clock.t = ts(2026, 1, 5, 23)
    assert "x_snack" not in [e["id"] for e in (await s2.plan_for(pp, "2026-01-05"))["events"]]


FLU_ARC = {"id": "flu", "text": "感冒", "prob_per_week": 7.0, "cooldown_days": 3, "kinds": ["sick"],
           "phases": [{"text": "發燒", "days": 2, "effects": {"sickness": 0.5}}]}


async def _cross_by_order(tmp_path, order, n=24):
    """兩個角色照 order 的順序每天推進（current_activity：先推劇情弧再排計畫），回傳每天兩邊有沒有交集＋qq 有沒有生病。"""
    from companion.db import DB
    from conftest import FakeClock
    db = await DB.open(str(tmp_path / f"o{''.join(order)}.db"))
    clock = FakeClock()
    chars = {"pp": plain("pp"), "qq": plain("qq", arcs=[FLU_ARC])}
    s = Scheduler(db, clock, rf, event_library=[], crossovers=CROSS)
    s._chars.update(chars)          # 測試角色沒有角色檔；正式環境沒見過的角色會從角色檔讀（見 _party_char）
    s.arcs = ArcManager(db, clock, rf)
    out = {}
    try:
        for i in range(n):
            d = date(2026, 1, 1) + timedelta(days=i)
            clock.t = ts(d.year, d.month, d.day, 12)
            for cid in order:
                await s.current_activity(chars[cid])
            has = []
            for c in ("pp", "qq"):
                has.append("x_snack" in [e["id"] for e in (await s.plan_for(chars[c], d.isoformat()))["events"]])
            has = tuple(has)
            arc = await s.arcs.arc_on(chars["qq"], d)
            out[d.isoformat()] = (has, bool(arc))
    finally:
        await db.close()
    return out


async def test_crossover_skip_does_not_depend_on_who_plans_first(tmp_path):
    """交集要不要跳過不受排程順序影響：舊版是先排計畫的人決定，對方當天的感冒弧還沒擲 → 照樣一起吃消夜，
    結果存進 kv 就定住了（審查員在種子 c 看到阿晴感冒第 0 天還有交集）。現在兩種順序結果一模一樣。"""
    a = await _cross_by_order(tmp_path, ("pp", "qq"))
    b = await _cross_by_order(tmp_path, ("qq", "pp"))
    assert a == b
    sick_days = [ds for ds, (_h, sick) in a.items() if sick]
    assert sick_days and any(not sick for _h, sick in a.values())
    for ds, (has, sick) in a.items():
        assert has[0] == has[1], ds                             # 兩邊一致
        assert has[0] == (not sick), ds                         # qq 感冒那天（含第 0 天）就不吃；沒事的日子照吃


def test_crossover_skip_stable_across_processes_and_order(tmp_path):
    """真的角色與交集庫：換 PYTHONHASHSEED、換一個程序、換排程順序，每天的交集都一樣。"""
    import subprocess
    import sys
    code = r"""
import asyncio, json, random, sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from companion.config import load_config, load_characters
from companion.db import DB
from companion.state.arcs import ArcManager
from companion.state.schedule import Scheduler
class C:
    t = 0.0
    def now(self): return self.t
async def main(path, rev):
    chars = load_characters(load_config("config.yaml"))
    ids = sorted(chars, reverse=rev == "1")
    db = await DB.open(path); clock = C(); rf = lambda k: random.Random("ord" + k)
    s = Scheduler(db, clock, rf, crossover_rate=1.5); s.arcs = ArcManager(db, clock, rf)
    start = datetime(2026, 1, 1, 22, tzinfo=ZoneInfo("Asia/Taipei")); out = {}
    for d in range(60):
        clock.t = (start + timedelta(days=d)).timestamp(); ds = (start + timedelta(days=d)).date().isoformat()
        for c in ids:
            await s.current_activity(chars[c])
        for c in sorted(ids):
            p = await s.plan_for(chars[c], ds)
            out[c + ds] = sorted(e["id"] for e in p["events"] if e.get("src") == "cross")
    await db.close(); print(json.dumps(out, sort_keys=True))
asyncio.run(main(sys.argv[1], sys.argv[2]))
"""
    import os
    res = []
    for i, (hs, rev) in enumerate((("0", "0"), ("123", "1"), ("987", "0"))):
        env = dict(os.environ, PYTHONHASHSEED=hs)
        r = subprocess.run([sys.executable, "-c", code, str(tmp_path / f"p{i}.db"), rev], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr[-2000:]
        res.append(json.loads(r.stdout.strip().splitlines()[-1]))
    assert res[0] == res[1] == res[2]
    assert sum(len(v) for v in res[0].values()) > 10           # 真的有交集發生


async def test_crossover_followup_needs_prerequisite_that_really_happened(db, clock):
    lib = [{"id": "dinner", "prob": 1.0, "months": [1], "window": ["20:00", "21:00"],
            "texts": {"pp": "送晚餐", "qq": "收到晚餐"}},
           {"id": "lunchbox", "prob": 1.0, "after": {"id": "dinner", "within_days": 2}, "window": ["20:00", "21:00"],
            "texts": {"pp": "收回便當盒", "qq": "還便當盒"}}]
    pp, qq = plain("pp"), plain("qq")
    s = Scheduler(db, clock, rf, event_library=[], crossovers=lib)
    s._chars.update({"pp": pp, "qq": qq})
    await db.execute("INSERT INTO daily_plans(character_id,date,plan_json) VALUES ('qq','2026-01-31',?)",
                     (json.dumps({"date": "2026-01-31", "events": [
                         {"id": "flu", "src": "own", "text": "發燒", "lo": 8, "hi": 23, "effects": {"sickness": 0.6}}]}),))
    clock.t = ts(2026, 2, 1, 23)
    ids = [e["id"] for e in (await s.plan_for(pp, "2026-02-01"))["events"]]
    assert "x_lunchbox" not in ids                             # 1/31 有人發燒沒送成晚餐 → 2/1 不會還便當盒
    assert (await s._cross_saved("2026-01-31")) == ["dinner"]


def test_crossover_cooldown_and_shared_variant_index():
    lib = [{"id": "chat", "prob": 0.4, "cooldown_days": 3, "texts": {"a": "A0", "b": "B0"},
            "variants": {"a": ["A1", "A2"], "b": ["B1", "B2"]}}]
    ok = lambda e, d: True   # noqa: E731
    hits = [i for i in range(120) if pick_for_day(lib, iso(date(2026, 1, 1), i), rf, ok)]
    gaps = {b - a for a, b in zip(hits, hits[1:])}
    assert len(hits) >= 8 and min(gaps) >= 4                   # 前 3 天骰子擲中過就不算
    no_cd = [{**lib[0], "cooldown_days": 0}]
    assert len(hits) < sum(bool(pick_for_day(no_cd, iso(date(2026, 1, 1), i), rf, ok)) for i in range(120))
    seen = set()
    for i in range(40):
        ds = iso(date(2026, 1, 1), i)
        ta, tb = pick_text(lib[0], "a", ds, rf), pick_text(lib[0], "b", ds, rf)
        assert ta[1] == tb[1]                                  # 同一天兩個人抽到同一個序號
        seen.add(ta)
    assert seen == {"A0", "A1", "A2"}


# ---------- 真實內容的檢查 ----------
def _char_files():
    return sorted(p for p in (ROOT / "characters").glob("*.yaml") if not p.name.startswith("_"))


def _all_events():
    out = []
    for p in _char_files():
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        for ev in (d.get("schedule") or {}).get("random_events") or []:
            out.append((p.stem, ev))
    for ev in yaml.safe_load((ROOT / "characters" / "_events.yaml").read_text(encoding="utf-8"))["events"]:
        out.append(("_events", ev))
    return out


def test_finally_milestones_are_rare():
    """「終於…」這種里程碑一年最多兩次；劇情弧一年會走好幾次，階段文字不寫「終於」。"""
    for who, ev in _all_events():
        texts = [ev["text"]] + list(ev.get("variants") or [])
        if any("終於" in t for t in texts):
            assert ev.get("once") or (ev.get("max_per_year") is not None and ev["max_per_year"] <= 2), (who, ev["id"])
    for p in _char_files():
        for arc in yaml.safe_load(p.read_text(encoding="utf-8")).get("arcs") or []:
            for ph in arc["phases"]:
                assert not any("終於" in t for t in [ph["text"]] + list(ph.get("variants") or [])), (p.stem, arc["id"])
    for ev in load_crossovers(ROOT / "characters" / "_crossovers.yaml"):
        allt = list(ev["texts"].values()) + [t for v in (ev.get("variants") or {}).values() for t in v]
        assert not any("終於" in t for t in allt), ev["id"]


def test_frequent_events_have_variants():
    """常發生的角色事件（每天 ≥ 5%，一年十幾次以上）至少要有三種說法（有次數上限/前置的除外）。"""
    for who, ev in _all_events():
        if who == "_events" or ev.get("max_per_year") is not None or ev.get("once") or ev.get("after"):
            continue
        if float(ev.get("prob", 0.1)) >= 0.05:
            assert 1 + len(ev.get("variants") or []) >= 3, (who, ev["id"])


def test_real_crossovers_have_variants_and_frequent_ones_cool_down():
    chars = load_characters(load_config())
    for ev in load_crossovers(ROOT / "characters" / "_crossovers.yaml"):
        var = ev.get("variants") or {}
        assert set(var) <= set(ev["texts"]), ev["id"]
        assert all("今天" not in t for v in var.values() for t in v), ev["id"]
        if float(ev.get("prob", 0.04)) >= 0.03 and not ev.get("after"):
            assert ev.get("cooldown_days"), ev["id"]
        if len(ev["texts"]) == 2:
            assert set(var) == set(ev["texts"]) and len({len(v) for v in var.values()}) == 1, ev["id"]
    assert chars    # 角色檔都讀得到


def test_real_result_events_have_prerequisites():
    evs = {(who, ev["id"]): ev for who, ev in _all_events()}
    assert evs[("xiaoyu", "client_approved")].get("after")
    assert evs[("boyu", "code_finally_runs")].get("after")
    assert evs[("boyu", "ranked_promo")]["max_per_year"] <= 2


async def test_one_real_year_has_no_overused_line(db, clock):
    """真實角色跑一年（含劇情弧）：同一句話不超過 12 次、「終於」不超過 2 次、過稿前一定趕過稿。"""
    chars = load_characters(load_config())
    s = Scheduler(db, clock, rf)
    s.arcs = ArcManager(db, clock, rf)
    texts = collections.Counter()
    xiaoyu = []
    d0 = date(2027, 1, 1)
    for i in range(365):
        d = d0 + timedelta(days=i)
        clock.t = datetime(d.year, d.month, d.day, 22, tzinfo=TZ).timestamp()
        for cid in ("xiaoyu", "boyu"):
            ch = chars[cid]
            await s.arcs.advance(ch)
            plan = await s.plan_for(ch, d.isoformat())
            arc = s.arcs.cached_arc(cid)
            for e in plan["events"]:
                if e["src"] != "cont":
                    texts[(cid, e["text"])] += 1
            if cid == "xiaoyu":
                xiaoyu.append((plan["events"], arc and arc["arc_id"]))
    (who, line), n = texts.most_common(1)[0]
    assert n <= 12, (who, line, n)
    assert all(n <= 2 for (who, t), n in texts.items() if "終於" in t)
    for i, (evs, _a) in enumerate(xiaoyu):
        if any(e["id"] == "client_approved" for e in evs):
            win = xiaoyu[max(0, i - 6):i + 1]
            assert any(e["id"] == "deadline_crunch" for w, _ in win for e in w) or any(a == "big_deadline" for _, a in win)


async def test_memorable_crossover_shows_up_in_recent_life(db, clock):
    """交集可以標 memorable：之後兩週內會出現在「最近發生過的事」；也能只對其中一方算。"""
    lib = [{"id": "hotpot", "prob": 1.0, "window": ["19:00", "21:00"], "memorable": {"pp": True, "qq": False},
            "texts": {"pp": "跟 qq 吃火鍋", "qq": "跟 pp 吃火鍋"}}]
    pp, qq = plain("pp"), plain("qq")
    s = Scheduler(db, clock, rf, event_library=[], crossovers=lib)
    s._chars.update({"pp": pp, "qq": qq})
    clock.t = ts(2026, 3, 1, 23)
    for ch in (pp, qq):
        await s.plan_for(ch, "2026-03-01")
    clock.t = ts(2026, 3, 3, 21)
    assert any("跟 qq 吃火鍋" in x for x in await s.recent_life(pp))
    assert not any("吃火鍋" in x for x in await s.recent_life(qq))
    real = load_crossovers(ROOT / "characters" / "_crossovers.yaml")
    assert 8 <= sum(1 for e in real if e.get("memorable")) < len(real) // 2   # 只標值得提的，不是每件小事都記
