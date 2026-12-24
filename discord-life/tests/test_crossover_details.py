"""角色交集的共享細節：兩個角色、隔天再問都要抽到一樣的細節；沒 details 的舊格式照常運作。"""
from __future__ import annotations

import random
from datetime import date, timedelta

import pytest

from companion.state import crossover as X
from companion.state.schedule import Scheduler
from tests.test_life import EVENTS, make_char, ts

DETAILED = [{
    "id": "dinner", "prob": 1.0, "window": ["20:00", "22:00"],
    "texts": {"c1": "煮多了分給阿晴", "c2": "小雨分了晚餐給自己"},
    "details": {
        "菜色": ["咖哩雞", "番茄炒蛋", "三杯雞", "麻婆豆腐", "滷雞腿"],
        "以恆說的話": ["「盒子不用急著還。」", "「先吃。」", "「煮多了。」"],
        "小插曲": ["煤球跟到門口", "敲了兩次門才聽到", "說了兩次謝謝"],
        "地點": "樓梯間",
    },
}]


def _pairs(note: str) -> str:
    return note.split("——", 1)[1].split("。被問到", 1)[0]


def test_pick_details_fixed_by_event_and_date_not_global_rng():
    ev = DETAILED[0]
    a = X.pick_details(ev, "2026-12-22")
    random.seed(12345)                                   # 動到全域 rng 也不影響
    random.random()
    assert X.pick_details(ev, "2026-12-22") == a
    assert [k for k, _ in a] == ["菜色", "以恆說的話", "小插曲", "地點"]
    assert dict(a)["地點"] == "樓梯間"                    # 單一字串也可以
    assert all(v in ev["details"][k] or v == ev["details"][k] for k, v in a)


def test_details_change_with_date_and_event():
    ev = DETAILED[0]
    days = [(date(2026, 12, 1) + timedelta(days=i)).isoformat() for i in range(20)]
    assert len({tuple(X.pick_details(ev, d)) for d in days}) > 3
    other = {**ev, "id": "dinner2"}
    assert any(X.pick_details(ev, d) != X.pick_details(other, d) for d in days)


def test_no_details_is_backward_compatible():
    ev = EVENTS[0]
    assert X.pick_details(ev, "2026-12-22") == []
    assert X.details_note(ev, "2026-12-22", 20.0) == ""
    assert X.pick_details({**ev, "details": "亂寫"}, "2026-12-22") == []
    assert X.pick_details({**ev, "details": {"空": [], "沒值": None}}, "2026-12-22") == []


def test_details_note_has_time_and_no_make_up_rule():
    note = X.details_note(DETAILED[0], "2026-12-22", 20.25)
    assert "大約時間：20:15" in note and "不記得" in note and "不要自己編" in note
    for k, v in X.pick_details(DETAILED[0], "2026-12-22"):
        assert f"{k}：{v}" in note


@pytest.mark.asyncio
async def test_both_characters_get_same_details_today_and_tomorrow(db, clock):
    clock.t = ts(2026, 12, 22, 21)
    s = Scheduler(db, clock, random.Random, event_library=[], crossovers=DETAILED)
    a, b = make_char(id="c1"), make_char(id="c2", name="阿晴")
    ta, tb = await s.today_events(a), await s.today_events(b)
    assert len(ta) == 2 and ta[0].startswith("（昨天）")     # prob 1.0：昨天也發生過，兩筆都留
    assert _pairs(ta[0]) != _pairs(ta[1])                # 不同天，細節不同
    ta, tb = ta[1:], tb[1:]
    assert ta[0].startswith("煮多了分給阿晴（") and tb[0].startswith("小雨分了晚餐給自己（")
    assert _pairs(ta[0]) == _pairs(tb[0])
    assert "大約時間：20:00" in ta[0]
    fresh = Scheduler(db, clock, random.Random, event_library=[], crossovers=DETAILED)   # 重開機再算一次
    assert (await fresh.today_events(a))[1:] == ta
    clock.t = ts(2026, 12, 23, 12)                       # 隔天被問起：一樣的細節
    ya, yb = await s.today_events(a), await s.today_events(b)
    assert ya[0].startswith("（昨天）煮多了分給阿晴") and yb[0].startswith("（昨天）小雨分了晚餐給自己")
    assert _pairs(ya[0]) == _pairs(yb[0]) == _pairs(ta[0])


@pytest.mark.asyncio
async def test_old_format_prompt_text_unchanged(db, clock):
    clock.t = ts(2026, 12, 22, 21)
    s = Scheduler(db, clock, random.Random, event_library=[], crossovers=EVENTS)
    assert await s.today_events(make_char(id="c1")) == ["（昨天）煮多了分給阿晴", "煮多了分給阿晴"]


def test_real_file_details_are_well_formed():
    lib = X.load_crossovers("characters/_crossovers.yaml")
    assert all(e.get("details") for e in lib)
    for ev in lib:
        det = ev["details"]
        assert isinstance(det, dict) and 2 <= len(det) <= 6, ev["id"]
        for slot, cands in det.items():
            cands = cands if isinstance(cands, list) else [cands]
            assert cands and all(isinstance(c, str) and c.strip() for c in cands), (ev["id"], slot)
            assert "今天" not in "".join(cands), (ev["id"], slot)
        assert X.pick_details(ev, "2026-12-22")


def test_time_slot_in_details_suppresses_auto_time():
    """details 已經有時間槽位時，不再自動加「大約時間」，免得兩個時間打架。"""
    ev = {**DETAILED[0], "details": {"時間點": "下午一點多", "菜色": ["咖哩雞"]}}
    note = X.details_note(ev, "2026-12-22", 20.25)
    assert "大約時間" not in note and "時間點：下午一點多" in note
    assert "大約時間：20:15" in X.details_note(DETAILED[0], "2026-12-22", 20.25)


def test_real_file_no_time_slots_and_no_persona_contradictions():
    """真實檔案：事件時間一律由 window 自動產生，不另寫時間槽位；已知與人設矛盾的寫法不再出現。"""
    lib = X.load_crossovers("characters/_crossovers.yaml")
    for ev in lib:
        assert not any(X._is_time_slot(k) for k in ev["details"]), ev["id"]
    def blob(eid):
        ev = next(e for e in lib if e["id"] == eid)
        return repr(ev.get("texts")) + repr(ev["details"])
    assert "柴犬" not in blob("douhua_babysit")                     # 豆花是白色米克斯
    assert "美式" not in blob("yunjie_scolds_allnighter")           # 小雨喝咖啡會心悸
    assert "追劇" not in blob("ahqing_talks_back") and "四點" not in blob("ahqing_talks_back")  # 阿晴早起派
    assert "後悔唸太兇" not in blob("yunjie_scolds_allnighter")     # 只有芸姐知道的心裡話
    assert "煤球" not in repr(next(e for e in lib if e["id"] == "yiheng_fix_tablet")["details"]["小插曲"])  # 發生在以恆家門口
