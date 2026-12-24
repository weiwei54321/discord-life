"""交叉審查修正：兵役設定、忘了追問的道歉要重查、互惠揭露判斷、心事改版相容、天氣事件回想、多日事件與大樓說法。"""
from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml

from companion.behavior import life
from companion.state import quarrel as q
from companion.state.schedule import Scheduler
from companion.types import Obj, Relationship
from human_helpers import make_char, make_ctx, ts

ROOT = Path(__file__).resolve().parents[1]
DAY = 86400.0


def _yaml(cid: str) -> dict:
    return yaml.safe_load((ROOT / "characters" / f"{cid}.yaml").read_text(encoding="utf-8"))


# ================================================================ 1. 兵役 / 制度設定
def test_boyu_military_service_is_one_year():
    ident = _yaml("boyu")["identity"]
    assert "一年" in ident and "四個月" not in ident
    for cid in ("ahqing", "xiaoyu", "yiheng", "yunjie", "boyu"):
        assert "四個月的兵" not in json.dumps(_yaml(cid), ensure_ascii=False), cid


# ================================================================ 2. 忘了追問的道歉要重查
class Rng:
    def __init__(self, v):
        self.v = v

    def random(self):
        return self.v


async def _eng(db, clock):
    clock.t = ts(2026, 12, 21, 14)
    ch = make_char(id="c1")
    await db.execute("INSERT OR IGNORE INTO relationships(character_id,user_id,affection,trust,familiarity,longing,"
                     "stage,nickname,last_interaction_at,msg_count) VALUES ('c1',1,50,40,30,0,'close','',0,10)")
    await db.execute("INSERT INTO memories(character_id,subject_user_id,category,content,keywords,sensitivity,"
                     "created_at,due_at,followup_question,followup_done) "
                     "VALUES('c1',1,'event','週五要去面試','[\"面試\"]','normal',?,?,'面試結果如何',0)",
                     (clock.now() - 5 * DAY, clock.now() - 60 * 3600))
    return q.TensionEngine(db, clock), ch


async def _msg(db, role, text, at, author=1):
    await db.execute("INSERT INTO messages(character_id,author_id,role,content,created_at,scope_key) "
                     "VALUES('c1',?,?,?,?,'dm:1')", (author, role, text, at))


async def test_own_fault_still_fires_when_unrelated(db, clock):
    eng, ch = await _eng(db, clock)
    await _msg(db, "user", "今天吃了牛肉麵", clock.now() - DAY)
    what = await eng.check_own_fault(ch, 1, Rng(0.0))
    assert "面試" in what
    assert await eng.take_own_fault(ch, 1, "剛下班好餓") == what


async def test_own_fault_void_when_followup_done_after_pending(db, clock):
    eng, ch = await _eng(db, clock)
    assert await eng.check_own_fault(ch, 1, Rng(0.0))
    await db.execute("UPDATE memories SET followup_done=1")          # 同一次主動檢查已經送出追問
    assert await eng.take_own_fault(ch, 1) == ""


async def test_own_fault_void_when_user_already_told_result(db, clock):
    eng, ch = await _eng(db, clock)
    assert await eng.check_own_fault(ch, 1, Rng(0.0))
    await _msg(db, "user", "欸我面試上了！", clock.now() - 2 * DAY)     # 對方自己講了結果、角色只回恭喜
    await _msg(db, "assistant", "恭喜！！", clock.now() - 2 * DAY + 60)
    assert await eng.take_own_fault(ch, 1) == ""


async def test_own_fault_not_recorded_when_already_talked(db, clock):
    eng, ch = await _eng(db, clock)
    await _msg(db, "assistant", "對了你面試結果怎樣", clock.now() - 3 * DAY)   # 角色其實問過了
    assert await eng.check_own_fault(ch, 1, Rng(0.0)) == ""


async def test_own_fault_void_when_this_turn_mentions_it(db, clock):
    eng, ch = await _eng(db, clock)
    assert await eng.check_own_fault(ch, 1, Rng(0.0))
    assert await eng.take_own_fault(ch, 1, "跟你說面試結果出來了") == ""


async def test_own_fault_ignores_messages_before_followup(db, clock):
    eng, ch = await _eng(db, clock)
    await _msg(db, "user", "我週五要去面試", clock.now() - 6 * DAY)       # 建立追問之前講的不算
    assert await eng.check_own_fault(ch, 1, Rng(0.0))


def test_followup_mentioned_heuristic():
    m = {"content": "週五要去面試", "keywords": '["面試"]', "followup_question": "面試結果如何"}
    assert q.followup_mentioned(m, "面試上了")
    assert not q.followup_mentioned(m, "今天好冷")
    assert not q.followup_mentioned({"content": "下週要考期末考", "keywords": '["工作"]'}, "工作好累")


# ================================================================ 3. 互惠揭露
DISCLOSE_POS = [
    "我最近壓力好大", "我跟男友分手了", "今天被主管罵了", "其實我最近一直很怕被裁員，沒跟別人說", "我爸住院了",
    "我媽最近身體不太好", "最近一直失眠，好煩", "其實我很自卑", "我很怕一個人", "這件事我沒跟別人說過",
    "我跟我媽又吵架了", "最近好焦慮", "我被裁員了", "我最近心情很差", "偷偷跟你說，我有點喜歡他", "我好想哭",
    "我是不是很沒用，最近壓力很大", "欸我家裡最近在吵離婚", "我昨天去看身心科", "說真的我最近真的撐不下去",
]
DISCLOSE_NEG = [
    "說真的這部好看", "你有心事嗎", "我很怕蟑螂", "你壓力很大嗎", "他跟女友分手了", "這部電影看到想哭", "今天好累喔",
    "笑死我快哭了", "我今天吃了拉麵", "說真的我覺得還好", "你是不是很焦慮？", "你最近還好嗎", "這集劇情好虐，我哭了",
    "被蚊子咬了好癢", "天氣好好喔", "我們老闆超機車", "她最近壓力很大", "有沒有人跟你說過秘密", "你家人還好嗎",
    "哈哈哈好啦", "我也是", "我最近在追新番超好看",
]


@pytest.mark.parametrize("text", DISCLOSE_POS)
def test_self_disclosure_positive(text):
    assert life.is_self_disclosure(text)


@pytest.mark.parametrize("text", DISCLOSE_NEG)
def test_self_disclosure_negative(text):
    assert not life.is_self_disclosure(text)


async def test_reciprocity_needs_two_shares_in_a_week(db, clock):
    clock.t = ts(2026, 12, 22, 21)
    ctx = make_ctx(db, clock, arcs=False, special=False)
    c, p = make_char(), ctx.pipeline
    for i, t in enumerate(["說真的這部好看", "你有心事嗎", "我很怕蟑螂", "今天好累"]):     # 閒聊再多也不算
        await db.execute("INSERT INTO messages(character_id,author_id,role,content,created_at,scope_key) "
                         "VALUES('c1',1,'user',?,?,'dm:1')", (t, clock.now() - (i + 1) * 3600))
    assert await p._user_shared(c, 1, 1) == (False, True)
    await db.execute("INSERT INTO messages(character_id,author_id,role,content,created_at,scope_key) "
                     "VALUES('c1',1,'user','我跟男友分手了',?,'dm:1')", (clock.now() - DAY,))
    assert await p._user_shared(c, 1, 1) == (False, False)
    await db.execute("INSERT INTO messages(character_id,author_id,role,content,created_at,scope_key) "
                     "VALUES('c1',1,'user','今天被主管罵了',?,'dm:1')", (clock.now() - 2 * DAY,))
    assert await p._user_shared(c, 1, 1) == (True, False)


# ================================================================ 4. 小雨的 identity 不搶心事
def test_xiaoyu_identity_leaves_money_worries_to_secret():
    x = _yaml("xiaoyu")
    ident = x["identity"]
    assert "收入不固定" in ident and "難搞" in ident
    for w in ("報價", "尾款", "存款", "焦慮"):
        assert w not in ident, w
    assert "單次達兩萬" in ident and "超過兩萬" not in ident
    first = life.secrets_of(Obj(x))[0]
    assert first["id"] == "underpricing" and "報價" in first["text"]


# ================================================================ 5. 心事改版不改寫既有記憶
def test_real_retired_secrets_keep_old_ids():
    b, x = Obj(_yaml("boyu")), Obj(_yaml("xiaoyu"))
    assert [s["id"] for s in life.secrets_of(b)][2] == "friend_and_gundam"      # 新增的段落接在後面，舊 id 不變
    assert "dad_and_gundam" in [s["id"] for s in life.retired_secrets(b)]
    assert "dad_and_gundam" not in [s["id"] for s in life.secrets_of(b)]
    assert "爸爸" in life.retired_secrets(b)[0]["text"]                     # 舊內容保留，聽過的人記得的是舊版
    assert "not_answering_mom" in [s["id"] for s in life.retired_secrets(x)]


SECRETS = [
    {"id": "new_a", "when": {"trust": 0}, "surface": "s1", "text": "新的第一段", "keys": ["新"]},
    {"id": "new_b", "when": {"trust": 0}, "surface": "s2", "text": "新的第二段", "keys": ["新"]},
    {"id": "old_a", "retired": True, "when": {"trust": 0}, "surface": "s0", "text": "舊的第一段", "keys": ["舊"]},
]


async def test_retired_secret_told_is_remembered_but_not_progress(db, clock):
    clock.t = ts(2026, 12, 22, 21)
    ctx = make_ctx(db, clock, arcs=False, special=False)
    ch = make_char(secrets=SECRETS)
    p = ctx.pipeline
    rel = Relationship("c1", 1, trust=80, familiarity=80, stage="close")
    told = {"told": {"old_a": clock.now() - 9 * DAY, "gone_id": clock.now() - 9 * DAY, "new_a": clock.now() - 5 * DAY}}
    await db.execute("INSERT INTO kv(key,value) VALUES('secret:c1:1',?)", (json.dumps(told),))
    items = await p.secret_progress(ch, 1, rel)
    assert [s["id"] for s in items] == ["new_a", "new_b"]                   # 舊 id、找不到的 id 都不算進度
    assert [bool(s["told_at"]) for s in items] == [True, False]
    ctx_text = await p._secret_context(ch, 1, rel)
    assert "舊的第一段" in ctx_text and "新的第一段" in ctx_text and "新的第二段" not in ctx_text
    assert "s2" in ctx_text                                                 # 下一段仍是新的第二段


async def test_retired_secret_not_told_is_never_mentioned(db, clock):
    clock.t = ts(2026, 12, 22, 21)
    ctx = make_ctx(db, clock, arcs=False, special=False)
    ch = make_char(secrets=SECRETS)
    rel = Relationship("c1", 1, trust=80, familiarity=80, stage="close")
    t = await ctx.pipeline._secret_context(ch, 1, rel)
    assert "舊的" not in t and "s0" not in t and "s1" in t


# ================================================================ 6/7. 排程
def rf(k):
    return random.Random(k)


def plain(cid="pp"):
    return Obj({"id": cid, "name": "測試", "temperament": {"chronotype": "night"},
                "schedule": {"timezone": "Asia/Taipei", "jitter_min": 0, "weekday": [], "weekend": []}})


async def test_recent_life_skips_unsettled_weather_events(db, clock):
    clock.t = ts(2026, 12, 23, 20)
    ch = make_char()
    s = Scheduler(db, clock, rf, event_library=[])

    async def put(ds, events):
        await db.execute("INSERT OR REPLACE INTO daily_plans(character_id,date,plan_json) VALUES (?,?,?)",
                         (ch.id, ds, json.dumps({"date": ds, "jitter": [], "events": events}, ensure_ascii=False)))
    await put("2026-12-20", [{"id": "rain", "src": "lib", "text": "淋成落湯雞", "lo": 9, "hi": 10, "memo": True,
                              "weather": "rain"}])
    await put("2026-12-21", [{"id": "rain2", "src": "lib", "text": "在雨中跑步", "lo": 9, "hi": 10, "memo": True,
                              "weather": "rain", "wx": True}])
    assert any("淋成落湯雞" in x for x in await s.recent_life(ch))            # 沒開真實天氣：照舊
    s.weather = object()                                                     # 開了真實天氣
    lines = await s.recent_life(ch)
    assert not any("淋成落湯雞" in x for x in lines)                          # 沒確定發生：不算
    assert any("在雨中跑步" in x for x in lines)                              # 確定發生：算


def test_scoped_event_variants_consistent_in_building():
    lib = [{"id": "outage", "scope": "building", "prob": 1.0, "window": ["14:00", "16:00"], "tags": ["any"],
            "text": "停電了", "variants": [f"停電說法{i}" for i in range(8)]}]
    s = Scheduler(None, None, rf, event_library=lib, buildings={"a": "old", "b": "old", "c": "old"})
    diff = set()
    for i in range(30):
        ds = (date(2026, 1, 1) + timedelta(days=i)).isoformat()
        texts = {next(e["text"] for e in s._generate(plain(c), ds)["events"] if e["id"] == "outage") for c in "abc"}
        assert len(texts) == 1, ds                                           # 同棟同一天說法一致
        diff |= texts
    assert len(diff) > 2                                                     # 不同天還是有變化


def test_multiday_continuation_respects_days():
    reno = {"id": "reno", "text": "樓上在裝潢", "prob": 0.0, "window": ["09:00", "17:00"], "tags": ["any"],
            "days": "weekday", "lasts_days": 3}
    s = Scheduler(None, None, rf, event_library=[reno])
    planned = s._plan_event(reno, "lib", "custom", 9, 17, 0)
    assert planned["days"] == "weekday"
    fri = {"date": "2026-12-24", "events": [{**planned}]}                   # 週四開始
    p_fri = s._generate(plain(), "2026-12-25", {"prev": fri})                # 週五：延續
    assert any(e["id"] == "reno" for e in p_fri["events"])
    p_sat = s._generate(plain(), "2026-12-26", {"prev": p_fri})              # 週六：平日限定，不延續
    assert not any(e["id"] == "reno" for e in p_sat["events"])
    p_sun = s._generate(plain(), "2026-12-27", {"prev": p_sat})              # 提前結束，之後也不會冒出來
    assert not any(e["id"] == "reno" for e in p_sun["events"])
    old = {k: v for k, v in planned.items() if k != "days"}                  # 舊計畫沒存 days：回頭查事件庫
    p_old = s._generate(plain(), "2026-12-26", {"prev": {"date": "2026-12-25", "events": [old]}})
    assert not any(e["id"] == "reno" for e in p_old["events"])
    p_any = s._generate(plain(), "2026-12-26", {"prev": {"date": "2026-12-25",
                                                          "events": [{**old, "id": "unknown_ev"}]}})
    assert any(e["id"] == "unknown_ev" for e in p_any["events"])             # 查不到設定：照舊延續


def test_ahqing_weekend_wakes_before_shift():
    wk = _yaml("ahqing")["schedule"]["weekend"]
    sleep = next(b for b in wk if b["activity"] == "sleep" and b["from"] == "00:00")
    work = next(b for b in wk if b["activity"] == "work")
    assert sleep["to"] == "06:50" and work["from"] == "07:30"
    gap = (int(work["from"][:2]) * 60 + int(work["from"][3:])) - (int(sleep["to"][:2]) * 60 + int(sleep["to"][3:]))
    assert gap >= 30                                                         # 留出梳洗、通勤時間
