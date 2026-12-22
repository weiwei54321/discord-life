"""特殊日子：農曆節日表、生日/紀念日偵測、每日去重、proactive 整合（安靜時段、proactive_on、午夜祝福）。"""
import random
from datetime import date

import pytest

from companion.behavior import decide
from companion.state.calendar import (LUNAR, SpecialDays, holidays_on, mothers_day, parse_birthday, qingming,
                                      should_greet_now)
from companion.types import Activity, Relationship
from human_helpers import FakeSender, ScriptLLM, appraisal_json, dm_msg, make_char, make_ctx, ts


def names(d):
    return [n for n, _ in holidays_on(d)]


# ------------------------------------------------------------------ 節日表
def test_lunar_spot_checks():
    assert "春節" in names(date(2027, 2, 6))            # 題目指定
    assert "中秋節" in names(date(2026, 9, 25))         # 題目指定
    assert "春節" in names(date(2026, 2, 17)) and "除夕" in names(date(2026, 2, 16))
    assert "元宵節" in names(date(2026, 3, 3))          # 春節 + 14
    assert "端午節" in names(date(2026, 6, 19)) and "端午節" in names(date(2028, 5, 28))
    assert "七夕" in names(date(2026, 8, 19)) and "七夕" in names(date(2035, 8, 10))
    assert "春節" in names(date(2034, 2, 19)) and "中秋節" in names(date(2033, 9, 8))   # 2033 年問題採官方曆書
    assert "中秋節" in names(date(2028, 10, 3)) and "中秋節" in names(date(2031, 10, 1))
    assert names(date(2026, 9, 24)) == [] and names(date(2027, 2, 5)) == ["除夕"]


def test_table_is_complete_and_sane():
    assert sorted(LUNAR) == list(range(2026, 2036))
    for y, t in LUNAR.items():
        cny, dw, qx, zq = (date(y, *t[k]) for k in ("春節", "端午", "七夕", "中秋"))
        assert date(y, 1, 21) <= cny <= date(y, 2, 20)            # 春節只會落在 1/21~2/20
        # 農曆 5/5 → 7/7 隔 60~62 天；7/7 → 8/15 隔 37~38 天（月長 29/30 天）
        gap = (qx - dw).days
        assert 60 <= gap <= 62 or 89 <= gap <= 92, (y, gap)     # 5~7 月間有閏月（2028 閏五月）時多一個月
        assert 37 <= (zq - qx).days <= 38, y


def test_fixed_and_computed_holidays():
    assert "清明節" in names(date(2026, 4, 5))
    assert qingming(2026) == date(2026, 4, 5) and qingming(2028) == date(2028, 4, 4)
    assert qingming(2027) == date(2027, 4, 5) and qingming(2030) == date(2030, 4, 5)
    assert mothers_day(2026) == date(2026, 5, 10) and mothers_day(2027) == date(2027, 5, 9)
    assert mothers_day(2026).weekday() == 6
    assert "母親節" in names(date(2026, 5, 10)) and "父親節" in names(date(2026, 8, 8))
    for d, n in [(date(2026, 1, 1), "元旦"), (date(2026, 2, 14), "情人節"), (date(2026, 12, 25), "聖誕節"),
                 (date(2026, 12, 31), "跨年"), (date(2026, 10, 10), "國慶日"), (date(2026, 2, 28), "和平紀念日")]:
        assert n in names(d)
    assert names(date(2026, 12, 20)) == []


def test_parse_birthday():
    assert parse_birthday("3/14") == "03-14" and parse_birthday("03-14") == "03-14"
    assert parse_birthday("他的生日是 3月14日") == "03-14"
    assert parse_birthday("13-40") is None and parse_birthday("沒有日期") is None


# ------------------------------------------------------------------ due()
async def seed_rel(db, uid=1, stage="acquaintance", dm=500):
    await db.execute(
        "INSERT OR REPLACE INTO relationships(character_id,user_id,affection,trust,familiarity,longing,stage,nickname,"
        "last_interaction_at,msg_count,dm_channel_id) VALUES ('c1',?,50,40,30,0.0,?,'',0,10,?)", (uid, stage, dm))


async def test_birthday_from_settings_and_memory(db, clock):
    ch = make_char()
    sd = SpecialDays(db, clock)
    clock.t = ts(2026, 12, 20, 9)
    assert await sd.due(ch, 1) == []
    await db.execute("INSERT INTO user_settings(user_id, birthday) VALUES (1,'12-20')")
    due = await sd.due(ch, 1)
    assert [d["kind"] for d in due] == ["birthday"] and due[0]["key"] == "birthday:2026-12-20"
    clock.t = ts(2026, 12, 21, 9)
    assert await sd.due(ch, 1) == []
    # 沒設定時從記憶解析
    await db.execute("DELETE FROM user_settings")
    await db.execute(
        "INSERT INTO memories(character_id, subject_user_id, category, content, keywords, importance, created_at,"
        " updated_at) VALUES ('c1',1,'fact','他的生日是 12月21日','[\"生日\"]',4,0,0)")
    assert (await sd.due(ch, 1))[0]["kind"] == "birthday"
    # 被取代的記憶不算
    await db.execute("UPDATE memories SET superseded_by=99")
    assert await sd.due(ch, 1) == []


async def test_leap_birthday_celebrated_feb_28_in_common_year(db, clock):
    sd = SpecialDays(db, clock)
    await db.execute("INSERT INTO user_settings(user_id, birthday) VALUES (1,'02-29')")
    clock.t = ts(2027, 2, 28, 9)
    assert [d["kind"] for d in await sd.due(make_char(), 1)] == ["birthday", "holiday"]   # 同日也是和平紀念日
    clock.t = ts(2028, 2, 28, 9)
    assert [d["kind"] for d in await sd.due(make_char(), 1)] == ["holiday"]


async def test_anniversary_milestones(db, clock):
    sd, ch = SpecialDays(db, clock), make_char()
    first = ts(2026, 6, 1, 12)
    await db.execute("INSERT INTO messages(character_id, channel_id, author_id, role, content, created_at, scope_key)"
                     " VALUES ('c1',500,1,'user','hi',?,'dm:1')", (first,))
    clock.t = ts(2026, 9, 9, 9)               # 6/1 + 100 天 = 9/9
    due = await sd.due(ch, 1)
    assert due and due[0]["kind"] == "anniversary" and "100" in due[0]["text"]
    clock.t = ts(2026, 9, 10, 9)
    assert await sd.due(ch, 1) == []
    clock.t = ts(2027, 6, 1, 9)
    due = await sd.due(ch, 1)
    assert due and "一週年" in due[0]["text"]
    clock.t = ts(2028, 6, 1, 9)               # 2028 閏年：365*2=730 天 → 2028-05-31
    assert await sd.due(ch, 1) == []
    clock.t = ts(2028, 5, 31, 9)
    assert "2" in (await sd.due(ch, 1))[0]["text"]


async def test_dedupe_once_per_key_per_day(db, clock):
    sd, ch = SpecialDays(db, clock), make_char()
    clock.t = ts(2027, 2, 6, 10)               # 春節
    items = await sd.due(ch, 1)
    assert [i["name"] for i in items] == ["春節"]
    await sd.mark_sent(ch, 1, items[0]["key"])
    assert await sd.due(ch, 1) == []
    assert len(await sd.today(ch, 1)) == 1      # 聊天提示仍知道今天是春節
    assert await sd.due(ch, 2) != []            # 別的使用者不受影響
    clock.t = ts(2028, 1, 26, 10)               # 隔年春節 key 不同
    assert len(await sd.due(ch, 1)) == 1


async def test_disabled(db, clock):
    sd = SpecialDays(db, clock, enabled=False)
    clock.t = ts(2027, 2, 6, 10)
    assert await sd.due(make_char(), 1) == []


async def test_user_timezone_used(db, clock):
    await db.execute("INSERT INTO user_settings(user_id, timezone, birthday) VALUES (1,'America/New_York','12-20')")
    sd = SpecialDays(db, clock)
    clock.t = ts(2026, 12, 21, 3)             # 台北 12/21 03:00 = 紐約 12/20 14:00
    assert [d["kind"] for d in await sd.due(make_char(), 1)] == ["birthday"]


# ------------------------------------------------------------------ should_greet_now（純函式）
def greet(item, lh, **kw):
    base = dict(local_hour=lh, quiet_end_h=8.0, in_quiet=False, activity_name="free", availability=1.0,
                stage="acquaintance", rng=random.Random(1))
    base.update(kw)
    return should_greet_now(item, **base)


def test_greeting_windows():
    bd = {"kind": "birthday", "key": "k", "text": "對方的生日"}
    assert not greet(bd, 7.0) and greet(bd, 8.0) and greet(bd, 15.0) and not greet(bd, 22.5)
    assert not greet(bd, 9.0, in_quiet=True) and not greet(bd, 9.0, activity_name="sleep")
    assert not greet(bd, 0.2) and greet(bd, 0.2, stage="close")           # 午夜只給很熟的人
    assert not greet(bd, 0.2, stage="close", activity_name="sleep")       # 而且要醒著
    assert not greet(bd, 0.2, stage="close", in_quiet=True)
    hol = {"kind": "holiday", "key": "h", "text": "中秋節", "name": "中秋節"}
    assert not greet(hol, 9.0, stage="stranger")
    assert not greet(hol, 6.0) and not greet(hol, 23.0)
    hits = sum(greet(hol, 12.0, rng=random.Random(i)) for i in range(200))
    assert 0 < hits < 100                                                  # 機率性，不會每個 tick 都送


def test_pick_kind_special_day_and_tension():
    rel = Relationship("c1", 1, longing=0.9, stage="close")
    act = Activity("free", 1.0, 0, "online")
    rng = random.Random(3)
    assert decide.pick_proactive_kind(None, rel, act, rng, False, False, 12.0, has_special_day=True) == "special_day"
    assert "special_day" not in [decide.pick_proactive_kind(None, rel, act, random.Random(i), False, False, 12.0)
                                 for i in range(100)]
    kinds = {decide.pick_proactive_kind(None, rel, act, random.Random(i), False, True, 9.0, tension=0.5)
             for i in range(200)}
    assert "miss_you" not in kinds and "good_morning" not in kinds


# ------------------------------------------------------------------ proactive 整合
async def proactive_env(db, clock, when, *, birthday="12-20", stage="acquaintance", proactive_on=1, activity_free=True,
                        replies=("生日快樂啦")):
    clock.t = when
    llm = ScriptLLM(replies=list(replies if isinstance(replies, (list, tuple)) else [replies]))
    ctx = make_ctx(db, clock, llm)
    ch = make_char()
    await seed_rel(db, stage=stage)
    await db.execute("INSERT OR REPLACE INTO user_settings(user_id, proactive_on, birthday) VALUES (1,?,?)",
                     (proactive_on, birthday))
    sender = FakeSender()
    return ctx, ch, llm, sender


async def test_tick_sends_birthday_greeting_once(db, clock):
    ctx, ch, llm, sender = await proactive_env(db, clock, ts(2026, 12, 20, 9, 5))
    await ctx.pipeline.tick_proactive(ch, lambda uid: sender)
    assert sender.sent == ["生日快樂啦"]
    sys_prompt = llm.calls[0]["messages"][0]["content"]
    assert "生日" in sys_prompt
    rows = await db.fetchall("SELECT decision FROM decision_log WHERE decision LIKE 'proactive_sent%'")
    assert [r["decision"] for r in rows] == ["proactive_sent:special_day"]
    assert await db.fetchone("SELECT 1 AS x FROM kv WHERE key LIKE 'sd:c1:1:birthday:2026-12-20'")
    llm.replies = ["又一則"]
    clock.t += 1800
    await ctx.pipeline.tick_proactive(ch, lambda uid: sender)
    assert sender.sent == ["生日快樂啦"]                      # 同一天不會再送


async def test_tick_respects_quiet_hours_and_proactive_off(db, clock):
    ctx, ch, llm, sender = await proactive_env(db, clock, ts(2026, 12, 20, 3, 0))     # 安靜時段 01-08
    await ctx.pipeline.tick_proactive(ch, lambda uid: sender)
    assert sender.sent == []
    ctx, ch, llm, sender = await proactive_env(db, clock, ts(2026, 12, 20, 10, 0), proactive_on=0)
    await ctx.pipeline.tick_proactive(ch, lambda uid: sender)
    assert sender.sent == []
    ctx, ch, llm, sender = await proactive_env(db, clock, ts(2026, 12, 20, 6, 0))     # 還沒到早上
    await ctx.pipeline.tick_proactive(ch, lambda uid: sender)
    assert sender.sent == []


async def test_midnight_greeting_only_for_close_and_awake(db, clock):
    ctx, ch, llm, sender = await proactive_env(db, clock, ts(2026, 12, 20, 0, 10), stage="acquaintance")
    await ctx.pipeline.tick_proactive(ch, lambda uid: sender)
    assert sender.sent == []
    await db.execute("UPDATE relationships SET stage='close'")
    await ctx.pipeline.tick_proactive(ch, lambda uid: sender)
    assert sender.sent == ["生日快樂啦"]
    # 角色在睡覺 → 不送
    await db.execute("DELETE FROM kv WHERE key LIKE 'sd:%'")
    await db.execute("DELETE FROM decision_log")
    sleeper = make_char(schedule={"timezone": "Asia/Taipei", "jitter_min": 0,
                                  "weekday": [{"start": "00:00", "end": "24:00", "activity": "sleep"}],
                                  "weekend": [{"start": "00:00", "end": "24:00", "activity": "sleep"}]})
    sender2 = FakeSender()
    llm.replies = ["不該出現"]
    await ctx.pipeline.tick_proactive(sleeper, lambda uid: sender2)
    assert sender2.sent == []


async def test_holiday_greeting_requires_acquaintance_and_flag(db, clock):
    when = ts(2027, 2, 6, 10)
    ctx, ch, llm, sender = await proactive_env(db, clock, when, birthday=None, stage="stranger")
    for _ in range(40):
        await ctx.pipeline.tick_proactive(ch, lambda uid: sender)
    assert sender.sent == []                                 # 陌生人不送節日問候
    await db.execute("UPDATE relationships SET stage='close'")
    clock.t = when
    llm.replies = ["新年快樂～"]
    for _ in range(60):
        await ctx.pipeline.tick_proactive(ch, lambda uid: sender)
        clock.t = min(clock.t, ts(2027, 2, 6, 20))
        if sender.sent:
            break
    assert sender.sent == ["新年快樂～"]
    # 功能關閉
    ctx2 = make_ctx(db, clock, ScriptLLM(replies=["x"]), cfg_over={"behavior": {"special_days_enabled": False}})
    await db.execute("DELETE FROM kv WHERE key LIKE 'sd:%'")
    await db.execute("DELETE FROM decision_log")
    s2 = FakeSender()
    clock.t = ts(2026, 12, 20, 9, 5)
    await db.execute("UPDATE user_settings SET birthday='12-20'")
    await ctx2.pipeline.tick_proactive(ch, lambda uid: s2)
    assert s2.sent == []


async def test_chat_prompt_knows_today_is_special(db, clock):
    when = ts(2026, 12, 20, 14)
    ctx, ch, llm, sender = await proactive_env(db, clock, when, replies=["謝謝你記得"])
    llm.appraisals = [appraisal_json()]
    await ctx.pipeline.respond(ch, [dm_msg(1, "今天是我生日欸", created=when)], sender)
    system = next(c for c in llm.calls if c["purpose"] == "chat")["messages"][0]["content"]
    assert "今天是對方的生日" in system
    assert sender.sent
