"""提醒：時間解析、聽懂並記下來、準時送出（含重開機、預算用完、送不出去）。"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime

import pytest

from companion import reminders as R
from companion import runtime
from companion.reminders import ReminderBook, parse_when, settle
from companion.types import ChatResult
from human_helpers import TZ, FakeSender, ScriptLLM, appraisal_json, decisions, dm_msg, make_char, make_ctx, ts
from test_special_days import seed_rel

NOW = datetime(2026, 12, 22, 14, 5, tzinfo=TZ)          # 週二下午


def at(text, now=NOW, **kw):
    w = parse_when(text, now, **kw)
    return w.at.strftime("%Y-%m-%d %H:%M") if w.at else None


# ================================================================ 時間解析
@pytest.mark.parametrize("text,want", [
    ("明天三點提醒我繳費", "2026-12-23 15:00"), ("三點提醒我繳費", "2026-12-22 15:00"),
    ("下午三點半叫我去接小孩", "2026-12-22 15:30"), ("明早七點叫我起床", "2026-12-23 07:00"),
    ("七點叫我起床", "2026-12-23 07:00"), ("八點叫我", "2026-12-22 20:00"),
    ("晚上12點叫我睡覺", "2026-12-23 00:00"), ("半夜兩點叫我看球", "2026-12-23 02:00"),
    ("中午一點叫我", "2026-12-23 13:00"), ("15:30提醒我", "2026-12-22 15:30"), ("明天下午３：３０叫我", "2026-12-23 15:30"),
    ("三點十分提醒我", "2026-12-22 15:10"), ("三點零五分叫我", "2026-12-22 15:05"), ("8點20分叫我起床", "2026-12-23 08:20"),
    ("三點三刻叫我", "2026-12-22 15:45"), ("三點一起吃飯 提醒我", "2026-12-22 15:00"), ("零點提醒我搶票", "2026-12-23 00:00"),
    ("明天这时候提醒我", "2026-12-23 14:05"), ("3pm remind me to call mom", "2026-12-22 15:00"),
    ("remind me tomorrow at 9:30 am to pay", "2026-12-23 09:30"), ("2026-12-23T15:00", "2026-12-23 15:00"),
])
def test_clock_times(text, want):
    assert at(text) == want


@pytest.mark.parametrize("text,want", [
    ("10分鐘後叫我", "2026-12-22 14:15"), ("再十分鐘叫我", "2026-12-22 14:15"), ("等我十分鐘", "2026-12-22 14:15"),
    ("半小時後叫我", "2026-12-22 14:35"), ("一個半小時後提醒我", "2026-12-22 15:35"), ("兩小時半後叫我", "2026-12-22 16:35"),
    ("1.5小時後提醒我收衣服", "2026-12-22 15:35"), ("一小時三十分鐘後叫我", "2026-12-22 15:35"), ("過兩小時叫我", "2026-12-22 16:05"),
    ("三天後早上八點提醒我", "2026-12-25 08:00"), ("一個禮拜後提醒我", "2026-12-29 10:00"), ("半年後提醒我洗牙", "2027-06-22 10:00"),
    ("remind me in 10 minutes to call mom", "2026-12-22 14:15"), ("等一下提醒我繳費", "2026-12-22 14:20"),
    ("晚點提醒我繳費", "2026-12-22 15:05"),
])
def test_relative_times(text, want):
    assert at(text) == want


@pytest.mark.parametrize("text,want", [
    ("下週三三點提醒我開會", "2026-12-30 15:00"), ("週五下午兩點提醒我", "2026-12-25 14:00"),
    ("下下禮拜五晚上九點半提醒我", "2027-01-08 21:30"), ("週二三點提醒我", "2026-12-22 15:00"),
    ("週二早上九點提醒我", "2026-12-29 09:00"), ("這週日晚上七點提醒我看球", "2026-12-27 19:00"),
    ("12/25提醒我買禮物", "2026-12-25 10:00"), ("1/3早上九點提醒我", "2027-01-03 09:00"),
    ("十二月三十一號晚上十一點半叫我", "2026-12-31 23:30"), ("25號提醒我繳房租", "2026-12-25 10:00"),
    ("5號提醒我繳房租", "2027-01-05 10:00"), ("下個月5號提醒我繳房租", "2027-01-05 10:00"), ("月底提醒我繳錢", "2026-12-31 10:00"),
    ("聖誕節前一天提醒我買禮物", "2026-12-24 10:00"), ("除夕晚上六點提醒我", "2027-02-05 18:00"), ("初二提醒我回娘家", "2027-02-07 10:00"),
    ("週五前提醒我交報告", "2026-12-24 10:00"), ("三點前提醒我繳費", "2026-12-22 14:50"),
    ("明天三點開會 提前半小時提醒我", "2026-12-23 14:30"), ("三點開會前十分鐘提醒我", "2026-12-22 14:50"),
])
def test_dates(text, want):
    assert at(text) == want


@pytest.mark.parametrize("text", ["提醒我繳費", "今天提醒我", "下週提醒我繳費", "天天提醒我喝水", "每週提醒我倒垃圾", "早一點叫我",
                                  "我有一點事", "第三點提醒我", "早上好 提醒我繳費"])
def test_missing_time_is_never_invented(text):
    assert at(text) is None


def test_little_is_not_one_oclock():
    assert at("我想吃一點東西 明天三點提醒我") == "2026-12-23 15:00"
    assert at("快一點 五點提醒我") == "2026-12-22 17:00"
    assert at("明天一點叫我") == "2026-12-23 13:00"


def test_past_is_flagged():
    w = parse_when("今天早上八點提醒我", NOW)
    assert w.past and w.at.hour == 8
    assert parse_when("今天兩點提醒我", NOW).past


@pytest.mark.parametrize("text,repeat,want", [
    ("每天早上八點叫我起床", "daily", "2026-12-23 08:00"), ("以後天天早上八點提醒我", "daily", "2026-12-23 08:00"),
    ("每晚十點提醒我吃藥", "daily", "2026-12-22 22:00"), ("平日早上七點半叫我", "weekly:0,1,2,3,4", "2026-12-23 07:30"),
    ("週一到週五早上七點叫我", "weekly:0,1,2,3,4", "2026-12-23 07:00"), ("每週三三點提醒我開會", "weekly:2", "2026-12-23 15:00"),
    ("每週一三五晚上八點提醒我運動", "weekly:0,2,4", "2026-12-23 20:00"), ("每週二、四晚上七點提醒我", "weekly:1,3", "2026-12-22 19:00"),
    ("每個月5號早上十點提醒我繳房租", "monthly:5", "2027-01-05 10:00"), ("每年12月25日早上九點提醒我", "yearly:12-25", "2026-12-25 09:00"),
])
def test_repeats(text, repeat, want):
    w = parse_when(text, NOW)
    assert (w.repeat, w.at.strftime("%Y-%m-%d %H:%M")) == (repeat, want)


@pytest.mark.parametrize("text", ["每小時提醒我喝水", "每30分鐘提醒我起來動一動", "每半小時叫我", "每兩天提醒我澆花"])
def test_intervals_are_refused(text):
    w = parse_when(text, NOW)
    assert w.unsupported and w.at is None


def test_after_midnight_tomorrow_means_after_waking_up():
    """凌晨一點半說「明天早上七點叫我」是今天天亮，照字面會晚一整天。"""
    night = datetime(2026, 12, 23, 1, 30, tzinfo=TZ)
    w = parse_when("明天早上七點叫我起床", night)
    assert w.at.strftime("%m-%d %H:%M") == "12-23 07:00" and w.after_midnight
    assert at("明天三點提醒我", night) == "2026-12-23 15:00"
    assert at("明天提醒我繳費", night) == "2026-12-23 10:00"
    assert at("明天凌晨兩點叫我", night) == "2026-12-24 02:00"
    assert at("今天早上八點叫我", night) == "2026-12-23 08:00"


@pytest.mark.parametrize("text,want", [
    ("改成四點", "2026-12-23 16:00"), ("改到後天", "2026-12-24 15:00"), ("延後一小時", "2026-12-23 16:00"), ("晚半小時", "2026-12-23 15:30"),
    ("提早十分鐘", "2026-12-23 14:50"), ("改成週五晚上八點", "2026-12-25 20:00"), ("改成早上九點", "2026-12-23 09:00"),
])
def test_changes_keep_the_rest(text, want):
    assert at(text, base=datetime(2026, 12, 23, 15, 0, tzinfo=TZ)) == want


def test_next_at_month_end_and_leap():
    a = datetime(2027, 1, 31, 10, 0, tzinfo=TZ)
    assert R.next_at("monthly:31", 10, 0, a).strftime("%m-%d") == "02-28"      # 沒有 31 號就用月底
    assert R.next_at("monthly:30", 9, 0, a).strftime("%m-%d") == "02-28"
    assert R.next_at("yearly:2-29", 9, 0, a).strftime("%Y-%m-%d") == "2027-02-28"
    assert R.next_at("weekly:6", 10, 0, a).strftime("%Y-%m-%d") == "2027-02-07"   # 剛好現在 → 下一週
    assert R.next_at("daily", 9, 0, a).strftime("%m-%d %H:%M") == "02-01 09:00"


# ---------------------------------------------------------------- 規則 + 模型
def test_settle_rules_win_and_model_only_fills_gaps():
    def st(when, iso="", rep="none", said=None, ctx="", **kw):
        return settle(when, iso, rep, said=when if said is None else said, context=ctx, now=NOW, **kw)
    assert st("下週三三點", "2026-12-23T15:00").at.day == 30                       # 模型把日期算錯：不採用
    assert st("明天七點", "2026-12-23T19:00").at.hour == 19                        # 早晚不明：聽模型的
    assert st("三點", "2026-12-23T03:00").at.strftime("%d %H") == "22 15"          # 白天說三點不會是凌晨
    assert st("下班前", "2026-12-22T17:30").at.hour == 17                          # 規則看不懂：用模型的
    assert st("", "2026-12-23T09:00", said="提醒我繳費").at is None                 # 沒提過時間：不准猜
    assert st("", "2026-12-23T15:00", said="到時候提醒我", ctx="我明天三點要開會").at.hour == 15
    assert st("今天", "2026-12-22T18:00").at is None                              # 只說今天：還是要問幾點
    assert st("早上八點", "", "daily", said="以後早上八點都叫我起床").repeat == "daily"
    assert st("早上八點", "", "daily", said="早上八點叫我起床").repeat == ""        # 沒說每天就只有一次
    assert st("晚半小時", "").at.strftime("%H:%M") == "14:35"


def test_labels_and_checks():
    t = datetime(2026, 12, 23, 15, 0, tzinfo=TZ)
    assert R.when_label(t, NOW) == "明天（12月23日 週三）下午3:00"
    assert R.when_label(t.replace(day=22), NOW) == "今天下午3:00"
    assert R.when_label(t, NOW, "weekly:0,1,2,3,4") == "平日（週一到週五）下午3:00"
    assert all(R.mentions_time(x, t) for x in ("明天下午三點叫你", "15:00喔", "3點嘛"))
    assert not any(R.mentions_time(x, t) for x in ("好喔", "十三點", "3 個", "兩點"))
    assert R.covers("起來啦太陽曬屁股", "起床") and R.covers("嘿", "") and not R.covers("時間到囉", "繳費")


@pytest.mark.parametrize("text,want", [
    ("明天三點提醒我繳費", "繳費"), ("小雨明天下午三點提醒我去郵局寄包裹好嗎", "郵局寄包裹"), ("記得明天早上八點叫我起床喔！", "起床"),
    ("可以下午四點提醒我喝水嗎 謝謝", "喝水"), ("幫我設個明天早上七點的鬧鐘", ""), ("20分鐘後提醒我把衣服拿出來", "把衣服拿出來"),
])
def test_rule_based_text(text, want):
    assert R.strip_request(text, parse_when(text, NOW).spans, ["小雨"]) == want


# ================================================================ 從聊天記下來
def item(action="create", rid=0, text="", when="", iso="", repeat="none"):
    return {"action": action, "id": rid, "text": text, "when": when, "when_iso": iso, "repeat": repeat}


def parsed(*items, asks_list=False):
    return {"items": list(items), "asks_list": asks_list}


async def setup(db, clock, *, replies=(), answers=(), t=NOW, char=None, **kw):
    """answers：chat_json 依序的回答（提醒解析、情緒評估…照呼叫順序）。"""
    clock.t = t.timestamp()
    llm = ScriptLLM(replies, answers)
    ctx = make_ctx(db, clock, llm, arcs=False, special=False, **kw)
    ch = char or make_char()
    ctx.characters[ch.id] = ch
    await seed_rel(db, ch.id, 1, clock.t - 86400 * 30)
    return ctx, ch, llm


async def rows(db):
    return [ReminderBook.unpack(r) for r in await db.fetchall("SELECT * FROM scheduled_actions WHERE kind='reminder' ORDER BY id")]


def system_of(call):
    return call["messages"][0]["content"]


async def test_create_from_chat(db, clock):
    ctx, ch, llm = await setup(db, clock, replies=["好 明天下午三點叫你"],
                               answers=[parsed(item(text="繳費", when="明天三點", iso="2026-12-23T15:00")),
                                        appraisal_json(reply_need="react", react_emoji="👌")])
    s = FakeSender()
    t0 = clock.t
    await ctx.pipeline.respond(ch, [dm_msg(text="明天三點提醒我繳費")], s)
    (r,) = await rows(db)
    assert r["status"] == "pending" and r["text"] == "繳費" and r["due_at"] == ts(2026, 12, 23, 15)
    assert r["p"]["name"] == "阿明" and r["guild_id"] is None and r["channel_id"] == 500
    assert s.reacts == [(1, "⏰")]                                # 不是評估器的 👌
    assert s.sent == ["好 明天下午三點叫你"]                         # react 等級也要用文字確認時間
    assert clock.t - t0 < 60
    main = [c for c in llm.calls if c["purpose"] == "chat"][0]
    assert "明天（12月23日 週三）下午3:00提醒他「繳費」" in system_of(main)
    assert not await db.fetchone("SELECT 1 AS x FROM kv WHERE key LIKE 'remnote:%'")     # 講過就不再重複


async def test_reply_without_the_time_gets_it_appended(db, clock):
    ctx, ch, _ = await setup(db, clock, replies=["好喔沒問題"],
                             answers=[parsed(item(text="繳費", when="明天三點")), appraisal_json()])
    s = FakeSender()
    await ctx.pipeline.respond(ch, [dm_msg(text="明天三點提醒我繳費")], s)
    assert s.sent == ["好喔沒問題", "明天下午3:00提醒你繳費"]


async def test_ordinary_chat_costs_nothing_extra(db, clock):
    ctx, ch, llm = await setup(db, clock, replies=["嗯嗯"] * 6, answers=[appraisal_json() for _ in range(6)])
    for i, text in enumerate(("我三點要開會", "他叫我去買東西", "改天再約", "不要啦", "你可以叫我阿明", "明天早上好冷")):
        await ctx.pipeline.respond(ch, [dm_msg(mid=i + 1, text=text)], FakeSender())
    assert not [c for c in llm.calls if c["purpose"] == "reminder"]
    assert await rows(db) == []


async def test_not_a_request_leaves_no_trace(db, clock):
    ctx, ch, llm = await setup(db, clock, replies=["不會啦"], answers=[parsed(), appraisal_json()])
    s = FakeSender()
    await ctx.pipeline.respond(ch, [dm_msg(text="謝謝你昨天三點提醒我")], s)
    assert await rows(db) == [] and s.reacts == []
    assert "提醒他" not in system_of([c for c in llm.calls if c["purpose"] == "chat"][0]).split("【本輪回覆長度】")[1]


async def test_missing_time_asks_then_completes(db, clock):
    ctx, ch, llm = await setup(db, clock, replies=["幾點啊", "好 明天三點"], answers=[
        parsed(item(text="繳費", iso="2026-12-23T09:00")), appraisal_json(),          # 模型亂猜了時間
        parsed(item(text="繳費", when="明天三點")), appraisal_json()])
    s = FakeSender()
    await ctx.pipeline.respond(ch, [dm_msg(text="提醒我繳費")], s)
    assert await rows(db) == [] and s.reacts == []
    assert "還沒有記下來" in system_of([c for c in llm.calls if c["purpose"] == "chat"][0])
    await ctx.pipeline.respond(ch, [dm_msg(mid=2, text="明天三點")], s)               # 沒有「提醒」兩個字也聽得懂
    (r,) = await rows(db)
    assert r["text"] == "繳費" and r["due_at"] == ts(2026, 12, 23, 15) and s.reacts == [(2, "⏰")]
    ask = [c for c in llm.calls if c["purpose"] == "reminder"][1]["messages"][1]["content"]
    assert "你剛剛在問對方" in ask and "繳費" in ask


async def test_change_and_cancel(db, clock):
    ctx, ch, _ = await setup(db, clock, replies=["好 四點", "好 不叫你了"], answers=[])
    rid = await ReminderBook(db, clock).add(char_id=ch.id, user_id=1, channel_id=500, guild_id=None, text="繳費",
                                            at=ts(2026, 12, 23, 15), repeat="", tz="Asia/Taipei")
    ctx.llm.appraisals = [parsed(item("change", rid, when="四點")), appraisal_json(),
                          parsed(item("cancel", rid)), appraisal_json()]
    s = FakeSender()
    await ctx.pipeline.respond(ch, [dm_msg(text="改四點好了")], s)
    (r,) = await rows(db)
    assert r["due_at"] == r["p"]["orig_due"] == ts(2026, 12, 23, 16) and r["text"] == "繳費"
    await ctx.pipeline.respond(ch, [dm_msg(mid=2, text="算了不用提醒了")], s)
    assert (await rows(db))[0]["status"] == "cancelled"
    assert s.reacts == [(1, "⏰"), (2, "🔕")]


async def test_unknown_id_is_not_guessed_when_several(db, clock):
    ctx, ch, llm = await setup(db, clock, replies=["哪一個"], answers=[parsed(item("cancel", 999)), appraisal_json()])
    book = ReminderBook(db, clock)
    for i, t in enumerate(("繳費", "倒垃圾")):
        await book.add(char_id=ch.id, user_id=1, channel_id=500, guild_id=None, text=t, at=ts(2026, 12, 23, 15 + i),
                       repeat="", tz="Asia/Taipei")
    await ctx.pipeline.respond(ch, [dm_msg(text="取消提醒")], FakeSender())
    assert [r["status"] for r in await rows(db)] == ["pending", "pending"]
    sys_ = system_of([c for c in llm.calls if c["purpose"] == "chat"][0])
    assert "不確定是哪一件" in sys_ and "倒垃圾" in sys_


async def test_past_interval_far_full_dup(db, clock):
    ctx, ch, llm = await setup(db, clock, replies=["嗯"] * 9, cfg_over={"reminders": {"max_per_user": 1, "max_days_ahead": 30}})
    cases = [(item(text="繳費", when="今天早上八點"), "已經過了"), (item(text="喝水", when="每小時", repeat="interval"), "你做不到"),
             (item(text="續約", when="半年後"), "太久以後"), (item(text="繳費", when="明天三點"), "已經答應並記好了"),
             (item(text="繳費", when="明天三點"), "你本來就記著"), (item(text="買菜", when="明天五點"), "記不住了")]
    for i, (it, want) in enumerate(cases):
        ctx.llm.appraisals = [parsed(it), appraisal_json()]
        await ctx.pipeline.respond(ch, [dm_msg(mid=i + 1, text=f"{it['when']}提醒我{it['text']}")], FakeSender())
        assert want in system_of([c for c in llm.calls if c["purpose"] == "chat"][-1]), want
    assert len(await rows(db)) == 1


async def test_works_without_the_model(db, clock):
    """模型故障或今天預算用完：規則照樣記下來，⏰ 照樣出現。"""
    ctx, ch, llm = await setup(db, clock)

    async def broken(*a, **k):
        raise RuntimeError("budget")
    llm.chat_json = llm.chat = broken
    s = FakeSender()
    await ctx.pipeline.respond(ch, [dm_msg(text="明天三點提醒我繳費")], s)
    (r,) = await rows(db)
    assert r["text"] == "繳費" and r["due_at"] == ts(2026, 12, 23, 15) and s.reacts == [(1, "⏰")]
    await ctx.pipeline.respond(ch, [dm_msg(mid=2, text="我媽明天五點會提醒我吃飯")], s)      # 不確定的不亂記
    assert len(await rows(db)) == 1
    await ctx.pipeline.respond(ch, [dm_msg(mid=3, text="取消提醒")], s)
    assert (await rows(db))[0]["status"] == "cancelled"


async def test_asleep_records_now_and_answers_after_waking(db, clock):
    day = [{"start": "00:00", "end": "09:00", "activity": "sleep", "availability": 0.0},
           {"start": "09:00", "end": "24:00", "activity": "free", "availability": 1.0}]
    ch = make_char(schedule={"timezone": "Asia/Taipei", "jitter_min": 0, "weekday": day, "weekend": day})
    ctx, ch, llm = await setup(db, clock, char=ch, t=datetime(2026, 12, 23, 6, 0, tzinfo=TZ), replies=["早 三點我叫你"],
                               answers=[parsed(item(text="繳費", when="下午三點")), appraisal_json(), appraisal_json(reply_need="none")])
    s = FakeSender()
    await ctx.pipeline.respond(ch, [dm_msg(text="下午三點提醒我繳費")], s)
    assert s.reacts == [(1, "⏰")] and s.sent == []                   # 睡著了，但已經記下來
    wake = await db.fetchone("SELECT * FROM scheduled_actions WHERE kind='wake_reply'")
    clock.t = wake["due_at"] + 1
    await ctx.pipeline.run_scheduled(ch, wake, s)
    assert s.sent == ["早 三點我叫你"]                                  # 評估器說不用回，也要把話講完
    assert "今天下午3:00提醒他「繳費」" in system_of([c for c in llm.calls if c["purpose"] == "chat"][0])


async def test_interrupted_reply_does_not_lose_it(db, clock):
    ctx, ch, llm = await setup(db, clock, replies=["好 三點 知道了"], answers=[
        parsed(item(text="繳費", when="明天三點")), appraisal_json(), appraisal_json()])
    await ctx.pipeline.respond(ch, [dm_msg(text="明天三點提醒我繳費")], FakeSender(interrupted=True))
    s = FakeSender()
    await ctx.pipeline.respond(ch, [dm_msg(mid=2, text="你在嗎")], s)
    assert len(await rows(db)) == 1 and s.sent == ["好 三點 知道了"]
    assert "明天（12月23日 週三）下午3:00" in system_of([c for c in llm.calls if c["purpose"] == "chat"][0])


async def test_guild_never_shows_private_reminders(db, clock):
    from companion.types import Msg
    ctx, ch, llm = await setup(db, clock, replies=["沒有啊"], answers=[parsed(asks_list=True), appraisal_json()])
    book = ReminderBook(db, clock)
    await book.add(char_id=ch.id, user_id=1, channel_id=500, guild_id=None, text="去看身心科", at=ts(2026, 12, 23, 15),
                   repeat="", tz="Asia/Taipei")
    m = Msg(discord_id=5, channel_id=77, guild_id=9, author_id=1, author_name="阿明", content="小雨你有幫我記什麼提醒嗎",
            created_at=clock.t, is_dm=False, mentioned=True)
    await ctx.pipeline.respond(ch, [m], FakeSender())
    assert "身心科" not in json.dumps([c["messages"] for c in llm.calls], ensure_ascii=False)


async def test_disabled_says_so_honestly(db, clock):
    ctx, ch, llm = await setup(db, clock, replies=["我記不住啦"], answers=[appraisal_json()],
                               cfg_over={"reminders": {"enabled": False}})
    s = FakeSender()
    await ctx.pipeline.respond(ch, [dm_msg(text="明天三點提醒我繳費")], s)
    assert await rows(db) == [] and s.reacts == []
    assert "沒辦法幫忙記時間" in system_of(llm.calls[-1])


async def test_user_timezone(db, clock):
    ctx, ch, _ = await setup(db, clock, replies=["好 三點"], answers=[parsed(item(text="開會", when="明天三點")), appraisal_json()])
    await db.execute("INSERT INTO user_settings(user_id, timezone) VALUES(1,'America/New_York')")
    await ctx.pipeline.respond(ch, [dm_msg(text="明天三點提醒我開會")], FakeSender())
    assert "（他那邊的當地時間）" in system_of(ctx.llm.calls[-1])
    (r,) = await rows(db)          # 台北 12/22 14:05 = 紐約 12/22 01:05（半夜，「明天」= 天亮以後的 12/22）
    assert datetime.fromtimestamp(r["due_at"], TZ).strftime("%m-%d %H:%M") == "12-23 04:00"
    assert r["tz"] == "America/New_York"


@pytest.mark.parametrize("said,model,want", [
    ("明天三點提醒我繳費", "提醒我繳費", "繳費"), ("明天三點叫我起床", "叫我起床", "起床"), ("明天三點叫我起床", "叫他起床", "起床"),
    ("明天三點提醒我叫他起床", "叫他起床", "叫他起床"), ("明天三點提醒我叫我媽起床", "叫我媽起床", "叫我媽起床"),
    ("明天三點提醒我提醒小明繳費", "提醒小明繳費", "提醒小明繳費"),
])
def test_model_text_cleanup_keeps_the_meaning(said, model, want):
    from companion.behavior.reminding import RemindMixin
    assert RemindMixin._clean_item(item(text=model), said)["text"] == want


def test_pronouns_for_plain_sentences():
    assert R.to_you("我媽生日") == "你媽生日" and R.to_you("打給你") == "打給我" and R.to_you("練自我介紹") == "練自我介紹"


async def test_character_knows_what_it_already_promised(db, clock):
    ctx, ch, llm = await setup(db, clock, replies=["會啦"], answers=[parsed(), appraisal_json()])
    await add(db, clock, ch, when=ts(2026, 12, 23, 15))
    s = FakeSender()
    await ctx.pipeline.respond(ch, [dm_msg(text="你明天會記得叫我吧")], s)
    assert "你已經答應幫他記著：明天（12月23日 週三）下午3:00「繳費」" in system_of(llm.calls[-1])
    assert s.reacts == [] and len(await rows(db)) == 1
    ctx.llm.replies, ctx.llm.appraisals = ["嗯嗯"], [parsed(), appraisal_json()]
    await ctx.pipeline.respond(ch, [dm_msg(mid=2, text="好累喔")], s)                 # 不相關的話題不帶
    assert "幫他記著" not in system_of(llm.calls[-1])


async def test_busy_character_confirms_quickly(db, clock):
    day = [{"start": "00:00", "end": "24:00", "activity": "work", "availability": 0.2}]
    ch = make_char(schedule={"timezone": "Asia/Taipei", "jitter_min": 0, "weekday": day, "weekend": day})
    ctx, ch, _ = await setup(db, clock, char=ch, replies=["好 明天三點"],
                             answers=[parsed(item(text="繳費", when="明天三點")), appraisal_json()])
    s, t0 = FakeSender(), clock.t
    await ctx.pipeline.respond(ch, [dm_msg(text="明天三點提醒我繳費")], s)
    assert s.sent == ["好 明天三點"] and clock.t - t0 < 60


class FakeChannel:
    """夠用的假私訊頻道：記下送出的文字與加上的表情。"""
    def __init__(self):
        self.id, self.guild, self.sent, self.reacts = 500, None, [], []

    async def send(self, text, **kw):
        from types import SimpleNamespace as NS
        self.sent.append(text)
        return NS(id=900 + len(self.sent))

    def typing(self):
        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def cm():
            yield
        return cm()

    def get_partial_message(self, mid):
        from types import SimpleNamespace as NS

        async def add_reaction(e):
            self.reacts.append((mid, e))

        async def edit(content):
            pass
        return NS(add_reaction=add_reaction, edit=edit)


async def test_recorded_even_while_an_earlier_reply_is_waiting(db, clock):
    """角色在忙、上一則還在等著回：提醒要馬上記下來，不能排在後面（十分鐘後的提醒等不起）。"""
    from types import SimpleNamespace as NS
    from companion.bot import CharacterBot
    ctx, ch, llm = await setup(db, clock, replies=["好 十分鐘後叫你"],
                               answers=[parsed(item(text="關火", when="10分鐘後")), appraisal_json()])
    bot, chan = CharacterBot(ctx, ch, debouncer=NS(submit=None)), FakeChannel()
    bot.get_channel = lambda _id: chan
    lock = bot._locks.setdefault(bot._key(500, 1), asyncio.Lock())
    await lock.acquire()                                          # 上一則回覆還沒結束
    t0 = clock.t
    task = asyncio.create_task(bot._on_batch([dm_msg(text="10分鐘後提醒我關火")]))
    for _ in range(200):
        await asyncio.sleep(0.005)
        if chan.reacts:
            break
    (r,) = await rows(db)
    assert not task.done() and chan.sent == []
    assert r["text"] == "關火" and r["due_at"] == t0 + 600 and chan.reacts == [(1, "⏰")]
    lock.release()
    await asyncio.wait_for(task, 5)
    assert chan.sent == ["好 十分鐘後叫你"] and len(await rows(db)) == 1
    assert len([c for c in llm.calls if c["purpose"] == "reminder"]) == 1      # 同一批不會處理兩次


async def test_new_message_ends_the_wait(db, clock):
    ctx, _ch, _ = await setup(db, clock)
    t0 = clock.t
    await ctx.pipeline._wait_reply(100.0, FakeSender())
    assert clock.t - t0 == pytest.approx(100.0)

    class S(FakeSender):
        def interrupted(self):
            return clock.t - t0 >= 130.0                          # 等到一半，對方又傳了一則
    await ctx.pipeline._wait_reply(3600.0, S())
    assert clock.t - t0 < 135.0


async def test_debug_log_never_contains_the_content(db, clock):
    ctx, ch, _ = await setup(db, clock, replies=["好 三點", "好"], answers=[
        parsed(item(text="看身心科", when="明天三點")), appraisal_json(), parsed(item("cancel", 1)), appraisal_json()])
    await ctx.pipeline.respond(ch, [dm_msg(text="明天三點提醒我看身心科")], FakeSender())
    await ctx.pipeline.respond(ch, [dm_msg(mid=2, text="取消那個提醒")], FakeSender())
    log_ = " ".join(r["detail_json"] for r in await db.fetchall("SELECT detail_json FROM decision_log"))
    assert '"cancelled"' in log_ and "身心科" not in log_


# ================================================================ 準時送出
async def add(db, clock, ch, *, when, text="繳費", repeat="", guild=None, channel=500, uid=1):
    return await ReminderBook(db, clock).add(char_id=ch.id, user_id=uid, channel_id=channel, guild_id=guild, text=text,
                                             at=when, repeat=repeat, tz="Asia/Taipei", name="阿明")


async def tick(ctx, sender, inflight=None):
    """跑一輪提醒迴圈並等它送完。"""
    inflight = {} if inflight is None else inflight
    n = await runtime.launch_due_reminders(ctx, lambda c, a: sender, inflight, asyncio.Semaphore(5))
    await asyncio.gather(*list(inflight.values()))
    return n


async def test_delivers_on_time(db, clock):
    ctx, ch, llm = await setup(db, clock, replies=["欸 該去繳費囉"])
    due = NOW.timestamp() + 600
    await add(db, clock, ch, when=due)
    s = FakeSender()
    clock.t = due - 60
    assert await tick(ctx, s) == 0 and s.sent == []
    clock.t = due - 15                                   # 提前想好台詞，但不提前送
    assert await tick(ctx, s) == 1
    (r,) = await rows(db)
    assert s.sent == ["欸 該去繳費囉"] and r["status"] == "done"
    assert due <= r["p"]["sent_at"] < due + 15
    assert "要提醒的事：「繳費」" in system_of(llm.calls[-1]) and llm.calls[-1]["purpose"] == "reminder"
    assert await tick(ctx, s) == 0                       # 只送一次
    log_ = await db.fetchone("SELECT * FROM messages WHERE role='assistant'")
    assert log_["content"] == "欸 該去繳費囉" and log_["scope_key"] == "dm:1"     # 之後聊天時記得自己說過


async def test_always_arrives_even_without_the_model(db, clock):
    ctx, ch, llm = await setup(db, clock)

    async def broken(*a, **k):
        raise RuntimeError("budget exceeded")
    llm.chat = broken
    await add(db, clock, ch, when=clock.t)
    s = FakeSender()
    await tick(ctx, s)
    assert len(s.sent) == 1 and "繳費" in s.sent[0] and (await rows(db))[0]["status"] == "done"


async def test_vague_model_text_still_names_the_thing(db, clock):
    ctx, ch, _ = await setup(db, clock, replies=["嘿嘿 你懂的"])
    await add(db, clock, ch, when=clock.t)
    s = FakeSender()
    await tick(ctx, s)
    assert s.sent == ["嘿嘿 你懂的", "時間到囉，繳費"]


async def test_hung_model_falls_back(db, clock, monkeypatch):
    from companion.behavior import reminding
    monkeypatch.setattr(reminding, "LLM_TIMEOUT_S", 0.05)
    ctx, ch, llm = await setup(db, clock)

    async def hang(*a, **k):
        await asyncio.sleep(30)
    llm.chat = hang
    await add(db, clock, ch, when=clock.t)
    s = FakeSender()
    await asyncio.wait_for(tick(ctx, s), 5)
    assert "繳費" in s.sent[0]


async def test_restart_sends_missed_with_apology_and_drops_ancient(db, clock):
    ctx, ch, llm = await setup(db, clock, replies=["抱歉晚了 記得繳費"])
    await add(db, clock, ch, when=clock.t - 5 * 3600)
    await add(db, clock, ch, when=clock.t - 100 * 3600, text="舊的")
    s = FakeSender()
    await tick(ctx, s)
    assert s.sent == ["抱歉晚了 記得繳費"]
    assert "晚了5 小時" in system_of(llm.calls[-1])
    assert [r["status"] for r in await rows(db)] == ["done", "expired"]


async def test_cancel_while_composing(db, clock):
    ctx, ch, llm = await setup(db, clock)
    rid = await add(db, clock, ch, when=clock.t + 10)

    async def slow(*a, **k):
        await ReminderBook(db, clock).cancel(ch.id, 1, rid)      # 正在想台詞時，對方說不用了
        return ChatResult(text="該去繳費囉")
    llm.chat = slow
    s = FakeSender()
    await tick(ctx, s)
    assert s.sent == [] and (await rows(db))[0]["status"] == "cancelled"


async def test_repeat_schedules_next_from_the_planned_time(db, clock):
    ctx, ch, llm = await setup(db, clock, replies=["起床囉", "再不起床要遲到了"])
    first = ts(2026, 12, 23, 8)
    await add(db, clock, ch, when=first, text="起床", repeat="daily")
    s = FakeSender()
    clock.t = first + 1200                       # 晚了 20 分鐘才送
    await tick(ctx, s)
    (r,) = await rows(db)
    assert r["status"] == "pending" and r["due_at"] == r["p"]["orig_due"] == ts(2026, 12, 24, 8)     # 明天還是 8:00
    clock.t = r["due_at"]
    await tick(ctx, s)
    assert s.sent == ["起床囉", "再不起床要遲到了"]
    assert "上次你說：「起床囉」" in system_of(llm.calls[-1])
    clock.t = ts(2026, 12, 25, 13)               # 下午才重開：不補叫起床，直接等下一次
    await tick(ctx, s)
    (r,) = await rows(db)
    assert len(s.sent) == 2 and r["due_at"] == ts(2026, 12, 26, 8)


async def test_send_failure_retries_then_uses_dm(db, clock):
    ctx, ch, _ = await setup(db, clock, replies=["該繳費了"] * 5)
    await add(db, clock, ch, when=clock.t, guild=9, channel=77)
    got = []

    class S(FakeSender):
        def __init__(self, ok):
            super().__init__()
            self.ok = ok

        async def send(self, text, *, reply_to=None):
            if not self.ok:
                raise RuntimeError("missing access")
            return await super().send(text)

    dm = S(True)

    def sender_for(c, a):
        got.append(a["channel_id"])
        return dm if a["channel_id"] is None else S(False)
    inflight = {}
    for _ in range(3):
        await runtime.launch_due_reminders(ctx, sender_for, inflight, asyncio.Semaphore(5))
        await asyncio.gather(*list(inflight.values()))
        clock.t = max(clock.t, (await rows(db))[0]["due_at"])
    assert got == [77, 77, None] and dm.sent and (await rows(db))[0]["status"] == "done"
    assert (await db.fetchone("SELECT scope_key FROM messages WHERE role='assistant'"))["scope_key"] == "dm:1"


async def test_gives_up_after_many_failures_but_repeat_lives_on(db, clock):
    ctx, ch, _ = await setup(db, clock)

    class Dead(FakeSender):
        async def send(self, text, *, reply_to=None):
            raise RuntimeError("closed DMs")
    await add(db, clock, ch, when=clock.t)
    await add(db, clock, ch, when=clock.t, text="吃藥", repeat="daily")
    t0 = clock.t
    for _ in range(6):                                    # 照真正的重試時間走
        await tick(ctx, Dead())
        again = [r["due_at"] for r in await rows(db) if r["p"].get("attempts") and r["status"] == "pending"]
        clock.t = max([clock.t, *again])
    one, rep = await rows(db)
    assert one["status"] == "failed" and clock.t - t0 < 3600
    assert rep["status"] == "pending" and rep["due_at"] == rep["p"]["orig_due"] == t0 + 86400      # 明天照常
    assert (await decisions(db)).count("reminder_failed") == 2


async def test_undeliverable_reminder_is_owned_up_to_later(db, clock):
    ctx, ch, llm = await setup(db, clock)
    r = ReminderBook.unpack(dict(await db.fetchone("SELECT * FROM scheduled_actions WHERE id=?", (
        await add(db, clock, ch, when=clock.t),))))
    r["p"]["attempts"] = 5
    assert await ctx.pipeline._reminder_retry(ch, r, "send failed") == "failed"
    ctx.llm.replies, ctx.llm.appraisals = ["抱歉 昨天沒叫到你"], [appraisal_json(reply_need="none")]
    s = FakeSender()
    await ctx.pipeline.respond(ch, [dm_msg(text="嗨")], s)
    assert s.sent == ["抱歉 昨天沒叫到你"]
    assert "你答應過12月22日下午2:05要提醒「繳費」，但那時候訊息一直傳不出去" in system_of(llm.calls[-1])


async def test_database_failure_after_sending_never_sends_twice(db, clock, monkeypatch):
    ctx, ch, _ = await setup(db, clock, replies=["該繳費了"] * 9)
    await add(db, clock, ch, when=clock.t)
    real, broken = ReminderBook.save, {"n": 4}

    async def save(self, *a, **k):
        if broken["n"] > 0:
            broken["n"] -= 1
            raise RuntimeError("database or disk is full")
        return await real(self, *a, **k)
    monkeypatch.setattr(ReminderBook, "save", save)
    s = FakeSender()
    for _ in range(5):
        await tick(ctx, s)
        clock.t += 90
    assert s.sent == ["該繳費了"] and (await rows(db))[0]["status"] == "done"


async def test_failed_typo_fix_does_not_resend(db, clock, monkeypatch):
    ctx, ch, _ = await setup(db, clock, replies=["該繳費了"] * 3)
    monkeypatch.setattr("companion.pipeline.maybe_typo", lambda *a, **k: ("該檄費了", "該繳費了"))

    class S(FakeSender):
        async def edit(self, mid, text):
            raise RuntimeError("edit failed")
    await add(db, clock, ch, when=clock.t)
    s = S()
    await tick(ctx, s)
    assert s.sent == ["該檄費了"] and (await rows(db))[0]["status"] == "done"
    assert await tick(ctx, s) == 0


async def test_content_changed_while_composing_uses_the_new_one(db, clock):
    ctx, ch, llm = await setup(db, clock)
    rid, book = await add(db, clock, ch, when=clock.t + 10), ReminderBook(db, clock)
    texts = ["該去繳費囉", "該去買菜囉"]

    async def slow(*a, **k):
        if len(texts) == 2:
            await book.save(await book.get(rid), text="買菜")
        return ChatResult(text=texts.pop(0))
    llm.chat = slow
    s = FakeSender()
    await tick(ctx, s)
    assert s.sent == []
    await tick(ctx, s)
    assert s.sent == ["該去買菜囉"]


async def test_removed_user_gets_nothing(db, clock):
    ctx, ch, _ = await setup(db, clock, replies=["x"], allowed=(2,))
    await add(db, clock, ch, when=clock.t)
    s = FakeSender()
    await tick(ctx, s)
    assert s.sent == [] and (await rows(db))[0]["status"] == "expired"


async def test_role_member_is_looked_up_after_restart(db, clock):
    ctx, ch, _ = await setup(db, clock, replies=["該繳費了"], allowed=())
    await add(db, clock, ch, when=clock.t, guild=9, channel=77)

    class S(FakeSender):
        async def refresh_member(self, gid):
            ctx.access.allowed.add(1)
    s = S()
    await tick(ctx, s)
    assert s.sent == ["該繳費了"] and s.ping_user_id == 1


async def test_pause_holds_and_offline_waits(db, clock):
    ctx, ch, _ = await setup(db, clock, replies=["該繳費了"])
    await add(db, clock, ch, when=clock.t)
    s = FakeSender()
    ctx.paused = True
    assert await tick(ctx, s) == 0
    ctx.paused = False
    assert await tick(ctx, None) == 0                     # bot 還沒連上
    assert (await rows(db))[0]["status"] == "pending"
    await tick(ctx, s)
    assert s.sent == ["該繳費了"]


async def test_scheduled_poll_ignores_reminders(db, clock):
    ctx, ch, _ = await setup(db, clock)
    await add(db, clock, ch, when=clock.t - 60)
    assert await runtime.process_due_actions(ctx, lambda c, a: FakeSender()) == 0
    assert (await rows(db))[0]["status"] == "pending"


async def test_asleep_character_still_reminds(db, clock):
    day = [{"start": "00:00", "end": "24:00", "activity": "sleep", "availability": 0.0}]
    ch = make_char(schedule={"timezone": "Asia/Taipei", "jitter_min": 0, "weekday": day, "weekend": day})
    ctx, ch, llm = await setup(db, clock, char=ch, replies=["唔 三點了 去繳費"])
    await db.execute("INSERT INTO user_settings(user_id, proactive_on, quiet_start, quiet_end) VALUES(1,0,'00:00','23:59')")
    await add(db, clock, ch, when=clock.t)
    s = FakeSender()
    await tick(ctx, s)
    assert s.sent == ["唔 三點了 去繳費"] and "特地醒來" in system_of(llm.calls[-1])


async def test_loop_runs_and_stops_cleanly(db, clock):
    ctx, ch, _ = await setup(db, clock, replies=["該繳費了"])
    await add(db, clock, ch, when=clock.t + 30)
    s = FakeSender()

    async def nap(sec):                                   # 讓假時鐘也會讓出控制權
        clock.t += sec
        await asyncio.sleep(0)
    clock.sleep = nap
    t = asyncio.create_task(runtime.reminder_loop(ctx, lambda c, a: s))
    for _ in range(400):
        await asyncio.sleep(0.005)
        if s.sent:
            break
    t.cancel()
    await asyncio.gather(t, return_exceptions=True)
    assert s.sent == ["該繳費了"]


async def test_proactive_stays_quiet_around_a_reminder(db, clock):
    ctx, ch, _ = await setup(db, clock)
    assert not await ctx.pipeline._reminder_near(ch.id, 1)
    await add(db, clock, ch, when=clock.t + 900)
    assert await ctx.pipeline._reminder_near(ch.id, 1)
    clock.t += 900
    ctx.llm.replies = ["該繳費了"]
    await tick(ctx, FakeSender())
    clock.t += 600
    assert await ctx.pipeline._reminder_near(ch.id, 1)
    clock.t += 3600
    assert not await ctx.pipeline._reminder_near(ch.id, 1)


async def test_snooze_right_after_a_reminder(db, clock):
    ctx, ch, llm = await setup(db, clock, replies=["起床囉", "好啦 再十分鐘"])
    await add(db, clock, ch, when=clock.t, text="起床")
    s = FakeSender()
    await tick(ctx, s)
    ctx.llm.appraisals = [parsed(item(text="起床", when="再十分鐘")), appraisal_json()]
    t0 = clock.t
    await ctx.pipeline.respond(ch, [dm_msg(text="再十分鐘")], s)
    new = (await rows(db))[-1]
    assert new["text"] == "起床" and new["status"] == "pending" and abs(new["due_at"] - t0 - 600) < 5
    assert "剛剛提醒過" in [c for c in llm.calls if c["purpose"] == "reminder"][-1]["messages"][1]["content"]


# ================================================================ Discord 層與指令
async def test_guild_ping_only_that_user_and_only_once(monkeypatch):
    from types import SimpleNamespace as NS
    from companion.bot import DiscordSender
    sent = []

    class Ch:
        id = 77

        def __init__(self, guild):
            self.guild = guild

        async def send(self, text, **kw):
            sent.append((text, kw["allowed_mentions"].to_dict()))
            return NS(id=1)
    s = DiscordSender(NS(), channel=Ch(NS(id=9)), user_id=5)
    s.ping_user_id = 5
    await s.send("三點了 @everyone")
    await s.send("去繳費")
    assert sent[0][0] == "<@5> 三點了 @everyone" and sent[0][1] == {"users": [5], "parse": []}
    assert sent[1] == ("去繳費", {"parse": []})
    dm = DiscordSender(NS(), channel=Ch(None), user_id=5)      # 頻道不見、退回私訊：不用標註
    dm.ping_user_id = 5
    await dm.send("去繳費")
    assert sent[2] == ("去繳費", {"parse": []})


async def test_commands_and_forget_all(db, clock):
    from types import SimpleNamespace as NS
    from companion.bot import CharacterBot
    from test_discord_layer import cmd, inter
    ctx, ch, _ = await setup(db, clock)
    ctx.mem.forget_all = lambda c, u: asyncio.sleep(0, 3)
    a = await add(db, clock, ch, when=ts(2026, 12, 23, 15))
    b = await add(db, clock, ch, when=ts(2026, 12, 24, 8), text="起床", repeat="daily", guild=9, channel=77)
    other = await add(db, clock, ch, when=ts(2026, 12, 23, 15), text="別人的", uid=2)
    bot = CharacterBot(ctx, ch, debouncer=NS(submit=None))
    i = inter(1, guild=None)
    await cmd(bot, "remind", "list").callback(i)
    text, private, _kw = i.response.sent[0]
    assert private and "明天（12月23日 週三）下午3:00 繳費" in text and "每天早上8:00 起床（在 <#77> 提醒）" in text and "別人的" not in text
    choices = await cmd(bot, "remind", "cancel")._params["reminder_id"].autocomplete(inter(1), "")
    assert [c.value for c in choices] == [a, b]
    await cmd(bot, "remind", "cancel").callback(i, other)               # 不能取消別人的
    await cmd(bot, "remind", "cancel").callback(i, a)
    assert "找不到" in i.response.sent[1][0] and "取消了" in i.response.sent[2][0]
    assert [r["status"] for r in await rows(db)] == ["cancelled", "pending", "pending"]
    await db.execute("INSERT INTO kv(key, value) VALUES('remnote:%s:1:500', '看身心科'), ('remnote:%s:2:500', 'x')" % (ch.id, ch.id))
    await cmd(bot, "memory", "forget-all").callback(i)
    assert "提醒" in i.response.sent[3][0] and "備份" in i.response.sent[3][0]
    msg = await i.response.sent[3][2]["view"].on_confirm()
    assert "取消了 1 個還沒到的提醒" in msg
    assert [r["text"] for r in await rows(db)] == ["別人的"]             # 內容也刪掉，別人的不動
    assert [k["key"] for k in await db.fetchall("SELECT key FROM kv WHERE key LIKE 'remnote:%'")] == [f"remnote:{ch.id}:2:500"]
    j = inter(3)
    await cmd(bot, "remind", "list").callback(j)
    assert "名單" in j.response.sent[0][0]


def test_english_weekdays_and_words_that_look_like_clocks():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from companion.reminders import parse_when
    now = datetime(2026, 12, 22, 14, 0, tzinfo=ZoneInfo("Asia/Taipei"))          # 週二
    at = lambda t: (parse_when(t, now).at or None) and parse_when(t, now).at.strftime("%m-%d %H:%M")
    assert at("remind me on friday at 10am to call the bank") == "12-25 10:00"
    assert at("next monday 9am remind me") == "12-28 09:00"
    assert at("this tuesday 5pm") == "12-22 17:00"
    assert at("the sun is out, remind me in 2 hours") == "12-22 16:00"       # sun 不是 sunday
    assert at("我買了三點水的字帖 提醒我練字") is None
    assert at("兩點一線 提醒我") is None
    assert at("明天三點提醒我") == "12-23 15:00" and at("三點半叫我") == "12-22 15:30"
