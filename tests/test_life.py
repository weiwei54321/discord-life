"""角色交集、真實天氣、自然收尾、心事、溫和關心、群聊吃醋、開發者指令。"""
from __future__ import annotations

import json
import random
from datetime import date, datetime, timedelta

import httpx
import pytest

from companion import dev_tools as dt
from companion.behavior import life
from companion.config import load_characters, load_config
from companion.state import crossover as X
from companion.state.schedule import Scheduler, _local_ts, _tz
from companion.state.weather import KINDS, Weather
from companion.types import Msg, Obj
from test_discord_layer import logged  # noqa: F401  (fixture)
from human_helpers import TZ, FakeSender, ScriptLLM, appraisal_json, decisions, dm_msg, make_char, make_ctx, ts

EVENTS = [{"id": "dinner", "prob": 1.0, "window": ["20:00", "22:00"],
           "texts": {"c1": "煮多了分給阿晴", "c2": "小雨分了晚餐給自己"}, "effects": {"c2": {"hunger": -0.3}}}]


class Rng(random.Random):
    """random() 固定回傳同一個值；其他照常。"""

    def __init__(self, v):
        super().__init__(0)
        self.v = v

    def random(self):
        return self.v


def payload(now, *, temp=20.0, rain=0.0, code=1, gust=10.0, prob=0, over=None):
    """從昨天到後天的逐時資料；over = {第幾小時（相對現在的整點）: {欄位: 值}}。"""
    base = int(now // 3600) * 3600
    times = [base + i * 3600 for i in range(-30, 40)]
    rows = {k: [] for k in ("temperature_2m", "apparent_temperature", "precipitation", "precipitation_probability",
                            "weather_code", "wind_gusts_10m")}
    for i in range(-30, 40):
        r = {"temperature_2m": temp, "apparent_temperature": temp, "precipitation": rain,
             "precipitation_probability": prob, "weather_code": code, "wind_gusts_10m": gust, **((over or {}).get(i) or {})}
        for k in rows:
            rows[k].append(r[k])
    return {"hourly": {"time": times, **rows}}


def make_wx(clock, **kw):
    w = Weather(clock, latitude=25, longitude=121.5, place="台北")
    w.load(payload(clock.now(), **kw))
    return w


async def say(ctx, char, text, reply, mid=1, **ap):
    """傳一句私訊，回傳（角色說了什麼, 這輪的 system prompt）。"""
    ctx.llm.replies, ctx.llm.appraisals = [reply] * 3, [appraisal_json(**ap)]
    s = FakeSender()
    n = len(ctx.llm.calls)
    await ctx.pipeline.respond(char, [dm_msg(mid, text, created=ctx.clock.now())], s)
    chats = [c for c in ctx.llm.calls[n:] if c["purpose"] == "chat"]
    return s.sent, chats[0]["messages"][0]["content"] if chats else ""


async def seed_chat(ctx, char, n=14, text="嗯嗯", uid=1, scope=None, gap=60):
    now = ctx.clock.now()
    for i in range(n):
        await ctx.db.execute(
            "INSERT INTO messages(character_id, author_id, role, content, created_at, scope_key, channel_id) "
            "VALUES(?,?,?,?,?,?,500)", (char.id, uid, "assistant" if i % 2 else "user", f"聊到第{i}句了" if i % 2 else text,
                                        now - (n - i) * gap, scope or f"dm:{uid}"))


async def set_rel(ctx, char, uid=1, **kw):
    rel = await ctx.rel.get(char.id, uid)
    for k, v in kw.items():
        setattr(rel, k, v)
    await ctx.rel._save(rel)


# ================================================================ 角色交集
@pytest.mark.asyncio
async def test_both_characters_remember_the_same_event(db, clock):
    clock.t = ts(2026, 12, 22, 21)
    s = Scheduler(db, clock, random.Random, event_library=[], crossovers=EVENTS)
    a, b = make_char(id="c1"), make_char(id="c2", name="阿晴")
    pa, pb = await s.plan_for(a, "2026-12-22"), await s.plan_for(b, "2026-12-22")
    ea, eb = pa["events"][0], pb["events"][0]
    assert ea["text"] == "煮多了分給阿晴" and eb["text"] == "小雨分了晚餐給自己"
    assert (ea["lo"], ea["hi"]) == (eb["lo"], eb["hi"]) and s.event_effects(b, clock.now()) == {"hunger": -0.3}
    assert await s.today_events(make_char(id="c9")) == []                    # 不相干的角色不知道
    fresh = Scheduler(db, clock, random.Random, event_library=[], crossovers=EVENTS)
    assert (await fresh.plan_for(a, "2026-12-22")) == pa                     # 重開機不會變、也不會重複加
    clock.t = ts(2026, 12, 23, 12)
    assert "（昨天）煮多了分給阿晴" in await s.today_events(a)


@pytest.mark.asyncio
async def test_old_plans_get_crossovers_and_rate_zero_turns_them_off(db, clock):
    clock.t = ts(2026, 12, 22, 21)
    c = make_char()
    await db.execute("INSERT INTO daily_plans(character_id,date,plan_json) VALUES('c1','2026-12-22',?)",
                     (json.dumps({"date": "2026-12-22", "jitter": [], "events": []}),))
    off = Scheduler(db, clock, random.Random, event_library=[], crossovers=EVENTS, crossover_rate=0)
    assert (await off.plan_for(c, "2026-12-21"))["events"] == []
    on = Scheduler(db, clock, random.Random, event_library=[], crossovers=EVENTS)
    assert [e["id"] for e in (await on.plan_for(c, "2026-12-22"))["events"]] == ["x_dinner"]


def test_crossover_file_is_consistent():
    chars = load_characters(load_config())
    lib = X.load_crossovers("characters/_crossovers.yaml")
    assert len(lib) >= 20 and len({e["id"] for e in lib}) == len(lib)
    s = Scheduler(None, None, random.Random)
    for ev in lib:
        assert set(ev["texts"]) <= set(chars) and "今天" not in "".join(ev["texts"].values())
        assert set(ev.get("effects") or {}) <= set(ev["texts"])
        assert all(o in chars[c].raw()["knows"] for c in ev["texts"] for o in ev["texts"] if o != c)
        _n, lo, _hi = s._window(ev, random.Random(0))
        days = [date(2026, 12, 21) + timedelta(days=i) for i in range(7)]
        for d in days:
            if not s._day_ok(ev, d, s._day_type(d)):
                continue
            for c in ev["texts"]:                                             # 發生的時候每個人都醒著
                act = s._resolve(chars[c], _local_ts(d, lo * 60 + 1, _tz(chars[c])), {})
                assert act.name != "sleep", (ev["id"], c, d)


def test_one_crossover_per_character_per_day():
    lib = [{"id": f"e{i}", "prob": 1.0, "texts": {"a": "x", b: "y"}} for i, b in enumerate("bcd")]
    got = X.pick_for_day(lib, "2026-12-22", random.Random, lambda e, d: True)
    assert len(got) == 1
    assert [e["id"] for e, _ in got] == [e["id"] for e, _ in X.pick_for_day(lib, "2026-12-22", random.Random, lambda e, d: True)]


# ================================================================ 天氣
def test_weather_describe_and_kinds(clock):
    clock.t = ts(2026, 12, 22, 14, 30)
    w = make_wx(clock, temp=11, rain=1.0, code=61)
    assert "台北" in w.describe(clock.now()) and "下小雨" in w.describe(clock.now()) and "11 度，很冷" in w.describe(clock.now())
    m = {k: w.matches(k, clock.now()) for k in KINDS}
    assert m["rain"] and m["cold_wave"] and m["cool"] and not (m["dry"] or m["clear"] or m["hot"] or m["offline"])
    later = make_wx(clock, over={3: {"precipitation": 2.0, "precipitation_probability": 80}})
    assert later.rain_soon(clock.now()) == "later" and "晚點可能會下雨" in later.describe(clock.now())
    assert make_wx(clock, over={0: {"precipitation": 2.0}}).matches("rain", clock.now()) is False      # 整點前那一小時的雨，已經停了
    assert make_wx(clock, over={0: {"precipitation": 2.0}}).matches("after_rain", clock.now())
    assert make_wx(clock, rain=3, gust=90, code=65).matches("typhoon", clock.now())


def test_stale_weather_is_unknown(clock):
    w = make_wx(clock, rain=2)
    clock.advance(13 * 3600)
    assert w.describe(clock.now()) == "" and w.matches("rain", clock.now()) is None and w.temp_at(clock.now()) is None


@pytest.mark.asyncio
async def test_weather_request_only_sends_location_and_failure_is_quiet(clock):
    seen = []

    def ok(req):
        seen.append(req)
        return httpx.Response(200, json=payload(clock.now(), temp=25))
    w = Weather(clock, latitude=25, longitude=121.5, place="台北", transport=httpx.MockTransport(ok))
    assert await w.refresh() and w.temp_at(clock.now()) == 25
    assert set(seen[0].url.params) == {"latitude", "longitude", "hourly", "past_days", "forecast_days", "timeformat", "timezone"}
    w.transport = httpx.MockTransport(lambda r: httpx.Response(500))
    assert not await w.refresh() and w.temp_at(clock.now()) == 25             # 舊的先留著
    w.transport = httpx.MockTransport(lambda r: httpx.Response(200, json={"oops": 1}))
    assert not await w.refresh() and w.temp_at(clock.now()) == 25


@pytest.mark.asyncio
async def test_weather_events_only_happen_when_true(db, clock):
    rain = [{"id": "wet", "text": "淋成落湯雞", "prob": 1.0, "window": ["12:00", "20:00"], "weather": "rain", "status": "🌧️"}]
    c = make_char()
    clock.t = ts(2026, 12, 22, 13)
    s = Scheduler(db, clock, random.Random, event_library=rain)
    s.weather = make_wx(clock, over={3: {"precipitation": 3.0}})              # 15～16 點才下雨
    assert await s.today_events(c) == [] and (await s.current_activity(c)).status == ""
    clock.t = ts(2026, 12, 22, 15, 10)
    assert await s.today_events(c) == ["淋成落湯雞"] and (await s.current_activity(c)).status == "🌧️"
    ev = (await s.plan_for(c, "2026-12-22"))["events"][0]
    assert ev["wx"] is True and ev["lo"] == 15.0
    clock.t = ts(2026, 12, 22, 19)
    s.weather = make_wx(clock)                                               # 之後放晴、預報更新：已經發生的事不會消失
    assert await s.today_events(c) == ["淋成落湯雞"]


@pytest.mark.asyncio
async def test_weather_event_dropped_when_it_never_matched(db, clock):
    lib = [{"id": "hot", "text": "熱到融化", "prob": 1.0, "window": ["10:00", "12:00"], "weather": "hot"},
           {"id": "quake", "text": "地震", "prob": 1.0, "window": ["10:00", "12:00"], "weather": "offline"}]
    clock.t = ts(2026, 12, 22, 13)
    s = Scheduler(db, clock, random.Random, event_library=lib)
    assert len(await s.today_events(make_char())) == 2                       # 沒開真實天氣：跟以前一樣
    s.weather = make_wx(clock, temp=15)
    assert await s.today_events(make_char()) == []
    assert all(e["wx"] is False for e in (await s.plan_for(make_char(), "2026-12-22"))["events"])


@pytest.mark.asyncio
async def test_real_temperature_drives_cold_and_prompt(db, clock):
    clock.t = ts(2026, 7, 10, 14)
    ctx = make_ctx(db, clock)
    c = make_char()
    hot = ctx.state.extra_baseline(c, clock.now())["sweaty"]
    ctx.weather = ctx.sched.weather = make_wx(clock, temp=8)
    x = ctx.state.extra_baseline(c, clock.now())
    assert hot > 0 and x["sweaty"] == 0 and x["chilly"] > 0.8
    _s, p = await say(ctx, c, "在幹嘛", "沒幹嘛")
    assert "大約 8 度" in p and "不一定在同一個地方" in p


@pytest.mark.asyncio
async def test_umbrella_hint_needs_rain_and_going_out(db, clock):
    ctx = make_ctx(db, clock, arcs=False)
    ctx.rng.random = lambda: 0.1
    c = make_char()
    ctx.weather = ctx.sched.weather = make_wx(clock, rain=2, code=63)
    assert "帶傘" not in (await say(ctx, c, "好無聊喔", "是喔"))[1]
    assert "帶傘" in (await say(ctx, c, "我準備出門了", "掰掰 記得帶傘", 2))[1]
    clock.advance(1800)
    assert "帶傘" not in (await say(ctx, c, "我要出門了", "掰", 3))[1]           # 半天內不重複


# ================================================================ 自然收尾
async def wind_ctx(db, clock, r=0.0, **kw):
    clock.t = ts(2026, 12, 22, 15)
    ctx = make_ctx(db, clock, arcs=False, special=False, **kw)
    ctx.rng.random = lambda: r
    c = make_char()
    await seed_chat(ctx, c)
    return ctx, c


@pytest.mark.asyncio
async def test_dry_chat_winds_down_then_must_make_sense(db, clock):
    ctx, c = await wind_ctx(db, clock)
    sent, p = await say(ctx, c, "嗯", "我去洗澡了 晚點聊", reply_need="short")
    assert sent and "不用硬找新話題" in p and "life_wind_down" in await decisions(db)
    clock.advance(600)
    p = (await say(ctx, c, "欸對了", "怎麼了", 2, reply_need="short"))[1]
    assert "分鐘前才說要先去忙" in p and "不用硬找新話題" not in p
    p = (await say(ctx, c, "嗯嗯", "嗯", 3, reply_need="short"))[1]
    assert "才說要先去忙" not in p and "不用硬找新話題" not in p                  # 只提醒一次，三小時內不再說要走


@pytest.mark.asyncio
@pytest.mark.parametrize("text,ap", [("你在幹嘛？", {}), ("好難過", {}), ("嗯", {"distress_level": 0.6}),
                                     ("嗯", {"user_emotion": "低落"}), ("嗯", {"reply_need": "deep"}), ("對不起", {"apology": True})])
async def test_never_leaves_when_needed(db, clock, text, ap):
    ctx, c = await wind_ctx(db, clock)
    assert "不用硬找新話題" not in (await say(ctx, c, text, "怎麼了", **ap))[1]


@pytest.mark.asyncio
async def test_no_wind_down_when_chat_is_alive_or_disabled(db, clock):
    ctx, c = await wind_ctx(db, clock, cfg_over={"behavior": {"wind_down_rate": 0}})
    assert "不用硬找新話題" not in (await say(ctx, c, "嗯", "嗯", reply_need="short"))[1]
    ctx, c = await wind_ctx(db, clock)
    await db.execute("UPDATE messages SET content='我今天跟同事去吃了一間超好吃的拉麵' WHERE role='user'")
    assert "不用硬找新話題" not in (await say(ctx, c, "嗯", "嗯", 2, reply_need="short"))[1]


@pytest.mark.asyncio
async def test_says_goodbye_before_next_activity(db, clock):
    ctx, _ = await wind_ctx(db, clock)
    day = [{"start": "00:00", "end": "15:10", "activity": "free", "availability": 1.0},
           {"start": "15:10", "end": "24:00", "activity": "work", "label": "在畫稿"}]
    c = make_char(schedule={"timezone": "Asia/Taipei", "jitter_min": 0, "weekday": day})
    await db.execute("UPDATE messages SET content='我今天跟同事去吃了一間超好吃的拉麵' WHERE role='user'")
    p = (await say(ctx, c, "那間真的很好吃", "我等等要畫稿了"))[1]
    assert "等等要開始忙了（在畫稿）" in p


@pytest.mark.asyncio
async def test_unsent_reply_is_not_recorded(db, clock):
    ctx, c = await wind_ctx(db, clock)
    ctx.llm.appraisals = [appraisal_json(reply_need="short")]
    ctx.llm.replies = [""]
    await ctx.pipeline.respond(c, [dm_msg(1, "嗯", created=clock.now())], FakeSender())
    assert await ctx.pipeline._kv_get("wind:c1:1") is None


# ================================================================ 心事
SECRETS = [{"id": "book", "when": {"trust": 24, "familiarity": 14}, "surface": "抽屜裡有東西", "text": "你畫過一本繪本被退稿。", "keys": ["繪本"]},
           {"id": "friend", "when": {"trust": 45, "stage": "close"}, "surface": "有個舊朋友", "text": "大學朋友不再聯絡。", "keys": ["大學"]}]


@pytest.mark.asyncio
async def test_secret_unlocks_in_order_and_is_remembered(db, clock):
    ctx = make_ctx(db, clock, arcs=False, special=False)
    ctx.rng.random = lambda: 0.0
    c = make_char(secrets=SECRETS)
    await seed_chat(ctx, c, 10, "我今天跟同事去吃拉麵")
    p = (await say(ctx, c, "你最近有心事嗎", "沒有啦"))[1]
    assert "抽屜裡有東西" in p and "退稿" not in p                              # 還不熟：內容根本不給模型
    await set_rel(ctx, c, trust=30, familiarity=20)
    p = (await say(ctx, c, "你最近有心事嗎", "嗯 之後再說", 2))[1]
    assert "退稿" in p and "secret_not_yet" in await decisions(db)              # 沒說出口：下次再說
    p = (await say(ctx, c, "你有心事嗎 說說看", "我以前畫過一本繪本", 3))[1]
    assert "secret_told" in await decisions(db)
    p = (await say(ctx, c, "你還有心事嗎", "沒了", 4))[1]
    assert "你跟對方說過這件心事：你畫過一本繪本" in p and "大學" not in p          # 下一段還沒解鎖
    await set_rel(ctx, c, trust=60, familiarity=60, affection=80, stage="close")
    assert "大學朋友" not in (await say(ctx, c, "你還有心事嗎", "嗯", 5))[1]       # 幾天內不會連說兩段
    clock.advance(5 * 86400)
    await seed_chat(ctx, c, 10, "我今天跟同事去吃拉麵")
    await set_rel(ctx, c, trust=60, familiarity=60, affection=80, stage="close")
    assert "大學朋友" in (await say(ctx, c, "你最近有心事嗎", "大學的時候…", 6))[1]


@pytest.mark.asyncio
async def test_secrets_never_reach_guild_prompt_and_forget_all_clears(db, clock):
    ctx = make_ctx(db, clock, arcs=False)
    c = make_char(secrets=SECRETS)
    await db.execute("INSERT INTO kv(key,value) VALUES('secret:c1:1',?)", (json.dumps({"told": {"book": 1.0}}),))
    await set_rel(ctx, c, trust=90, familiarity=90)
    ctx.llm.replies = ["嗨"]
    m = Msg(discord_id=1, channel_id=7, guild_id=9, author_id=1, author_name="阿明", content="你有心事嗎", created_at=clock.now(),
            is_dm=False, mentioned=True)
    await ctx.pipeline.respond(c, [m], FakeSender())
    p = [x for x in ctx.llm.calls if x["purpose"] == "chat"][0]["messages"][0]["content"]
    assert "繪本" not in p and "抽屜" not in p and "心事" not in p
    from companion.memory import MemorySystem
    mem = MemorySystem(db, ctx.llm, clock, ctx.rng, ctx.cfg)
    await mem.forget_all("c1", 1)
    assert await ctx.pipeline._kv_get("secret:c1:1") is None


def test_every_character_has_ordered_secrets():
    for c in load_characters(load_config()).values():
        s = life.secrets_of(c)
        assert len(s) == 3, c.id
        t = [x["when"]["trust"] for x in s]
        assert t == sorted(t) and s[-1]["when"]["stage"] == "close"
        assert all(x["surface"] and any(k in x["text"] for k in x["keys"]) for x in s)


# ================================================================ 溫和關心
def rows(clock, days=14, per_day=70, night=0, text="嗯嗯"):
    out = []
    base = datetime.fromtimestamp(clock.now(), TZ).replace(hour=20, minute=0)
    for d in range(days):
        for i in range(per_day):
            out.append({"created_at": (base - timedelta(days=d, seconds=i * 20)).timestamp(), "content": text})
        if d < night:
            out.append({"created_at": (base - timedelta(days=d)).replace(hour=3).timestamp(), "content": text})
    return out


def test_lean_needs_more_than_just_chatting_a_lot(clock):
    clock.t = ts(2026, 12, 22, 21)
    assert not life.lean_signals(rows(clock), TZ)["lean"]                     # 只是聊很多：不算
    assert life.lean_signals(rows(clock, night=6), TZ)["lean"]
    assert not life.lean_signals(rows(clock, per_day=5, night=6), TZ)["lean"]  # 夜貓子但聊不多：不算
    assert life.lean_signals(rows(clock, days=4, per_day=1, text="真的只有你懂我"), TZ)["lean"]


@pytest.mark.asyncio
async def test_care_is_gentle_rare_and_shared_between_characters(db, clock):
    clock.t = ts(2026, 12, 22, 21)
    ctx = make_ctx(db, clock, arcs=False, special=False)
    ctx.rng.random = lambda: 0.0
    a, b = make_char(), make_char(id="c2", name="阿晴")
    ctx.characters = {"c1": a, "c2": b}
    for d in range(5):
        await db.execute("INSERT INTO messages(character_id,author_id,role,content,created_at,scope_key) VALUES('c1',1,'user','只有你會聽我說',?,'dm:1')",
                         (clock.now() - d * 86400 - 7200,))
    await seed_chat(ctx, a, 8, "今天跟同事去吃了一間拉麵店")
    await seed_chat(ctx, b, 8, "今天跟同事去吃了一間拉麵店")
    p = (await say(ctx, a, "剛剛吃飽了", "有吃就好"))[1]
    assert "不要說教" in p and "太常找你" in p and "life_care" in await decisions(db)
    assert "太常找你" not in (await say(ctx, b, "剛剛吃飽了", "喔喔", 2))[1]       # 別的角色不會接力唸
    clock.advance(4 * 86400)
    assert await ctx.pipeline._is_lean(a, 1) is True


# ================================================================ 群聊吃醋
def gmsg(mid, text="阿晴你在幹嘛", uid=1, to="c2"):
    return Msg(discord_id=mid, channel_id=7, guild_id=9, author_id=uid, author_name="阿明", content=text, created_at=0.0,
               is_dm=False, talking_to=to)


async def jealous_ctx(db, clock, r=0.0, **kw):
    clock.t = ts(2026, 12, 22, 21)
    ctx = make_ctx(db, clock, arcs=False, special=False, **kw)
    ctx.rng.random = lambda: r
    a, b, d = make_char(), make_char(id="c2", name="阿晴"), make_char(id="c3", name="以恆")
    ctx.characters = {"c1": a, "c2": b, "c3": d}
    for c in (a, d):
        await set_rel(ctx, c, affection=70, trust=50, familiarity=60, stage="close")
    ctx.llm.replies = ["欸你們聊得很開心嘛"] * 9
    return ctx, a, d


async def chime(ctx, char, *msgs):
    s = FakeSender()
    n = len(ctx.llm.calls)
    for m in msgs:
        await ctx.pipeline.maybe_chime_in(char, [m], s)
    ps = [c["messages"][0]["content"] for c in ctx.llm.calls[n:] if c["purpose"] == "chat"]
    return s.sent, "\n".join(p for p in ps if "一點點酸" in p)


@pytest.mark.asyncio
async def test_jealous_once_a_day_across_characters(db, clock):
    ctx, a, d = await jealous_ctx(db, clock)
    _s, p = await chime(ctx, a, gmsg(1), gmsg(2))
    assert not p                                                            # 才講兩句，還沒感覺
    sent, p = await chime(ctx, a, gmsg(3))
    assert sent and "跟你認識的阿晴聊得很開心" in p and "不要說沒人理你" in p and "想插一句" not in p
    assert not (await chime(ctx, d, gmsg(3), gmsg(4), gmsg(5), gmsg(6)))[1]    # 另一個角色今天不會再來一次
    ctx.pipeline.__dict__.pop("_jealous_at")                                 # 重開機也記得
    assert not (await chime(ctx, d, gmsg(7)))[1]
    clock.advance(25 * 3600)
    assert (await chime(ctx, d, gmsg(8), gmsg(9), gmsg(10)))[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["sad", "stranger", "off", "lean", "nobody", "level0"])
async def test_jealous_stays_out_of_it(db, clock, why):
    ctx, a, _d = await jealous_ctx(db, clock, cfg_over={"behavior": {"jealous_rate": 0}} if why == "off" else None)
    msgs = [gmsg(i) for i in range(1, 6)]
    if why == "sad":
        msgs = [gmsg(i, "阿晴我好難過") for i in range(1, 6)]
    if why == "nobody":
        msgs = [gmsg(i, "今天天氣不錯", to="") for i in range(1, 6)]
    if why == "stranger":
        await set_rel(ctx, a, affection=20, stage="stranger")
    if why == "level0":
        a = make_char(temperament={"jealousy": 0})
    if why == "lean":
        for i in range(5):
            await db.execute("INSERT INTO messages(character_id,author_id,role,content,created_at,scope_key) VALUES('c1',1,'user','只有你懂我',?,'dm:1')",
                             (clock.now() - i * 86400 - 60,))
    assert not (await chime(ctx, a, *msgs))[1]


def test_bot_knows_who_is_being_talked_to(logged):
    from test_discord_layer import make_bot, make_ctx as dctx, make_message
    ctx = dctx(users=[5])
    ctx.characters = {"xiaoyu": Obj({"id": "xiaoyu", "name": "小雨", "aliases": []}),
                      "ahqing": Obj({"id": "ahqing", "name": "阿晴", "aliases": ["晴晴"]})}
    ctx.bot_ids = {777: "ahqing"}
    bot = make_bot(ctx)
    assert bot.build_msg(make_message(5, "晴晴早安", guild=9)).talking_to == "ahqing"
    assert bot.build_msg(make_message(5, "早安", guild=9, mentions=[777])).talking_to == "ahqing"
    assert bot.build_msg(make_message(5, "大家早安", guild=9)).talking_to == ""
    assert bot.build_msg(make_message(5, "阿晴早安")).talking_to == ""          # 私訊


# ================================================================ 開發者指令
@pytest.mark.asyncio
async def test_dev_set_values(db, clock):
    ctx = make_ctx(db, clock, arcs=False)
    c = make_char()
    out = await dt.set_rel(ctx, c, 1, "affection", 999)
    assert "→ 100.00" in out
    await dt.set_rel(ctx, c, 1, "trust", 60)
    assert "→ 親近" in await dt.set_rel(ctx, c, 1, "familiarity", 60)
    await dt.set_rel(ctx, c, 1, "longing", 0.7)
    assert (await ctx.rel.update_longing(c, 1)).longing == pytest.approx(0.7, abs=0.01)     # 背景重算後不會被蓋掉
    await dt.set_state(ctx, c, "mood", -5)
    await dt.set_state(ctx, c, "hunger", 0.9)
    st = await ctx.state.get(c)
    assert st.mood == -1 and st.hunger == pytest.approx(0.9)
    assert set(dt.STATE_ZH) == set(dt.ALL_DIMS)


@pytest.mark.asyncio
async def test_dev_event_and_views(db, clock):
    clock.t = ts(2026, 12, 22, 21)
    ctx = make_ctx(db, clock, arcs=False)
    ctx.sched._library, ctx.sched._crossovers = [], [{**EVENTS[0], "prob": 0.0}]
    a, b = make_char(secrets=SECRETS), make_char(id="c2", name="阿晴")
    ctx.characters = {"c1": a, "c2": b}
    assert dt.search_events(ctx, a, "阿晴") == [("dinner", "交集｜煮多了分給阿晴")]
    assert "沒有角色交集" in await dt.crossover_text(ctx)
    assert "小雨分了晚餐" in await dt.force_event(ctx, a, "dinner")
    await dt.force_event(ctx, a, "dinner")
    assert await ctx.sched.today_events(a) == ["煮多了分給阿晴"] and await ctx.sched.today_events(b) == ["小雨分了晚餐給自己"]
    assert "`dinner`" in await dt.crossover_text(ctx)
    assert "找不到" in await dt.force_event(ctx, a, "nope")
    assert "需要信任 24、熟悉 14" in await dt.secrets_text(ctx, a, 1) and "先說完前一段" in await dt.secrets_text(ctx, a, 1)
    assert "沒有開" in dt.weather_text(ctx)
    ctx.weather = make_wx(clock, rain=2, code=63)
    assert "rain" in dt.weather_text(ctx)
    assert "14 天" in await dt.care_text(ctx, a, 1)
    assert dt.prompt_text(ctx, a, 1) == ""
    await say(ctx, a, "嗨", "嗨嗨")
    assert "===== system =====" in dt.prompt_text(ctx, a, 1) and dt.prompt_text(ctx, a, 2) == ""
    assert "**reply**" in await dt.log_text(ctx, a)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,mark", [("wind_down", "不用硬找新話題"), ("secret", "退稿"), ("care", "太常找你")])
async def test_dev_trigger_fires_once(db, clock, kind, mark):
    clock.t = ts(2026, 12, 22, 15)
    ctx = make_ctx(db, clock, arcs=False, special=False)
    ctx.rng.random = lambda: 0.99
    c = make_char(secrets=SECRETS)
    ctx.pipeline.force_life("c1", 1, kind)
    assert mark not in (await say(ctx, c, "我好難過", "怎麼了", distress_level=0.6))[1]      # 安全條件照舊
    assert mark in (await say(ctx, c, "今天吃了拉麵", "喔喔", 2))[1]
    clock.advance(4 * 3600)
    p = (await say(ctx, c, "今天吃了拉麵", "喔喔喔", 3))[1]
    assert mark not in p


@pytest.mark.asyncio
async def test_dev_trigger_does_not_get_stuck(db, clock):
    ctx, c = await wind_ctx(db, clock)
    ctx.pipeline.force_life("c1", 1, "weather")                              # 沒有天氣資料，不可能成立
    await say(ctx, c, "嗯", "嗯嗯", reply_need="short")
    assert "life_trigger_impossible" in await decisions(db)
    assert "不用硬找新話題" in (await say(ctx, c, "嗯", "我去忙一下", 2, reply_need="short"))[1]


@pytest.mark.asyncio
async def test_dev_trigger_jealous(db, clock):
    ctx, a, _ = await jealous_ctx(db, clock, r=0.99)
    ctx.pipeline.force_life("c1", 1, "jealous")
    assert (await chime(ctx, a, gmsg(1)))[1]
    assert not (await chime(ctx, a, gmsg(2)))[1]


@pytest.mark.asyncio
async def test_dev_commands_are_owner_only(logged):
    from test_discord_layer import cmd, inter, make_bot, make_ctx as dctx
    ctx = dctx(users=[5])
    bot = make_bot(ctx)
    calls = [("debug", "weather"), ("debug", "crossover"), ("debug", "secrets"), ("debug", "care"), ("debug", "log"),
             ("debug", "prompt"), ("dev", "secret-reset")]
    for path in calls:
        i = inter(5)
        await cmd(bot, *path).callback(i)
        assert "管理員" in i.response.sent[0][0], path
    for name, args in (("rel", ("trust", 50)), ("state", ("mood", 0)), ("event", ("x",)), ("trigger", ("care",)), ("proactive", ("miss_you",))):
        i = inter(5)
        await cmd(bot, "dev", name).callback(i, *args)
        assert len(i.response.sent) == 1 and "管理員" in i.response.sent[0][0], name
    i = inter(1)
    await cmd(bot, "debug", "weather").callback(i)
    assert "沒有開" in i.response.sent[0][0] and i.response.sent[0][1] is True
