"""構思時間在 pipeline 的用法：連續聊天減半、危機不構思、媒體後補的那一則不再構思。"""
import companion.pipeline as pl
from companion.types import Appraisal

from test_late_reply import tcfg
from test_pipeline_flow import CHAR, FakeSender, env, msg  # noqa: F401  (env 是 fixture)

FIXED = 4.6     # 避開 _wait_reply 每段 2 秒的 sleep


def _fixed_compose(monkeypatch):
    monkeypatch.setattr(pl, "compose_delay", lambda *a, **k: FIXED)


async def _chat_once(env, *, continuous: bool, distress: float = 0.0):
    p = env.make(6)
    p.cfg = p.ctx.cfg = tcfg()
    if continuous:      # 一分鐘前才回過 → 連續對話中
        await env.db.execute("INSERT INTO messages(character_id,guild_id,channel_id,author_id,role,content,"
                             "discord_msg_id,created_at,scope_key) VALUES('c1',NULL,500,0,'assistant','對啊',99,?,"
                             "'dm:1')", (env.clock.now() - 60,))
    env.appraisal = Appraisal(reply_need="normal", distress_level=distress)
    env.llm.script = ["哈哈"]
    s = FakeSender()
    await p.respond(CHAR, [msg(3, "真的假的")], s)
    assert s.sent
    return env.clock.slept


async def test_compose_full_when_not_continuous(env, monkeypatch):
    _fixed_compose(monkeypatch)
    slept = await _chat_once(env, continuous=False)
    assert FIXED in slept and FIXED / 2 not in slept


async def test_compose_halved_in_continuous_chat(env, monkeypatch):
    _fixed_compose(monkeypatch)
    slept = await _chat_once(env, continuous=True)
    assert FIXED / 2 in slept and FIXED not in slept


async def test_no_compose_in_crisis(env, monkeypatch):
    _fixed_compose(monkeypatch)
    slept = await _chat_once(env, continuous=False, distress=0.9)
    assert FIXED not in slept and FIXED / 2 not in slept


async def test_media_tail_bubble_has_no_compose(env, monkeypatch):
    """送媒體時把最後一則拆到媒體後面：那一則是同一段回覆的延續，compose 倍率 = 0。"""
    p = env.make(1)
    calls = []

    async def fake_bubbles(char, bubbles, sender, state, **kw):
        calls.append((list(bubbles), kw.get("compose", 1.0)))
        return list(bubbles)

    async def fake_media(*a, **k):
        return True

    monkeypatch.setattr(p, "_send_bubbles", fake_bubbles)
    monkeypatch.setattr(p, "_send_media", fake_media)
    monkeypatch.setattr(p.ctx.rng, "random", lambda: 0.0)       # 一定走「媒體夾在中間」
    item = {"kind": "emoji", "name": "cat", "text": ":cat:"}
    await p._send_with_media(CHAR, ["一", "二", "三"], item, FakeSender(), None, scope="dm:1", channel_id=500,
                             guild_id=None, user_id=1, reply_to=None, compose=0.5)
    assert calls == [(["一", "二"], 0.5), (["三"], 0.0)]


async def test_crisis_typing_is_capped(env, monkeypatch):
    """危機時就算打字很慢（剛醒、精力低），每則打字時間也不超過 CRISIS_TYPING_MAX。"""
    seen = []
    monkeypatch.setattr(pl, "typing_delay", lambda *a, **k: 24.0)
    orig = pl.Pipeline._deliver_bubble

    async def spy(self, char, b, sender, *, d, **kw):
        seen.append(d)
        return await orig(self, char, b, sender, d=d, **kw)
    monkeypatch.setattr(pl.Pipeline, "_deliver_bubble", spy)
    await _chat_once(env, continuous=False, distress=0.9)
    assert seen and all(x <= pl.CRISIS_TYPING_MAX for x in seen)
    seen.clear()
    await _chat_once(env, continuous=False, distress=0.0)
    assert seen and seen[0] == 24.0          # 平常不受影響
