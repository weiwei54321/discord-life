"""用真實的 characters/*.yaml 跑排程、狀態、後處理，避免模組間欄位約定不一致。"""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from state_helpers import FakeDB, FakeClock  # noqa: E402

from companion.config import load_config, load_characters
from companion.state.engine import StateEngine, describe_state
from companion.state.relationship import RelationshipStore
from companion.state.schedule import Scheduler
from companion.behavior.postprocess import postprocess
from companion.behavior.typing import typing_delay, maybe_typo


@pytest.mark.parametrize("day", range(0, 40, 3))
@pytest.mark.parametrize("hour", [0, 4, 9, 13, 19, 23])
def test_real_characters_full_day(day, hour, monkeypatch):
    import asyncio
    monkeypatch.setenv("OWNER_ID", "1")
    cfg = load_config()
    chars = load_characters(cfg)

    async def run():
        for cid, char in chars.items():
            clock = FakeClock(1.8e9 + day * 86400 + hour * 3600)
            db = FakeDB()
            rng = random.Random(day * 31 + hour)
            sched = Scheduler(db, clock, lambda s: random.Random(s))
            eng = StateEngine(db, clock, rng, sched)
            rels = RelationshipStore(db, clock)
            await sched.current_activity(char)
            await sched.today_events(char)
            st = await eng.get(char)
            rel = await rels.get(cid, 7)
            assert describe_state(st, rel) and rels.describe(char, rel)
            out = postprocess("今天有點累。\n早點睡！！！", plan="normal", char=char, state=st, rel=rel,
                              rng=rng, cfg=cfg)
            assert out and all(out)
            assert typing_delay(out[0], char, st, rng) >= 0
            maybe_typo(out[0], char, st, rng)

    asyncio.run(run())
