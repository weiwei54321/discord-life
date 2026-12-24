import asyncio

from companion.state.relationship import RelationshipStore
from companion.types import Appraisal
from state_helpers import FakeClock, FakeDB, make_char, ts


def run(c):
    return asyncio.run(c)


def mk():
    db = FakeDB()
    clock = FakeClock(ts(2026, 12, 21, 12))
    return RelationshipStore(db, clock), clock, db


def test_create_and_interaction():
    store, clock, _ = mk()
    ch = make_char()
    rel = run(store.get("mei", 1))
    assert rel.stage == "stranger" and rel.msg_count == 0
    rel = run(store.on_interaction(ch, 1, Appraisal(affection_delta=1)))
    assert rel.msg_count == 1 and rel.affection > 20 and rel.last_interaction_at == clock.now()
    assert run(store.get("mei", 1)).msg_count == 1


def test_daily_cap_and_reset():
    store, clock, _ = mk()
    ch = make_char()
    from companion.state.relationship import CAPS, NEG_CAPS
    for _ in range(200):
        rel = run(store.on_interaction(ch, 1, Appraisal(affection_delta=2)))
    # 一天最多加 CAPS（用乘過邊際遞減之後的實際變化量來扣）
    assert 20 + 1.0 < rel.affection <= 20 + CAPS["aff"] + 1e-6
    assert rel.trust - 20 <= CAPS["trust"] + 1e-6 and rel.familiarity - 5 <= CAPS["fam"] + 1e-6
    a1 = rel.affection
    clock.advance(24 * 3600)
    rel = run(store.on_interaction(ch, 1, Appraisal(affection_delta=2)))
    assert rel.affection > a1
    # 負向同樣有上限
    a2 = rel.affection
    for _ in range(100):
        rel = run(store.on_interaction(ch, 1, Appraisal(affection_delta=-2)))
    assert rel.affection >= a2 - NEG_CAPS["aff"] - 1e-6


def test_longing_growth_reset_attachment():
    def longing_after(att, hours):
        store, clock, _ = mk()
        ch = make_char(temperament={"attachment": att})
        run(store.get("mei", 1))
        run(store.on_interaction(ch, 1, Appraisal()))
        clock.advance(hours * 3600)
        return run(store.update_longing(ch, 1)).longing
    a, s, v = longing_after("anxious", 24), longing_after("secure", 24), longing_after("avoidant", 24)
    assert a > s > v > 0
    assert longing_after("secure", 48) > s
    assert longing_after("secure", 100000) <= 1.0
    store, clock, _ = mk()
    ch = make_char()
    run(store.on_interaction(ch, 1, Appraisal()))
    clock.advance(30 * 3600)
    assert run(store.update_longing(ch, 1)).longing > 0.1
    assert run(store.on_interaction(ch, 1, Appraisal())).longing == 0.0


def test_stage_dm_and_describe():
    store, clock, db = mk()
    ch = make_char()
    rel = run(store.get("mei", 1))
    rel.affection, rel.trust, rel.familiarity = 70, 60, 50
    assert store.compute_stage(ch, rel) == "close"
    rel.affection, rel.familiarity = 36, 17
    assert store.compute_stage(make_char(stance="高冷"), rel) == "stranger"
    assert store.compute_stage(ch, rel) == "acquaintance"
    assert run(store.users_with_dm("mei")) == []
    run(store.set_dm_channel("mei", 1, 999))
    lst = run(store.users_with_dm("mei"))
    assert len(lst) == 1 and lst[0].dm_channel_id == 999
    rel.longing, rel.stage = 0.8, "close"
    d = store.describe(ch, rel)
    assert "想他" in d and not any(c.isdigit() for c in d)


# ------------------------------------------------------------------ 熟悉度依互動深度
def test_familiarity_depends_on_depth():
    from companion.state.relationship import FAM_MAX, FAM_MIN, familiarity_gain, interaction_depth
    shallow = interaction_depth("嗯嗯")
    mid = interaction_depth("今天午餐吃了牛肉麵")
    deep = interaction_depth("跟你說，我其實最近工作壓力很大，老闆一直改需求，回家都累到不想講話", Appraisal(intensity=0.6))
    assert shallow < mid < deep
    assert familiarity_gain(shallow) < 0.06 and familiarity_gain(deep) > 0.2
    assert FAM_MIN <= familiarity_gain(0) and familiarity_gain(1) <= FAM_MAX
    assert interaction_depth("今天午餐吃了牛肉麵", turns=3) > mid          # 來回聊了好幾輪


def test_on_interaction_short_chat_adds_less_familiarity():
    def gain(text):
        store, clock, _ = mk()
        ch = make_char()
        before = run(store.get("mei", 1)).familiarity
        return run(store.on_interaction(ch, 1, Appraisal(), text=text)).familiarity - before
    assert gain("哈哈") < gain("我小時候住在台南，最喜歡巷口那家鍋燒意麵") / 3


# ------------------------------------------------------------------ 久未聯絡的衰減
def test_long_absence_decays_to_floor():
    from companion.state.relationship import DECAY_FLOOR_RATIO
    store, clock, db = mk()
    ch = make_char()
    run(store.get("mei", 1))
    run(store.on_interaction(ch, 1, Appraisal()))
    run(db.execute("UPDATE relationships SET affection=60, familiarity=50 WHERE character_id='mei' AND user_id=1"))
    run(store.on_interaction(ch, 1, Appraisal()))      # 記下歷史最高
    peak_aff = run(store.get("mei", 1)).affection
    clock.advance(10 * 86400)
    rel = run(store.update_longing(ch, 1))
    assert rel.affection == peak_aff                     # 兩週內不衰減
    clock.advance(10 * 86400)                            # 第 20 天：衰減約 6 天
    rel = run(store.update_longing(ch, 1))
    assert peak_aff - 2.5 < rel.affection < peak_aff - 1.0
    again = run(store.update_longing(ch, 1))             # 重複呼叫不會重複扣
    assert again.affection == rel.affection
    clock.advance(400 * 86400)
    rel = run(store.update_longing(ch, 1))
    assert rel.affection >= peak_aff * DECAY_FLOOR_RATIO - 1e-6
    assert rel.affection == run(store.get("mei", 1)).affection     # 有寫回
    assert rel.familiarity >= 50 * DECAY_FLOOR_RATIO - 1e-6 and rel.familiarity < 50


# ------------------------------------------------------------------ 階段遲滯
def test_stage_hysteresis():
    store, clock, db = mk()
    ch = make_char(stance="普通的上班族")      # 不冷不熱：門檻倍率 1.0
    rel = run(store.get("mei", 1))
    rel.affection, rel.trust, rel.familiarity = 33, 30, 16
    assert store.compute_stage(ch, rel, prev="stranger") == "acquaintance"     # 升階照原門檻
    rel.affection = 31                                                          # 掉到門檻下一點點
    assert store.compute_stage(ch, rel) == "stranger"                           # 不給 prev：沒有遲滯
    assert store.compute_stage(ch, rel, prev="acquaintance") == "acquaintance"  # 有 prev：不會馬上降
    assert store.compute_stage(ch, rel, prev="stranger") == "stranger"          # 寬鬆門檻不會讓人升階
    rel.affection = 20
    assert store.compute_stage(ch, rel, prev="acquaintance") == "stranger"      # 真的掉很多才降
    rel.affection, rel.trust, rel.familiarity = 55, 42, 38                      # close 的寬鬆門檻內
    assert store.compute_stage(ch, rel, prev="close") == "close"
    assert store.compute_stage(ch, rel, prev="acquaintance") == "acquaintance"


# ------------------------------------------------------------------ 和好後信任暫時打折
def test_trust_dip_recovers():
    store, clock, db = mk()
    ch = make_char()
    rel = run(store.get("mei", 1))
    run(store.trust_dip(ch, 1, 6.0))
    assert run(store.trust_penalty("mei", 1)) == 6.0
    assert run(store.effective_trust(ch, rel)) == rel.trust - 6.0
    clock.advance(36 * 3600)
    assert abs(run(store.trust_penalty("mei", 1)) - 3.0) < 1e-6
    clock.advance(40 * 3600)
    assert run(store.trust_penalty("mei", 1)) == 0.0
    assert run(store.get("mei", 1)).trust == rel.trust                  # 本身的信任值沒被動到


def test_describe_uses_discounted_trust():
    """剛和好時階段用打折後的信任，describe 也要一致，不能還寫「你很信任對方」。"""
    store, clock, db = mk()
    ch = make_char(stance="普通的上班族")
    run(store.get("mei", 1))
    run(db.execute("UPDATE relationships SET affection=80, trust=75, familiarity=60, stage='close' "
                   "WHERE character_id='mei' AND user_id=1"))
    assert "很信任" in store.describe(ch, run(store.get("mei", 1)))
    run(store.trust_dip(ch, 1, 12.0))
    rel = run(store.get("mei", 1))
    assert rel.trust_dip == 12.0 and rel.trust == 75
    assert "很信任" not in store.describe(ch, rel)
    rel = run(store.on_interaction(ch, 1, Appraisal()))
    assert "很信任" not in store.describe(ch, rel)
    clock.advance(80 * 3600)                                            # 折扣恢復
    assert "很信任" in store.describe(ch, run(store.get("mei", 1)))


def test_update_longing_stage_uses_discounted_trust():
    """久未聯絡衰減時重算階段，也要用打折後的信任。"""
    store, clock, db = mk()
    ch = make_char(stance="普通的上班族")
    run(store.get("mei", 1))
    run(store.on_interaction(ch, 1, Appraisal()))
    run(db.execute("UPDATE relationships SET affection=80, trust=46, familiarity=60, stage='close' "
                   "WHERE character_id='mei' AND user_id=1"))
    clock.advance(20 * 86400)
    run(store.trust_dip(ch, 1, 15.0))
    rel = run(store.update_longing(ch, 1))
    assert rel.stage == "acquaintance"            # 46-15 掉到 close 的寬鬆門檻以下
    # 對照：沒有折扣時只會微幅衰減、維持 close
    store2, clock2, db2 = mk()
    run(store2.get("mei", 1))
    run(store2.on_interaction(ch, 1, Appraisal()))
    run(db2.execute("UPDATE relationships SET affection=80, trust=46, familiarity=60, stage='close' "
                    "WHERE character_id='mei' AND user_id=1"))
    clock2.advance(20 * 86400)
    assert run(store2.update_longing(ch, 1)).stage == "close"


def test_after_makeup_updates_current_rel_trust_dip():
    """和好當輪：寫入信任折扣後，同一個 rel 物件（後面 describe 要用的）也要帶上新的 trust_dip。"""
    from types import SimpleNamespace

    from companion.behavior.human import HumanMixin
    store, clock, db = mk()
    ch = make_char(stance="普通的上班族")
    run(store.get("mei", 1))
    run(db.execute("UPDATE relationships SET affection=80, trust=75, familiarity=60, stage='close' "
                   "WHERE character_id='mei' AND user_id=1"))
    rel = run(store.get("mei", 1))
    assert getattr(rel, "trust_dip", 0.0) == 0.0 and "很信任" in store.describe(ch, rel)
    fake = SimpleNamespace(ctx=SimpleNamespace(rel=store, mem=None))
    up = SimpleNamespace(peak=1.0, reconciled="被兇")
    run(HumanMixin._after_makeup(fake, ch, 1, up, rel))
    assert rel.trust_dip == 8.0
    assert "很信任" not in store.describe(ch, rel)
