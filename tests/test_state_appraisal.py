import asyncio

from companion.state.appraisal import appraise
from companion.types import Activity, CharacterState, Relationship
from state_helpers import FakeLLM, make_char

ACT = Activity("free", 1.0, 0.0, "online", label="在家")


def go(llm, text="好"):
    return asyncio.run(appraise(llm, make_char(), state=CharacterState("mei"), rel=Relationship("mei", 1),
                                activity=ACT, recent=[{"role": "user", "name": "u", "content": "x"}] * 6,
                                batch_text=text))


def test_fallback_on_exception():
    a = go(FakeLLM(exc=RuntimeError("boom")))
    assert a.reply_need == "normal" and a.distress_level == 0
    assert go(FakeLLM(result="not a dict")).reply_need == "normal"


def test_clamping_and_validation():
    llm = FakeLLM(result={"reply_need": "weird", "react_emoji": "x", "valence_impact": 9, "intensity": -3,
                          "distress_level": 5, "affection_delta": 10, "retrieval_query": "q",
                          "needs_tool": "yes", "topics": ["a", "b"]})
    a = go(llm)
    assert a.reply_need == "normal" and a.valence_impact == 1 and a.intensity == 0
    assert a.distress_level == 1 and a.affection_delta == 2 and a.needs_tool is False
    msgs, schema, kw = llm.calls[0]
    assert kw["purpose"] == "appraisal" and kw["params"]["temperature"] <= 0.3
    assert len(llm.calls) == 1 and msgs[-1]["content"].count("x") <= 4 + 2  # 只帶最近 4 則


def test_good_output_and_react():
    a = go(FakeLLM(result={"reply_need": "react", "react_emoji": "😂", "valence_impact": 0.2,
                           "intensity": 0.1, "topics": ["貓"]}))
    assert a.reply_need == "react" and a.react_emoji == "😂" and a.topics == ["貓"]
    assert go(FakeLLM(result={"reply_need": "react"})).reply_need == "short"  # 沒 emoji 不能 react
