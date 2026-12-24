from datetime import datetime
import re

from companion.prompt.builder import build_chat_messages
from companion.types import Activity, Obj

CHAR = Obj({
    "name": "小雨", "identity": "你是小雨，插畫師。", "personality": "溫柔慢熱",
    "speech_style": {"tone": "輕聲細語", "catchphrases": ["欸", "嗯嗯"]},
    "texting_habits": {"description": "你很少打句號。", "period_drop": 0.9},
    "stance": {"default": "慢熱"}, "interests": ["插畫"],
    "example_dialogues": [{"user": "晚安", "char": ["晚安～", "好好睡"]}],
})
CFG = Obj({"safety": {"crisis_resources": "撥 1925"}})
ACT = Activity("free", 1.0, 0, "online", label="晚上放鬆")


def build(**kw):
    args = dict(cfg=CFG, char=CHAR, user_name="阿明", profile="他是工程師", memories=["三週前：他說胃不好"],
                diary="最近都在聊工作", followups=["面試結果如何"], state_desc="你有點累，心情不錯",
                rel_desc="你們很熟", activity=ACT, today_events=["貓踩鍵盤"], now_local=datetime(2026, 1, 2, 21, 40),
                plan="short", hints=["這次不用反問"], history=[
                    {"role": "user", "name": "阿明", "content": "嗨"},
                    {"role": "assistant", "name": "小雨", "content": "欸 嗨"},
                    {"role": "other", "name": "路人", "content": "路過"}],
                batch_text="在幹嘛", in_guild=False, tool_enabled=False)
    args.update(kw)
    return build_chat_messages(**args)


def test_static_first_ordering():
    m = build()
    s = m[0]["content"]
    order = ["你是小雨", "打字習慣", "說話規則", "了解", "現在的情況", "三週前", "最近都在聊工作", "面試結果如何", "這次回 1 句，15 字內", "這次不用反問"]
    pos = [s.index(x) for x in order]
    assert pos == sorted(pos), pos
    assert "絕對不要說「根據記憶」" in s
    assert "撥 1925" in s and "不能說自己是真人" in s


def test_history_and_last_turn():
    m = build()
    assert m[-1] == {"role": "user", "content": "在幹嘛"}
    assert m[1] == {"role": "user", "content": "嗨"}
    assert m[2]["role"] == "assistant"
    assert m[3]["content"] == "路人: 路過"
    g = build(in_guild=True)
    assert g[1]["content"] == "阿明: 嗨"


def test_no_raw_numbers_from_state():
    s = build()[0]["content"]
    assert not re.search(r"\d\.\d", s)           # 沒有小數數值
    assert "0.9" not in s and "period_drop" not in s


def test_tool_instruction_only_when_enabled():
    assert "pyeval" not in build()[0]["content"]
    assert "pyeval" in build(tool_enabled=True)[0]["content"]
