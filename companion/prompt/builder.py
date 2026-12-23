"""組 prompt：靜態在前（人設/規則）→ 動態在後。不放任何原始數值，只用自然語言描述。"""
from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path

from companion.behavior.opinion import opinion_block
from companion.behavior.postprocess import PLAN_LIMITS
from companion.types import Activity, Obj

_TPL = Path(__file__).parent / "templates"

PLAN_LINES = {
    "short": "這次回 1 句，15 字內",
    "normal": "這次回 1～2 句，每句 25 字內",
    "deep": "這次可以回 2～4 句，總共 100 字內",
    "letter": "這次可以說多一點：3～5 句，每句一行，總共 160 字內",
}
_WD = "一二三四五六日"


_MEDIA_MARK = "<!--MEDIA_RULES-->"


@lru_cache(maxsize=None)
def _template(name: str) -> str:
    return (_TPL / name).read_text(encoding="utf-8").strip()


def _chat_rules() -> str:
    return _template("chat_rules.md").split(_MEDIA_MARK)[0].strip()


def _media_rules() -> str:
    parts = _template("chat_rules.md").split(_MEDIA_MARK)
    return parts[1].strip() if len(parts) > 1 else ""


def _raw(x):
    return x.raw() if isinstance(x, Obj) else x


def _lines(v) -> list[str]:
    v = _raw(v)
    if v is None or v == "":
        return []
    if isinstance(v, str):
        return [v.strip()]
    if isinstance(v, dict):
        return [f"{k}：{_s(val)}" for k, val in v.items()]
    if isinstance(v, (list, tuple)):
        return [_s(i) for i in v]
    return [str(v)]


def _s(v) -> str:
    v = _raw(v)
    if isinstance(v, dict):
        return "；".join(f"{k}：{_s(x)}" for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return "、".join(_s(i) for i in v)
    return str(v)


def _habits_text(char: Obj) -> str:
    th = _raw(char.get("texting_habits"))
    if isinstance(th, str):
        return th.strip()
    if isinstance(th, dict):
        for k in ("description", "desc", "style", "text"):
            if isinstance(th.get(k), str):
                return th[k].strip()
    return ""


def _dialogues(char: Obj) -> list[str]:
    out = []
    for item in _raw(char.get("example_dialogues")) or []:
        item = _raw(item)
        if isinstance(item, dict):
            u = item.get("user") or item.get("u") or item.get("對方") or ""
            a = item.get("assistant") or item.get("char") or item.get("you") or item.get("a") or item.get("你") or ""
            if isinstance(a, (list, tuple)):
                a = "\n你：".join(str(x) for x in a)
            out.append(f"對方：{u}\n你：{a}")
        else:
            out.append(str(item))
    return out


def _static_part(cfg, char: Obj, tool_enabled: bool) -> str:
    name = char.get("name", "")
    parts = [f"你是「{name}」。以下是你的設定，你就是這個人，不要提到這是設定。"]
    ident = _lines(char.get("identity"))
    if ident:
        parts.append("## 你是誰\n" + "\n".join(ident))
    pers = _lines(char.get("personality"))
    if pers:
        parts.append("## 個性\n" + "\n".join(pers))
    ss = _raw(char.get("speech_style"))
    if isinstance(ss, dict):
        sl = []
        for k in ("tone", "語氣", "description"):
            if ss.get(k):
                sl.append(_s(ss[k]))
        cp = ss.get("catchphrases") or ss.get("口頭禪")
        if cp:
            sl.append("偶爾會用的口頭禪（別每句都用）：" + _s(cp))
        if sl:
            parts.append("## 說話風格\n" + "\n".join(sl))
    habits = _habits_text(char)
    if habits:
        parts.append("## 打字習慣\n" + habits)
    st = _raw(char.get("stance"))
    if isinstance(st, dict):
        names = {"default": "一般人", "owner": "對你的主人（bot owner）"}
        stance = [f"{names.get(k, k)}：{_s(v).strip()}" for k, v in st.items()]
    else:
        stance = _lines(st)
    if stance:
        parts.append("## 你對人的態度\n" + "\n".join(stance))
    interests = _raw(char.get("interests"))
    if interests:
        parts.append("## 你感興趣的事\n" + _s(interests))
    opinions = opinion_block(char)          # 只依角色檔：靜態段落不變，prompt cache 照樣有效
    if opinions:
        parts.append(opinions)
    knows = _lines(char.get("knows"))
    if knows:
        parts.append("## 你認識的其他人\n" + "\n".join("- " + k for k in knows))
    dlg = _dialogues(char)
    if dlg:
        parts.append("## 範例對話（只參考語氣，不要照抄）\n" + "\n\n".join(dlg))
    crisis = ""
    try:
        crisis = cfg.safety.crisis_resources
    except Exception:
        pass
    parts.append(_chat_rules().replace("{crisis_resources}", crisis or ""))
    if tool_enabled:
        parts.append(_template("tool_rules.md"))
    return "\n\n".join(parts)


def _time_label(now: datetime) -> str:
    h = now.hour
    if h < 5:
        part = "凌晨"
    elif h < 11:
        part = "早上"
    elif h < 13:
        part = "中午"
    elif h < 18:
        part = "下午"
    else:
        part = "晚上"
    h12 = h % 12 or 12
    return f"{now.month}月{now.day}日 週{_WD[now.weekday()]} {part}{h12}:{now.minute:02d}"


def _dynamic_part(*, user_name, profile, memories, diary, followups, state_desc, rel_desc, activity: Activity,
                  today_events, now_local, plan, hints, in_guild, media_block="") -> str:
    parts = []
    if profile:
        parts.append(f"## 你對「{user_name}」的了解（自然地知道，不要說出來源）\n{profile}")
    dyn = [f"現在是{_time_label(now_local)}。"]
    label = activity.label or {"sleep": "在睡覺", "work": "在忙", "class": "在上課", "free": "有空"}.get(activity.name, "")
    if label:
        dyn.append(f"你現在{label}。" if not label.startswith("你") else label)
    if today_events:
        dyn.append("你今天的事：" + "；".join(today_events))
    if state_desc:
        dyn.append(state_desc)
    if rel_desc:
        dyn.append(rel_desc)
    if in_guild:
        dyn.append("你現在在群組頻道裡，旁邊還有別人，說話要考慮在場的人，不要提對方的私事。")
    parts.append("## 現在的情況\n" + "\n".join(dyn))
    if memories:
        parts.append("## 你想起的事（像本來就記得一樣自然帶過，別說你查了什麼）\n" + "\n".join(f"- {m}" for m in memories))
    if diary:
        parts.append("## 你最近的心情與經歷\n" + diary)
    if followups:
        parts.append("## 你想順口問問的事\n" + "\n".join(f"- {f}" for f in followups))
    plan_line = PLAN_LINES.get(plan, plan) if plan in PLAN_LIMITS else plan
    if media_block:
        parts.append(_media_rules() + "\n\n" + media_block)
    tail = [f"【本輪回覆長度】{plan_line}。"]
    tail += [f"【提醒】{h}" for h in hints]
    parts.append("\n".join(tail))
    return "\n\n".join(parts)


def build_chat_messages(*, cfg, char, user_name: str, profile: str, memories: list[str], diary: str,
                        followups: list[str], state_desc: str, rel_desc: str, activity: Activity,
                        today_events: list[str], now_local: datetime, plan: str, hints: list[str],
                        history: list[dict], batch_text: str, in_guild: bool, tool_enabled: bool,
                        media_block: str = "") -> list[dict]:
    system = _static_part(cfg, char, tool_enabled) + "\n\n" + _dynamic_part(
        user_name=user_name, profile=profile, memories=memories, diary=diary, followups=followups,
        state_desc=state_desc, rel_desc=rel_desc, activity=activity, today_events=today_events,
        now_local=now_local, plan=plan, hints=hints, in_guild=in_guild, media_block=media_block)
    msgs: list[dict] = [{"role": "system", "content": system}]
    for h in history:
        role = h.get("role", "user")
        content = h.get("content", "")
        if role == "assistant":
            msgs.append({"role": "assistant", "content": content})
        else:
            if in_guild or role == "other":
                content = f"{h.get('name') or '某人'}: {content}"
            msgs.append({"role": "user", "content": content})
    msgs.append({"role": "user", "content": batch_text})
    return msgs
