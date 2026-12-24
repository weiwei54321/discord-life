"""人生進程（lifepath）：讓角色的人生由 AI 慢慢往前推，並讓年紀、年級隨日期自然增長。

角色 yaml 的 `lifepath:` 區塊（皆選用）::

    lifepath:
      birthday: "05-17"            # 生日（MM-DD）
      birth_year: 2005             # 出生年：年紀 = 今天的日期動態算出來（identity 裡不再寫死歲數）
      birthday_feel: "很期待，會偷偷倒數"   # 生日前幾天的心情（依個性）
      school:                      # 選填：還在念書的角色。每年 9/1 自動升一個年級
        grades: [大一, 大二, 大三, 大四, 大五（延畢中）]
        grade: 大三                # as_of 那天的年級
        as_of: "2026-12-01"
      stage: "大學生，還不知道畢業後要做什麼"   # 現在的人生階段（不要寫年級，年級由程式算）
      directions: [...]            # 2–4 個可能的方向（給模型參考）
      forbid: [...]                # 這個角色額外的禁止事項（關鍵字，命中就整個不採用）

運作方式：
- 每 2–4 週（加抖動，config lifepath.interval_days）用低成本模型呼叫一次，請模型提出「下一小步」，輸出嚴格 JSON。
- 程式驗證：長度、禁止事項、一次只能一小步；大轉折（換階段、畢業、搬家…）要累積 ≥3 小步、跨越 ≥60 天，
  一年最多 config lifepath.max_major_per_year 次。不合格、呼叫失敗、預算不足、使用者危機中 → 什麼都不做。
- 結果存在 kv `lifepath:<角色>`（含歷史）；提示詞只注入一兩句（≤60 token），走 life.py 的生活描述管道。
- 年紀與年級只依 yaml 與日期計算，不呼叫模型；就算 lifepath.enabled: false 也照樣注入（避免 identity 沒有歲數）。

隨機性全部來自 `random.Random(f"lifepath:{seed}:{角色}:{第幾次}")`，同種子同結果。
"""
from __future__ import annotations

import json
import logging
import random
import re
from datetime import date as _date, datetime
from typing import Any, Optional

from .schedule import _raw, _tz

log = logging.getLogger(__name__)

KV_PREFIX = "lifepath:"
MAX_HISTORY = 60
MAX_PROMPT_TOKENS = 60
STEP_MAX, STAGE_MAX, WORRY_MAX = 22, 14, 18
DEFAULTS = {
    "enabled": True,
    "interval_days": [14, 28],     # 兩次推進之間的天數範圍
    "model": "",                   # 空 = 用 models.chat
    "max_major_per_year": 2,
    "major_min_steps": 3,
    "major_min_days": 60,
    "crisis_block_hours": 72,
    "retry_days": 7,               # 失敗／不合格後幾天再試
    "max_tokens": 220,
}

# 所有角色共用的禁止事項：死亡、重病、意外、消失、離開太遠、跟使用者要錢、不再聊天
GLOBAL_FORBID = re.compile(
    r"死|過世|去世|逝世|走了|自殺|輕生|自殘|癌|腫瘤|重病|絕症|病危|住院|加護|開刀|手術|車禍|意外|失蹤|"
    r"移民|出國|國外|海外|離開台灣|搬離台北|搬離(這棟|公寓|大樓|這裡)|(已經|正式|終於)搬(回|去|到)(新竹|台中|台南|高雄|嘉義|花蓮|宜蘭|老家|南部|中部|東部)|搬(回|去|到)(新竹|台中|台南|高雄|嘉義|花蓮|宜蘭|老家|南部|中部|東部)了|搬去(美國|日本|澳洲|加拿大|歐洲|國外)|打工度假|遠洋|"
    r"斷聯|不再聯絡|不聯絡|消失|不再上線|不上線|退出群組|刪(掉|除)?(帳號|好友|discord|line)|戒(手機|網路)|閉關|"
    r"借錢|借我|匯款|轉帳|贊助|斗內|抖內|donate|募資|集資|幫我付|給我錢|要錢|欠債|卡債|詐騙|"
    r"懷孕|離婚|入獄|坐牢|被捕|毒品|賭博",
    re.I)
# 看起來是大轉折的字（宣稱是小步卻寫了這些 → 擋掉）
MAJOR_KW = re.compile(
    r"畢業了|拿到學位|口試(過|通過)|正式畢業|搬家了|搬好了|搬過去了|搬進|搬回|已經搬|離職了|辭職了|正式離職|"
    r"到職|入職|報到了|第一天上班|開始上班|錄取了|簽約了|拿到offer|開幕了|正式開幕|退伍|入伍|開始當兵|"
    r"結婚|訂婚|收店|頂讓|關店")
_GRADE_WORD = re.compile(r"[大碩博][一二三四五六七]|高[一二三]|研[一二三]")
_CTRL = re.compile(r"[\x00-\x1f\x7f`<>{}\[\]#@*_|\\]")

SCHEMA = {
    "type": "object",
    "properties": {
        "step": {"type": "string"},
        "stage": {"type": "string"},
        "major": {"type": "boolean"},
        "left_school": {"type": "boolean"},
        "mood": {"type": "number"},
        "new_worry": {"type": "boolean"},
        "worry": {"type": "string"},
    },
    "required": ["step", "stage", "major", "left_school", "mood", "new_worry", "worry"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------- 設定
def settings(cfg) -> dict:
    out = dict(DEFAULTS)
    try:
        raw = _raw(cfg).get("lifepath") or {}
    except Exception:
        raw = {}
    if isinstance(raw, dict):
        out.update({k: v for k, v in raw.items() if v is not None})
    return out


def spec(char) -> dict:
    """角色 yaml 的 lifepath（整理過）；沒寫 → {}。"""
    lp = _raw(_raw(char).get("lifepath"))
    if not isinstance(lp, dict) or not lp:
        return {}
    out: dict[str, Any] = {
        "stage": _clean(lp.get("stage"), 40),
        "directions": [_clean(x, 60) for x in (lp.get("directions") or []) if _clean(x, 60)][:4],
        "forbid": [str(x).strip() for x in (lp.get("forbid") or []) if str(x).strip()],
        "birthday_feel": _clean(lp.get("birthday_feel"), 20),
        "birthday": None, "birth_year": None, "school": None,
    }
    try:
        m, d = (int(x) for x in str(lp.get("birthday") or "").split("-")[:2])
        if 1 <= m <= 12 and 1 <= d <= 31:
            out["birthday"] = (m, d)
    except (TypeError, ValueError):
        pass
    try:
        out["birth_year"] = int(lp.get("birth_year")) if lp.get("birth_year") is not None else None
    except (TypeError, ValueError):
        pass
    sc = _raw(lp.get("school"))
    grades = [str(g) for g in (sc.get("grades") or [])]
    if grades and str(sc.get("grade") or "") in grades:
        try:
            as_of = _date.fromisoformat(str(sc.get("as_of")))
            out["school"] = {"grades": grades, "base": grades.index(str(sc["grade"])), "as_of": as_of}
        except (TypeError, ValueError):
            pass
    return out


def _clean(v, n: int) -> str:
    s = _CTRL.sub("", str(v or "")).strip().strip("「」\"'。")
    return s[:n]


# ---------------------------------------------------------------------- 年紀 / 年級 / 生日
def local_date(char, now: float) -> _date:
    return datetime.fromtimestamp(now, _tz(char)).date()


def age_on(sp: dict, d: _date) -> Optional[int]:
    if not sp or not sp.get("birthday") or not sp.get("birth_year"):
        return None
    m, dd = sp["birthday"]
    return d.year - sp["birth_year"] - (1 if (d.month, d.day) < (m, dd) else 0)


def _bday_in(year: int, m: int, d: int) -> _date:
    try:
        return _date(year, m, d)
    except ValueError:            # 2/29 在平年 → 3/1
        return _date(year, 3, 1)


def days_to_birthday(sp: dict, d: _date) -> Optional[int]:
    if not sp or not sp.get("birthday"):
        return None
    m, dd = sp["birthday"]
    nxt = _bday_in(d.year, m, dd)
    if nxt < d:
        nxt = _bday_in(d.year + 1, m, dd)
    return (nxt - d).days


def grade_on(sp: dict, d: _date, left_school: bool = False) -> str:
    """學生的年級：as_of 之後每跨過一次 9/1 升一級（到最後一格就停在那，例如「大五（延畢中）」）。"""
    sc = (sp or {}).get("school")
    if not sc or left_school:
        return ""
    ups = sum(1 for y in range(sc["as_of"].year, d.year + 1) if sc["as_of"] < _date(y, 9, 1) <= d)
    return sc["grades"][min(sc["base"] + ups, len(sc["grades"]) - 1)]


def est_tokens(s: str) -> int:
    """保守估 token：中文與標點一字一 token，英數約四字一 token。"""
    cjk = sum(1 for c in s if ord(c) > 0x2E7F)
    return cjk + (len(s) - cjk + 3) // 4


def _when(now: float, at: float) -> str:
    days = (now - at) / 86400.0
    if days < 4:
        return "這幾天"
    if days < 14:
        return "上禮拜"
    return "前陣子"


def prompt_line(char, now: float, state: Optional[dict] = None, *, dynamic: bool = True) -> str:
    """注入生活描述的一兩句（≤60 token）。

    state=None 且 dynamic=True：人生進度還沒讀進來（剛重啟），只給年紀與生日，不給年級／階段，
    以免把已經畢業的人說成還在念書。dynamic=False（功能關閉）：照 yaml 給年級與階段。"""
    sp = spec(char)
    if not sp:
        return ""
    d = local_date(char, now)
    age = age_on(sp, d)
    known = state is not None or not dynamic
    st = state or {}
    grade = grade_on(sp, d, bool(st.get("left_school"))) if known else ""
    head = ""
    if age is not None:
        head = f"你今年{age}歲" + (f"，{grade}" if grade else "") + "。"
    elif grade:
        head = f"你現在{grade}。"
    parts: list[str] = []
    left = MAX_PROMPT_TOKENS - est_tokens(head)

    def add(*options: str) -> None:
        nonlocal left
        for o in options:
            if o and est_tokens(o) <= left:
                parts.append(o)
                left -= est_tokens(o)
                return

    dtb = days_to_birthday(sp, d)
    if dtb == 0:
        add("今天是你生日，別主動討祝福或禮物。", "今天是你生日。")
    if known:
        stage = st.get("stage") or sp.get("stage") or ""
        if stage:
            add(f"這是你現在的生活：{stage}。" if st.get("last_major_at") else f"近況：{stage}。")
        steps = st.get("steps") or []
        last = steps[-1] if steps else None
        if last and now - float(last.get("at", 0)) < 45 * 86400:
            w = _when(now, float(last["at"]))
            add(f"{w}{last['step']}，聊近況可自然提起。", f"{w}{last['step']}。")
        worry = st.get("worry") or ""
        if worry and now - float(st.get("worry_at") or 0) < 21 * 86400:
            add(f"心裡有點在意{worry}。")
    if dtb is not None and 0 < dtb <= 3:
        feel = sp.get("birthday_feel") or "不太在意"
        add(f"再{dtb}天生日，{feel}，不用主動提。", f"再{dtb}天生日。")
    return head + "".join(parts)


# ---------------------------------------------------------------------- 驗證
def major_gate(state: dict, now: float, st: dict) -> tuple[bool, str]:
    """大轉折門檻：上次大轉折之後累積 ≥ N 小步、第一小步到現在 ≥ M 天、一年內大轉折 < 上限。"""
    steps = state.get("steps") or []
    lm = state.get("last_major_at")
    smalls = [s for s in steps if not s.get("major") and (lm is None or float(s["at"]) > float(lm))]
    if len(smalls) < int(st["major_min_steps"]):
        return False, "steps"
    if now - float(smalls[0]["at"]) < float(st["major_min_days"]) * 86400.0:
        return False, "days"
    year = [s for s in steps if s.get("major") and now - float(s["at"]) < 365 * 86400.0]
    if len(year) >= int(st["max_major_per_year"]):
        return False, "year_cap"
    return True, ""


def can_leave_school(sp: dict, today: _date) -> bool:
    """畢業要合乎學年：最後一個正常年級（大四、碩二）的 6–8 月；延畢中的話寒暑假（1–2、6–8 月）。"""
    sc = (sp or {}).get("school")
    if not sc:
        return False
    gi, last = sc["grades"].index(grade_on(sp, today)), len(sc["grades"]) - 2
    months = (6, 7, 8) if gi == last else (1, 2, 6, 7, 8)
    return gi >= last and today.month in months


def validate(out: Any, sp: dict, state: dict, now: float, st: dict,
             today: Optional[_date] = None) -> tuple[Optional[dict], str]:
    """→（整理過的結果, ""）或（None, 不採用的原因）。today：角色當地日期（判斷年級夠不夠畢業）。"""
    if not isinstance(out, dict):
        return None, "not_dict"
    for k, typ in (("step", str), ("stage", str), ("worry", str)):
        if not isinstance(out.get(k, ""), typ):
            return None, f"type:{k}"
    for k in ("major", "left_school", "new_worry"):
        if not isinstance(out.get(k, False), bool):
            return None, f"type:{k}"
    if isinstance(out.get("mood", 0), bool) or not isinstance(out.get("mood", 0), (int, float)):
        return None, "type:mood"
    raw_step, raw_stage = str(out.get("step") or "").strip(), str(out.get("stage") or "").strip()
    raw_worry = str(out.get("worry") or "").strip() if out.get("new_worry") else ""
    if not (4 <= len(raw_step) <= STEP_MAX):
        return None, "len:step"
    if len(raw_stage) > STAGE_MAX or len(raw_worry) > WORRY_MAX:
        return None, "len"
    step, stage, worry = _clean(raw_step, STEP_MAX), _clean(raw_stage, STAGE_MAX), _clean(raw_worry, WORRY_MAX)
    if step != raw_step.strip("「」\"'。") or len(step) < 4:
        return None, "chars"
    blob = " ".join((step, stage, worry))
    if GLOBAL_FORBID.search(blob):
        return None, "forbid"
    if any(f in blob for f in sp.get("forbid") or []):
        return None, "forbid_char"
    if sp.get("school") and not state.get("left_school") and _GRADE_WORD.search(stage):
        return None, "grade_in_stage"           # 年級由程式算，階段裡寫年級會跟它打架
    cur = state.get("stage") or sp.get("stage") or ""
    stage = stage or cur
    left = bool(out.get("left_school")) and bool(sp.get("school")) and not state.get("left_school")
    major = bool(out.get("major")) or stage != cur or left
    if left and today is not None and not can_leave_school(sp, today):
        return None, "too_early"
    if major:
        ok, why = major_gate(state, now, st)
        if not ok:
            return None, f"major_gate:{why}"
    elif MAJOR_KW.search(step):
        return None, "too_big"                  # 說是小步，內容卻是大轉折
    if any(s.get("step") == step for s in (state.get("steps") or [])[-6:]):
        return None, "repeat"
    mood = max(-0.3, min(0.3, float(out.get("mood") or 0.0)))
    return {"step": step, "stage": stage, "major": major, "left_school": left, "mood": round(mood, 3),
            "worry": worry}, ""


# ---------------------------------------------------------------------- 管理器
class LifePath:
    def __init__(self, db, llm, clock, cfg, *, seed=None, state_engine=None, arcs=None, sched=None):
        self.db, self.llm, self.clock, self.cfg = db, llm, clock, cfg
        self.seed = seed
        self.state_engine, self.arcs, self.sched = state_engine, arcs, sched
        self._cache: dict[str, dict] = {}

    @property
    def st(self) -> dict:
        return settings(self.cfg)

    # ---- 讀寫 ----
    def cached(self, cid: str) -> Optional[dict]:
        return self._cache.get(cid)

    async def load(self, char) -> dict:
        cid = _raw(char)["id"]
        if cid in self._cache:
            return self._cache[cid]
        row = await self.db.fetchone("SELECT value FROM kv WHERE key=?", (KV_PREFIX + cid,))
        state = None
        if row:
            try:
                state = json.loads(row["value"])
            except (TypeError, ValueError):
                state = None
        if not isinstance(state, dict):
            sp = spec(char)
            now = self.clock.now()
            state = {"stage": sp.get("stage", ""), "left_school": False, "steps": [], "calls": 0,
                     "last_major_at": None, "worry": "", "worry_at": 0.0, "created_at": now,
                     "next_at": now + self._interval(cid, 0)}
            await self._save(cid, state)
        self._cache[cid] = state
        return state

    async def _save(self, cid: str, state: dict) -> None:
        state["steps"] = (state.get("steps") or [])[-MAX_HISTORY:]
        await self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES (?,?)",
                              (KV_PREFIX + cid, json.dumps(state, ensure_ascii=False)))
        self._cache[cid] = state

    def _rng(self, cid: str, n: int) -> random.Random:
        return random.Random(f"lifepath:{self.seed}:{cid}:{n}")

    def _interval(self, cid: str, n: int) -> float:
        lo, hi = (list(self.st["interval_days"]) + [28])[:2]
        lo, hi = float(lo), max(float(lo), float(hi))
        return (lo + self._rng(cid, n).random() * (hi - lo)) * 86400.0

    async def _crisis_recent(self) -> bool:
        """任何使用者最近在危機中（pipeline 記下的 arc_crisis／slipcrisis）→ 不推進任何人的人生。"""
        try:
            rows = await self.db.fetchall(
                "SELECT value FROM kv WHERE key LIKE 'arc_crisis:%' OR key LIKE 'slipcrisis:%'")
        except Exception:
            return True               # 讀不到就保守當作有危機
        win = float(self.st["crisis_block_hours"]) * 3600.0
        now = self.clock.now()
        for r in rows:
            try:
                if now - float(r["value"]) < win:
                    return True
            except (TypeError, ValueError):
                continue
        return False

    # ---- 主要 API ----
    async def tick(self, char, *, paused: bool = False) -> str:
        """到期就推進一小步。回傳結果代碼（給測試與 log）：not_due / advanced / skip:* / reject:*。"""
        st = self.st
        if not st.get("enabled", True) or not spec(char):
            return "disabled"
        cid = _raw(char)["id"]
        state = await self.load(char)
        now = self.clock.now()
        if now < float(state.get("next_at") or 0):
            return "not_due"
        if paused:
            return "skip:paused"
        if await self._crisis_recent():
            state["next_at"] = now + 2 * 86400.0
            await self._save(cid, state)
            return "skip:crisis"
        n = int(state.get("calls") or 0)
        retry = now + float(st["retry_days"]) * 86400.0
        try:
            from companion.llm import BudgetExceeded
        except Exception:      # pragma: no cover
            BudgetExceeded = ()  # type: ignore
        try:
            out = await self._ask(char, state, now)
        except BudgetExceeded:
            state["next_at"] = now + 86400.0        # 預算不足：沒花錢，明天再看
            await self._save(cid, state)
            return "skip:budget"
        except Exception:
            log.info("lifepath %s：呼叫失敗，%d 天後再試", cid, st["retry_days"], exc_info=True)
            state["calls"], state["next_at"] = n + 1, retry
            await self._save(cid, state)
            return "skip:llm_error"
        state["calls"] = n + 1
        res, why = validate(out, spec(char), state, now, st, local_date(char, now))
        if res is None:
            log.info("lifepath %s：結果不採用（%s）", cid, why)
            state["next_at"] = retry
            state["last_reject"] = why
            await self._save(cid, state)
            return f"reject:{why}"
        entry = {"at": now, **res}
        state.setdefault("steps", []).append(entry)
        state["stage"] = res["stage"]
        if res["left_school"]:
            state["left_school"] = True
        if res["major"]:
            state["last_major_at"] = now
        if res["worry"]:
            state["worry"], state["worry_at"] = res["worry"], now
        state["next_at"] = now + self._interval(cid, n + 1)
        await self._save(cid, state)
        if res["mood"] and self.state_engine is not None:
            try:
                v = 1.0 if res["mood"] > 0 else -1.0
                await self.state_engine.apply_impact(char, v, min(1.0, abs(res["mood"]) / 0.3) * 0.4)
            except Exception:
                log.debug("lifepath mood impact failed", exc_info=True)
        log.info("lifepath %s：%s%s", cid, "【大轉折】" if res["major"] else "", res["step"])
        return "advanced"

    async def _context(self, char, now: float) -> str:
        bits = []
        if self.arcs is not None:
            try:
                for a in (await self.arcs.recent(char, now, days=30))[:3]:
                    bits.append(f"劇情：{a['text']}（{a['last_phase_text']}）")
            except Exception:
                pass
        if self.sched is not None:
            try:
                bits += [f"事件：{e}" for e in (await self.sched.today_events(char))[:3]]
            except Exception:
                pass
        return "\n".join(bits) or "（沒有特別的）"

    def build_messages(self, char, state: dict, now: float, recent: str) -> list[dict]:
        sp = spec(char)
        d = local_date(char, now)
        st = self.st
        age = age_on(sp, d)
        grade = grade_on(sp, d, bool(state.get("left_school")))
        ok, why = major_gate(state, now, st)
        steps = state.get("steps") or []
        hist = "\n".join(f"- {datetime.fromtimestamp(s['at'], _tz(char)).date()} "
                         f"{'【大轉折】' if s.get('major') else ''}{s['step']}" for s in steps[-6:]) or "（還沒有）"
        name = str(_raw(char).get("name") or "")
        ident = str(_raw(char).get("identity") or "")[:500]
        forbid = "、".join(sp.get("forbid") or []) or "（無）"
        sys = (
            "你是寫實的人生編劇，幫一個長期陪伴型聊天角色把人生往前推「一小步」。只輸出 JSON。\n"
            "規則：\n- 只推一小步，像真人兩三週會有的進展（投一份履歷、跟家人提一次、定了口試日期、去看一間房）。\n"
            f"- step：{STEP_MAX} 字內、第三人稱省略主詞、已經發生的事，例如「投了第一份實習履歷」。\n"
            f"- stage：現在的人生階段，{STAGE_MAX} 字內；沒換階段就原樣照抄。學生不要寫年級（程式會算）。\n"
            "- major：只有真的換階段（真的畢業、真的搬家、真的換工作）才 true，並同時改 stage。\n"
            "- left_school：真的畢業或離開學校才 true（同時 major 也要 true）。\n"
            "- mood：這一步對心情的影響，-0.3～0.3。\n"
            f"- new_worry／worry：要不要因此多一件小心事（worry {WORRY_MAX} 字內，例如「面試會不會上」）；不要就 false 和空字串。\n"
            "- 絕對不可以：死亡、重病、受傷住院、意外、搬到國外或離開台北太遠、跟任何人斷聯或不再上網聊天、"
            "跟使用者要錢或借錢、違法的事。角色要一直待在現在的生活圈、繼續跟朋友聊天。\n"
            "- 不可以真的搬離現在住的這棟樓或台北（鄰居之間每天有交集）：可以考慮、猶豫、看房，最後不搬或折衷成遠端、常回老家。\n"
            f"- 這個角色額外不可以：{forbid}"
        )
        user = (
            f"角色：{name}\n設定：{ident}\n"
            f"今天：{d.isoformat()}；年紀：{age if age is not None else '未知'}歲"
            + (f"；年級：{grade}（每年 9 月升一級）" if grade else "") + "\n"
            f"現在的人生階段：{state.get('stage') or sp.get('stage')}\n"
            f"可能的方向：{'；'.join(sp.get('directions') or []) or '（自由發揮，但要寫實）'}\n"
            f"最近的人生步驟：\n{hist}\n最近的生活：\n{recent}\n"
            + ((("這次可以畢業（left_school 可以 true）。" if can_leave_school(sp, d)
                  else "這次還不能畢業：left_school 必須 false。") + "\n")
               if sp.get("school") and not state.get("left_school") else "")
            + ("這次「可以」發生大轉折，但只有時機真的成熟、合乎年紀與學年才做；不然照樣推一小步。"
               if ok else "這次「不可以」發生大轉折：major 必須 false、stage 照抄，只推一小步。")
        )
        return [{"role": "system", "content": sys}, {"role": "user", "content": user}]

    async def _ask(self, char, state: dict, now: float) -> dict:
        msgs = self.build_messages(char, state, now, await self._context(char, now))
        st = self.st
        params = {"max_tokens": int(st["max_tokens"]), "temperature": 0.8}
        cid = _raw(char)["id"]
        model = str(st.get("model") or "")
        reasoning = None
        try:
            reasoning = dict(_raw(_raw(self.cfg).get("reasoning")).get("utility") or {}) or None
        except Exception:
            pass
        if model:
            from companion.llm import _extract_json
            res = await self.llm.chat(msgs, purpose="lifepath", character_id=cid, params=params,
                                      reasoning=reasoning, model=model)
            return _extract_json(res.text)
        return await self.llm.chat_json(msgs, SCHEMA, purpose="lifepath", character_id=cid,
                                        params=params, reasoning=reasoning)


def manager(ctx) -> Optional[LifePath]:
    """取得（第一次就建立）ctx 上的 LifePath。"""
    lp = getattr(ctx, "lifepath", None)
    if lp is None:
        lp = LifePath(ctx.db, ctx.llm, ctx.clock, ctx.cfg, seed=getattr(ctx, "seed", None),
                      state_engine=getattr(ctx, "state", None), arcs=getattr(ctx, "arcs", None),
                      sched=getattr(ctx, "sched", None))
        try:
            ctx.lifepath = lp
        except Exception:
            return lp
    return lp


async def tick(ctx, char) -> str:
    """runtime 的呼叫點：讀進人生進度（給提示詞用），到期就推進一小步。任何錯誤都吞掉。"""
    try:
        if not spec(char) or not settings(getattr(ctx, "cfg", None)).get("enabled", True):
            return "disabled"
        lp = manager(ctx)
        await lp.load(char)
        return await lp.tick(char, paused=bool(getattr(ctx, "paused", False)))
    except Exception:
        log.exception("lifepath tick failed (%s)", _raw(char).get("id"))
        return "error"


def line_for(ctx, char) -> str:
    """life.py 用：這個角色現在要注入的一兩句（同步，讀快取）。"""
    try:
        now = ctx.clock.now()
        enabled = bool(settings(ctx.cfg).get("enabled", True))
        lp = getattr(ctx, "lifepath", None)
        state = lp.cached(_raw(char)["id"]) if (lp is not None and enabled) else None
        return prompt_line(char, now, state, dynamic=enabled)
    except Exception:
        log.debug("lifepath line failed", exc_info=True)
        return ""
