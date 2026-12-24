"""/debug about：收集一個角色（對某位使用者）的所有數值與預估，產生文字報告與 PNG 圖表。

只讀資料，不改任何狀態（除了 ctx.state.get / current_activity 本來就會做的惰性推進）。
預估值的前提：之後沒有新訊息（想念、好感維持現值），數值依 OU 均值回歸到基準線（不含隨機擾動）。
"""
from __future__ import annotations

import io
import math
import random
import statistics
from datetime import datetime, timedelta
from typing import Any

from companion.types import Activity, Appraisal, CharacterState

STEP_MIN = 30          # 預估時間軸的間隔
HOURS = 24
SAMPLES = 40           # 每個時間點模擬幾次回覆時機


def _raw(o: Any) -> dict:
    if o is None:
        return {}
    r = getattr(o, "raw", None)
    return r() if callable(r) else (o if isinstance(o, dict) else {})


def _sub(o, key, default=None):
    try:
        v = o.get(key, default) if o is not None else default
    except Exception:
        return default
    return default if v is None else v


def _active_events(ctx, char, now: float) -> list[dict]:
    fn = getattr(ctx.sched, "active_events", None)
    if fn is None:
        return []
    try:
        return list(fn(char, now) or [])
    except Exception:
        return []


# ----------------------------------------------------------------------------- 收集
async def collect(ctx, char, user_id: int) -> dict:
    from companion.behavior import decide
    from companion.behavior.proactive import hazard_probability
    from companion.state import schedule as sch
    from companion.state import engine as eng_mod
    from companion.state.engine import StateEngine

    cfg, clock = ctx.cfg, ctx.clock
    cid = _raw(char)["id"]
    now = clock.now()
    st = await ctx.state.get(char)
    rel = await ctx.rel.get(cid, user_id)
    act = await ctx.sched.current_activity(char)
    tension_eng = getattr(ctx, "tension", None)
    if tension_eng is not None:
        try:
            rel.tension = await tension_eng.current(char, user_id)
        except Exception:
            pass

    us = await ctx.db.fetchone("SELECT * FROM user_settings WHERE user_id=?", (user_id,)) or {}
    b = _sub(cfg, "behavior")
    default_quiet = list(_sub(b, "quiet_hours_default", ["01:00", "08:00"]))
    quiet = (us.get("quiet_start") or default_quiet[0], us.get("quiet_end") or default_quiet[1])
    char_tz = sch._tz(char)
    user_tz_name = us.get("timezone") or _sub(b, "timezone", "Asia/Taipei")

    # ---- 生活：今日事件與劇情弧 ----
    try:
        events = await ctx.sched.today_events(char)
    except Exception:
        events = []
    wx = getattr(ctx, "weather", None)
    weather = wx.describe(now) if wx is not None else ""
    secrets = None
    try:
        items = await ctx.pipeline.secret_progress(char, user_id, rel)
        if items:
            secrets = (sum(1 for s in items if s["told_at"]), len(items))
    except Exception:
        pass
    arc = None
    arcs = getattr(ctx, "arcs", None)
    if arcs is not None:
        try:
            arc = await arcs.current_arc(char)
        except Exception:
            arc = None

    # ---- 時間軸預估（未來 24h）----
    today = datetime.fromtimestamp(now, char_tz).date()
    plans = {}
    for off in (-1, 0, 1, 2):
        ds = (today + timedelta(days=off)).isoformat()
        plans[ds] = await ctx.sched.plan_for(char, ds)
    theta, _sigma = StateEngine._params(char)
    tick_min = float(_sub(b, "proactive_tick_min", 5))
    lam = float(_sub(b, "proactive_lambda_per_hour", 0.4))
    tmult_fn = getattr(getattr(ctx, "pipeline", None), "_tension_mult", None)
    try:
        tmult = float(tmult_fn(rel)) if tmult_fn else 1.0
    except Exception:
        tmult = 1.0
    try:
        from zoneinfo import ZoneInfo
        user_tz = ZoneInfo(user_tz_name)
    except Exception:
        user_tz = char_tz

    rng = random.Random(12345)
    appr = Appraisal(reply_need="normal")
    timeline = []
    x = [st.mood, st.energy, st.social]
    # v7 細部狀態：用引擎的基準線（含作息/吃飯/事件）做確定性鬆弛
    extra_fn = getattr(ctx.state, "extra_baseline", None)
    last_int = None
    li = getattr(ctx.state, "last_interaction", None)
    if li is not None:
        try:
            last_int = await li(cid)
        except Exception:
            last_int = None
    xe = eng_mod.extra_of(st)
    steps = int(HOURS * 60 / STEP_MIN)
    for i in range(steps + 1):
        t = now + i * STEP_MIN * 60
        a_t = act if i == 0 else ctx.sched._resolve(char, t, plans)
        if i > 0:
            mu = ctx.sched.baseline(char, t)
            dt = STEP_MIN / 60.0
            for k in range(3):
                th = theta * (4.0 if (k == 1 and a_t.name == "sleep") else 1.0)
                x[k] = mu[k] + (x[k] - mu[k]) * math.exp(-th * dt)
            if extra_fn is not None:
                try:
                    mu_e = extra_fn(char, t - STEP_MIN * 30, last_int)   # 區間中點的基準線
                    xe = {k: eng_mod.relax(xe[k], mu_e[k], k, dt) for k in eng_mod.EXTRA_DIMS}
                except Exception:
                    extra_fn = None
        s_t = CharacterState(cid, x[0], x[1], x[2], t, a_t.name, **xe)
        local_c = datetime.fromtimestamp(t, char_tz)
        local_u = datetime.fromtimestamp(t, user_tz)
        lh_c = local_c.hour + local_c.minute / 60.0
        lh_u = local_u.hour + local_u.minute / 60.0
        # 回覆時機（新開的對話；連續對話中一律馬上回）
        delays, late = [], 0
        for _ in range(SAMPLES):
            tm = decide.plan_reply_timing(a_t, s_t, rel, appr, rng, cfg, {"char": char, "local_hour": lh_c})
            if tm.mode == "sleep" or tm.delay_s is None:
                continue
            delays.append(float(tm.delay_s))
            if tm.mode in ("late", "very_late"):
                late += 1
        asleep = not delays
        med = statistics.median(delays) / 60.0 if delays else None
        # 主動私訊
        score = decide.proactive_score(s_t, rel, a_t, lh_u, quiet, cfg)
        p_tick = hazard_probability(score, lam * tmult, tick_min) if score > 0 else 0.0
        timeline.append({
            "t": t, "hour": lh_c, "label": local_c.strftime("%H:%M"), "activity": a_t.name,
            "act_label": a_t.label, "mood": x[0], "energy": x[1], "social": x[2], **xe,
            "reply_median_min": med, "asleep": asleep, "p_late": late / SAMPLES if delays else None,
            "p_tick": p_tick, "p_hour": 1.0 - (1.0 - p_tick) ** (60.0 / tick_min),
        })
    max_day = int(_sub(b, "proactive_max_per_day", 3))
    exp_proactive = sum(1.0 - (1.0 - r["p_tick"]) ** (STEP_MIN / tick_min) for r in timeline[:-1])

    # ---- 插話機率（現在、冷卻已過）----
    interests = _raw(char).get("interests") or []
    if isinstance(interests, dict):
        interests = list(interests.keys())
    chime_plain = decide.chime_in_probability(char, st, rel, "", 1e9, cfg)
    chime_hit = decide.chime_in_probability(char, st, rel, str(interests[0]) if interests else "", 1e9, cfg)

    # ---- 主動私訊前提 ----
    dm_known = bool(await ctx.db.fetchone(
        "SELECT 1 AS x FROM relationships WHERE character_id=? AND user_id=? AND dm_channel_id IS NOT NULL",
        (cid, user_id)))
    allowed_dm = ctx.access.user_allowed(user_id)
    proactive_on = bool(us.get("proactive_on", 1)) if us else True
    day_start = datetime.fromtimestamp(now, user_tz).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    sent_today = await ctx.db.fetchone(
        "SELECT COUNT(*) AS n FROM decision_log WHERE character_id=? AND user_id=? AND ts>=? "
        "AND decision LIKE 'proactive_sent%'", (cid, user_id, day_start))
    sent_today = int((sent_today or {}).get("n") or 0)

    # ---- 花費 ----
    cost_tz = _sub(b, "timezone", "Asia/Taipei")
    local_now = clock.local(cost_tz)
    midnight = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
    days = []
    for k in range(13, -1, -1):
        d0 = (midnight - timedelta(days=k)).timestamp()
        d1 = (midnight - timedelta(days=k - 1)).timestamp()
        r = await ctx.db.fetchone("SELECT COALESCE(SUM(cost),0) AS c, COUNT(*) AS n FROM usage_log WHERE ts>=? AND ts<?",
                                  (d0, d1))
        days.append({"label": (midnight - timedelta(days=k)).strftime("%m-%d"), "cost": float(r["c"] or 0),
                     "calls": int(r["n"] or 0)})
    by_purpose = await ctx.db.fetchall(
        "SELECT purpose, COUNT(*) AS n, COALESCE(SUM(cost),0) AS c FROM usage_log WHERE ts>=? "
        "GROUP BY purpose ORDER BY c DESC", (midnight.timestamp(),))
    past = [d["cost"] for d in days[:-1] if d["calls"] > 0][-7:]
    avg7 = sum(past) / len(past) if past else days[-1]["cost"]
    budget = float(_sub(_sub(cfg, "budget"), "daily_budget_usd", 0.5))
    soft = float(_sub(_sub(cfg, "budget"), "soft_ratio", 0.8))

    # ---- 記憶與紀錄 ----
    async def _n(sql, params):
        r = await ctx.db.fetchone(sql, params)
        return int((r or {}).get("n") or 0)
    mem_active = await _n("SELECT COUNT(*) AS n FROM memories WHERE character_id=? AND subject_user_id=? "
                          "AND superseded_by IS NULL", (cid, user_id))
    mem_old = await _n("SELECT COUNT(*) AS n FROM memories WHERE character_id=? AND subject_user_id=? "
                       "AND superseded_by IS NOT NULL", (cid, user_id))
    followups = await _n("SELECT COUNT(*) AS n FROM memories WHERE character_id=? AND subject_user_id=? "
                         "AND due_at IS NOT NULL AND followup_done=0 AND superseded_by IS NULL", (cid, user_id))
    pending_late = await _n("SELECT COUNT(*) AS n FROM scheduled_actions WHERE character_id=? AND user_id=? "
                            "AND status='pending' AND kind<>'reminder'", (cid, user_id))
    reminders = await _n("SELECT COUNT(*) AS n FROM scheduled_actions WHERE character_id=? AND user_id=? "
                         "AND status='pending' AND kind='reminder'", (cid, user_id))
    unextracted = await _n("SELECT COUNT(*) AS n FROM messages WHERE character_id=? AND author_id=? "
                           "AND role='user' AND extracted=0", (cid, user_id))

    return {
        "_tz": char_tz,
        "char_id": cid, "char_name": _raw(char).get("name", cid), "user_id": user_id, "now": now,
        "state": {"mood": st.mood, "energy": st.energy, "social": st.social, **eng_mod.extra_of(st)},
        "active_events": _active_events(ctx, char, now),
        "notable": [t for _k, t in eng_mod.notable_states(st)],
        "activity": {"name": act.name, "label": act.label, "presence": act.presence,
                     "until": act.until, "availability": act.availability},
        "rel": {"affection": rel.affection, "trust": rel.trust, "familiarity": rel.familiarity,
                "longing": rel.longing, "tension": float(getattr(rel, "tension", 0.0) or 0.0),
                "stage": rel.stage, "msg_count": rel.msg_count, "last": rel.last_interaction_at},
        "weather": weather, "secrets": secrets, "events": events, "arc": arc, "quiet": quiet, "user_tz": user_tz_name,
        "timeline": timeline,
        "chime": {"plain": chime_plain, "interest": chime_hit, "interest_word": interests[0] if interests else ""},
        "proactive": {"expected_24h": min(exp_proactive, float(max_day)), "raw_expected": exp_proactive,
                      "max_day": max_day, "sent_today": sent_today, "dm_known": dm_known,
                      "allowed": allowed_dm, "on": proactive_on, "now_p_hour": timeline[0]["p_hour"]},
        "cost": {"days": days, "today": days[-1]["cost"], "avg7": avg7, "month_est": avg7 * 30,
                 "budget": budget, "soft": soft, "by_purpose": by_purpose},
        "memory": {"active": mem_active, "superseded": mem_old, "followups": followups,
                   "pending_late": pending_late, "unextracted": unextracted, "reminders": reminders},
    }


# ----------------------------------------------------------------------------- 文字
STATE_GROUPS = (
    ("身體", (("hunger", "餓"), ("sleepiness", "睏"), ("sickness", "不舒服"), ("soreness", "痠痛"),
              ("chilly", "冷"), ("sweaty", "熱"))),
    ("情緒", (("stress", "壓力"), ("anxiety", "焦慮"), ("irritability", "煩躁"), ("excitement", "興奮"),
              ("loneliness", "寂寞"), ("touched", "感動"), ("proud", "得意"), ("shy", "害羞"),
              ("insecure", "不安"))),
    ("其他", (("boredom", "無聊"), ("focus", "專注"), ("relaxed", "放鬆"), ("playful", "調皮"), ("curious", "好奇"))),
)


def _bar(v: float, lo: float = 0.0, hi: float = 1.0, n: int = 10) -> str:
    f = 0.0 if hi == lo else max(0.0, min(1.0, (v - lo) / (hi - lo)))
    k = round(f * n)
    return "█" * k + "░" * (n - k)


def _pct(p: float) -> str:
    return f"{p * 100:.1f}%" if p < 0.1 else f"{p * 100:.0f}%"


def render_text(d: dict) -> str:
    s, a, r = d["state"], d["activity"], d["rel"]
    tl = d["timeline"]
    awake = [x for x in tl if not x["asleep"] and x["reply_median_min"] is not None]
    now_reply = tl[0]
    lines = [
        f"**{d['char_name']}**（{d['char_id']}）× <@{d['user_id']}>　<t:{int(d['now'])}:f>",
        "",
        "**角色狀態**",
        f"`心情 {_bar(s['mood'], -1, 1)} {s['mood']:+.2f}`",
        f"`精力 {_bar(s['energy'])} {s['energy']:.2f}`",
        f"`社交 {_bar(s['social'])} {s['social']:.2f}`",
    ]
    for group, dims in STATE_GROUPS:
        items = [(k, zh) for k, zh in dims if k in s]
        if items:
            lines.append(f"{group}：" + "　".join(f"`{zh} {_bar(s[k], n=5)} {s[k]:.2f}`" for k, zh in items))
    if d.get("notable"):
        lines.append("提示詞會提到：" + "、".join(d["notable"]))
    lines += [
        f"正在：{a['label'] or a['name']}（{a['name']}，可回覆程度 {a['availability']:.2f}，狀態 {a['presence']}）"
        f"，到 <t:{int(a['until'])}:t>",
    ]
    if d.get("weather"):
        lines.append("天氣：" + d["weather"])
    if d["events"]:
        lines.append("今天：" + "；".join(d["events"])[:300])
    act_ev = [e for e in d.get("active_events") or [] if e.get("text")]
    if act_ev:
        lines.append("進行中的事件：" + "；".join(
            e["text"] + (f"（{e['status']}）" if e.get("status") else "") for e in act_ev)[:300])
    if d["arc"]:
        arc = d["arc"]
        lines.append(f"劇情弧：{arc.get('text', '')}／{arc.get('phase_text', '')}"
                     f"（第 {arc.get('day_index', 0) + 1}/{arc.get('total_days', '?')} 天）")
    lines += [
        "",
        "**你們的關係**",
        f"`好感 {_bar(r['affection'], 0, 100)} {r['affection']:.1f}`",
        f"`信任 {_bar(r['trust'], 0, 100)} {r['trust']:.1f}`",
        f"`熟悉 {_bar(r['familiarity'], 0, 100)} {r['familiarity']:.1f}`",
        f"`想念 {_bar(r['longing'])} {r['longing']:.2f}`",
        f"`張力 {_bar(r['tension'])} {r['tension']:.2f}`",
        f"階段 {r['stage']}，共 {r['msg_count']} 則"
        + (f"，上次互動 <t:{int(r['last'])}:R>" if r["last"] else "")
        + (f"，心事說了 {d['secrets'][0]}/{d['secrets'][1]} 段" if d.get("secrets") else ""),
        "",
        "**預估**（假設之後沒有新訊息、不含隨機擾動）",
    ]
    if now_reply["asleep"]:
        lines.append("現在傳訊息：在睡覺，醒來才回")
    else:
        lines.append(f"現在傳訊息（新話題）：通常 {_fmt_min(now_reply['reply_median_min'])}後回（中位數），"
                     f"晚回機率 {_pct(now_reply['p_late'] or 0)}（正在聊的話一律馬上回）")
    if awake:
        fast = min(awake, key=lambda x: x["reply_median_min"])
        lines.append(f"未來 24 小時回最快的時段：約 {fast['label']}（通常 {_fmt_min(fast['reply_median_min'])}後回）")
    peaks = [f"最{zh}約 {max(tl, key=lambda x: x.get(k, 0.0))['label']}"
             for k, zh in (("hunger", "餓"), ("sleepiness", "睏")) if any(k in x for x in tl)]
    if peaks:
        lines.append("未來 24 小時" + "、".join(peaks))
    sleep_slots = [x["label"] for x in tl if x["asleep"]]
    if sleep_slots:
        lines.append(f"預計睡覺：{sleep_slots[0]} 起（共約 {len(sleep_slots) * STEP_MIN / 60:.1f} 小時落在未來 24h）")
    p = d["proactive"]
    blockers = [n for ok, n in ((p["allowed"], "不在使用者白名單（身分組不算）"), (p["on"], "已用 /settings 關閉"),
                                (p["dm_known"], "還沒私訊過它")) if not ok]
    if blockers:
        lines.append("主動私訊：不會發（" + "、".join(blockers) + "）")
    else:
        lines.append(f"主動私訊：現在這小時 {_pct(p['now_p_hour'])}；未來 24h 預估 {p['expected_24h']:.1f} 則"
                     f"（上限 {p['max_day']}/天，今天已發 {p['sent_today']}）")
    c = d["chime"]
    lines.append(f"伺服器插話（每則、冷卻已過、過第二關前）：一般話題 {_pct(c['plain'])}"
                 + (f"，提到「{c['interest_word']}」{_pct(c['interest'])}" if c["interest_word"] else ""))
    m, co = d["memory"], d["cost"]
    lines += [
        "",
        f"**記憶**　有效 {m['active']} 筆、已被更新 {m['superseded']} 筆、待追問 {m['followups']}、"
        f"待整理訊息 {m['unextracted']}、排程中的晚回 {m['pending_late']}、記著的提醒 {m.get('reminders', 0)}",
        f"**花費**　今天 ${co['today']:.4f} / 預算 ${co['budget']:.2f}（{_pct(co['today'] / co['budget']) if co['budget'] else '-'}，"
        f"{_pct(co['soft'])} 時停插話與主動）；近 7 天平均 ${co['avg7']:.4f}/天 → 一個月約 ${co['month_est']:.2f}",
    ]
    if co["by_purpose"]:
        lines.append("今天：" + "、".join(f"{r['purpose']} ${float(r['c']):.4f}×{r['n']}" for r in co["by_purpose"][:6]))
    return "\n".join(lines)


def _fmt_min(m: float | None) -> str:
    if m is None:
        return "-"
    if m < 1:
        return f"{m * 60:.0f} 秒"
    if m < 90:
        return f"{m:.0f} 分鐘"
    return f"{m / 60:.1f} 小時"


# ----------------------------------------------------------------------------- 圖表
# 參考配色（dataviz 預設，暗色版；Discord 暗色背景）
SURFACE = "#191919"
TEXT = "#efefef"
TEXT2 = "#9c9c9c"
GRID = "#383838"
S1, S2, S3 = "#338ced", "#e76624", "#00a888"    # 分類色 1~3（三條線全對比驗證過）
ACT_FILL = {"sleep": "#2a2a2a", "work": "#3a3a3a", "class": "#3a3a3a", "free": None}


def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:          # Pillow < 10.1
        return ImageFont.load_default()


def render_chart(d: dict) -> bytes:
    from PIL import Image, ImageDraw

    W, PAD_L, PAD_R = 1000, 64, 90
    panels = [("state", 250), ("detail", 200), ("reply", 170), ("proactive", 150), ("cost", 170)]
    ph = dict(panels)
    GAP = 34
    H = 30 + sum(h + 30 + GAP for _, h in panels)
    img = Image.new("RGB", (W, H), SURFACE)
    dr = ImageDraw.Draw(img)
    f_title, f_lab, f_small = _font(17), _font(13), _font(12)
    tl = d["timeline"]
    n = len(tl)
    pw = W - PAD_L - PAD_R

    def xi(i, count=n):
        return PAD_L + pw * i / max(1, count - 1)

    def frame(y0, h, title, yticks):
        dr.text((PAD_L, y0), title, fill=TEXT, font=f_title)
        top = y0 + 30
        for val, lab in yticks:
            yy = top + h - h * val
            dr.line([(PAD_L, yy), (PAD_L + pw, yy)], fill=GRID, width=1)
            dr.text((PAD_L - 8, yy), lab, fill=TEXT2, font=f_small, anchor="rm")
        return top

    t0, t1 = tl[0]["t"], tl[-1]["t"]
    tz = d.get("_tz")

    def time_axis(top, h):
        # 每 3 小時整點一個刻度（角色當地時間），位置依實際時間換算
        first = datetime.fromtimestamp(t0, tz).replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        while first.hour % 3:
            first += timedelta(hours=1)
        tt = first
        while tt.timestamp() <= t1:
            xx = PAD_L + pw * (tt.timestamp() - t0) / (t1 - t0)
            dr.line([(xx, top + h), (xx, top + h + 4)], fill=TEXT2, width=1)
            dr.text((xx, top + h + 6), tt.strftime("%H:%M"), fill=TEXT2, font=f_small, anchor="mt")
            tt += timedelta(hours=3)

    def empty_note(top, h, msg):
        dr.text((PAD_L + pw / 2, top + h / 2), msg, fill=TEXT2, font=f_lab, anchor="mm")

    def act_bands(top, h, label=False):
        i = 0
        while i < n:
            j = i
            while j + 1 < n and tl[j + 1]["activity"] == tl[i]["activity"]:
                j += 1
            fill = ACT_FILL.get(tl[i]["activity"])
            x0, x1 = xi(i), xi(min(j + 1, n - 1))
            if fill:
                dr.rectangle([x0, top, x1, top + h], fill=fill)
            if label and x1 - x0 > 46:
                dr.text(((x0 + x1) / 2, top + 4), tl[i]["activity"], fill=TEXT2, font=f_small, anchor="mt")
            i = j + 1

    def lines_panel(y0, h, title, series):
        top = frame(y0, h, title, [(0, "0"), (0.5, "0.5"), (1, "1")])
        act_bands(top, h, label=True)
        for v in (0, 0.5, 1):
            yy = top + h - h * v
            dr.line([(PAD_L, yy), (PAD_L + pw, yy)], fill=GRID, width=1)
        ends = []
        for name, col, fn in series:
            pts = [(xi(i), top + h - h * max(0.0, min(1.0, fn(r)))) for i, r in enumerate(tl)]
            dr.line(pts, fill=col, width=2, joint="curve")
            x0, y0_ = pts[0]
            dr.ellipse([x0 - 5, y0_ - 5, x0 + 5, y0_ + 5], fill=col, outline=SURFACE, width=2)
            ends.append([pts[-1][1], name, col])
        ends.sort()
        for k in range(1, len(ends)):                      # 末端標籤避免重疊
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + 16)
        for yy, name, col in ends:
            dr.line([(PAD_L + pw + 4, yy), (PAD_L + pw + 14, yy)], fill=col, width=2)
            dr.text((PAD_L + pw + 18, yy), name, fill=TEXT, font=f_lab, anchor="lm")
        dr.text((PAD_L + 4, top + h - 4), "now", fill=TEXT2, font=f_small, anchor="lb")
        time_axis(top, h)
        return top + h + GAP

    y = 20
    # ---- 1. 狀態預估 ----
    y = lines_panel(y, ph["state"], "Next 24h: projected mood / energy / social (mood scaled from -1..1)",
                    [("mood", S1, lambda r: (r["mood"] + 1) / 2), ("energy", S2, lambda r: r["energy"]),
                     ("social", S3, lambda r: r["social"])])

    # ---- 1b. 細部狀態（最多 3 條線）----
    y = lines_panel(y, ph["detail"], "Next 24h: body & mood details",
                    [(name, col, (lambda r, k=name: float(r.get(k, 0.0) or 0.0)))
                     for name, col in (("hunger", S1), ("sleepiness", S2), ("stress", S3))])

    # ---- 2. 回覆速度 ----
    h = ph["reply"]
    meds = [r["reply_median_min"] for r in tl if r["reply_median_min"] is not None]
    hi = max([5.0] + meds)
    hi = _nice(hi)
    top = frame(y, h, "Typical reply delay if you message then (median, minutes; new conversation)",
                [(0, "0"), (0.5, f"{hi / 2:g}"), (1, f"{hi:g}")])
    bw = max(2.0, pw / n - 3)
    for i, r in enumerate(tl[:-1]):
        cx = (xi(i) + xi(i + 1)) / 2
        if r["asleep"]:
            dr.text((cx, top + h - 4), "z", fill=TEXT2, font=f_small, anchor="mb")
            continue
        v = min(r["reply_median_min"], hi)
        y1 = top + h - h * v / hi
        if top + h - y1 >= 1:
            dr.rounded_rectangle([cx - bw / 2, y1, cx + bw / 2, top + h], radius=min(4, bw / 2), fill=S1)
    dr.text((PAD_L + pw + 6, top + h - 4), "z = asleep", fill=TEXT2, font=f_small, anchor="lb")
    time_axis(top, h)
    y = top + h + GAP

    # ---- 3. 主動私訊 ----
    h = ph["proactive"]
    phr = [r["p_hour"] for r in tl[:-1]]
    hi = _nice(max([0.05] + phr), pct=True)
    p = d["proactive"]
    blocked = not (p["allowed"] and p["on"] and p["dm_known"])
    title = "Chance of a proactive DM within each hour" + ("  (blocked for this user)" if blocked else "")
    top = frame(y, h, title, [(0, "0%"), (0.5, f"{hi * 50:g}%"), (1, f"{hi * 100:g}%")])
    for i, v in enumerate(phr):
        cx = (xi(i) + xi(i + 1)) / 2
        y1 = top + h - h * min(v, hi) / hi
        if top + h - y1 >= 1:
            dr.rounded_rectangle([cx - bw / 2, y1, cx + bw / 2, top + h], radius=min(4, bw / 2),
                                 fill=TEXT2 if blocked else S1)
    if max(phr) <= 0:
        empty_note(top, h, "0% all day: longing is ~0, or asleep / quiet hours" if not blocked
                   else "will not DM this user (see text report)")
    time_axis(top, h)
    y = top + h + GAP

    # ---- 4. 花費 ----
    h = ph["cost"]
    days = d["cost"]["days"]
    budget = d["cost"]["budget"]
    peak = max([x["cost"] for x in days] + [0.0])
    hi = _nice(max(peak * 1.15, 0.001))
    if budget <= hi * 1.5:          # 預算跟實際花費差不多大時才把預算線畫進同一個刻度
        hi = _nice(max(hi, budget * 1.1))
    top = frame(y, h, "Daily cost, last 14 days (USD)", [(0, "0"), (0.5, f"{hi / 2:g}"), (1, f"{hi:g}")])
    m = len(days)
    slot = pw / m
    bw2 = min(36.0, slot - 6)
    for i, x in enumerate(days):
        cx = PAD_L + slot * (i + 0.5)
        y1 = top + h - h * min(x["cost"], hi) / hi
        if top + h - y1 >= 1:
            dr.rounded_rectangle([cx - bw2 / 2, y1, cx + bw2 / 2, top + h], radius=4, fill=S1)
        dr.text((cx, top + h + 6), x["label"], fill=TEXT2, font=f_small, anchor="mt")
    if i == m - 1 and days:
        lx = PAD_L + slot * (m - 0.5)
        ly = top + h - h * min(days[-1]["cost"], hi) / hi
        dr.text((lx, ly - 4), f"${days[-1]['cost']:.3f}", fill=TEXT, font=f_small, anchor="mb")
    if budget <= hi:
        yb = top + h - h * budget / hi
        for xx in range(PAD_L, PAD_L + pw, 10):
            dr.line([(xx, yb), (xx + 5, yb)], fill=TEXT2, width=1)
        dr.text((PAD_L + pw + 6, yb), f"budget ${budget:g}", fill=TEXT, font=f_lab, anchor="lm")
    else:
        dr.text((PAD_L + pw, top - 8), f"daily budget ${budget:g} (far above this scale)", fill=TEXT2,
                font=f_small, anchor="rb")
    if peak <= 0:
        empty_note(top, h, "no recorded cost yet")

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _nice(v: float, pct: bool = False) -> float:
    """座標上限取好讀的整數。"""
    if v <= 0:
        return 1.0
    exp = 10 ** math.floor(math.log10(v))
    for m in (1, 2, 2.5, 5, 10):
        if v <= m * exp:
            out = m * exp
            break
    if pct:
        out = min(1.0, out)
    return float(f"{out:.6g}")
