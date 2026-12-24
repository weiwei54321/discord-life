"""開發者指令（/dev、/debug 的新指令）的實作。指令註冊與 owner 檢查在 commands.py；這裡不碰 Discord。"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta

from companion.state.crossover import pick_details
from companion.state.engine import ALL_DIMS
from companion.state.schedule import _raw, _tz

REL_KEYS = {"affection": ("好感", 0, 100), "trust": ("信任", 0, 100), "familiarity": ("熟悉", 0, 100),
            "longing": ("想念", 0, 0.99)}
STATE_ZH = {"mood": "心情", "energy": "精力", "social": "社交", "hunger": "餓", "sleepiness": "睏", "sickness": "不舒服",
            "stress": "壓力", "anxiety": "焦慮", "irritability": "煩躁", "excitement": "興奮", "loneliness": "寂寞",
            "boredom": "無聊", "focus": "專注", "soreness": "痠痛", "chilly": "冷", "sweaty": "熱", "relaxed": "放鬆",
            "playful": "調皮", "shy": "害羞", "touched": "感動", "proud": "得意", "curious": "好奇", "insecure": "不安"}
TRIGGERS = {"wind_down": "自然收尾", "secret": "說出下一段心事", "care": "溫和關心", "weather": "提醒帶傘",
            "jealous": "吃醋（伺服器）"}
STAGE_ZH = {"stranger": "剛認識", "acquaintance": "朋友", "close": "親近"}


async def set_rel(ctx, char, uid: int, key: str, value: float) -> str:
    zh, lo, hi = REL_KEYS[key]
    v = max(lo, min(hi, float(value)))
    rel = await ctx.rel.get(char.id, uid)
    old, old_stage = float(getattr(rel, key)), rel.stage
    setattr(rel, key, v)
    if key == "longing":        # 想念是用「多久沒聊」算出來的，只改數字幾分鐘後就會被蓋掉 → 一起改上次聊天時間
        from companion.state.relationship import ATTACH_FACTOR, LONGING_RATE
        att = _raw(_raw(char).get("temperament")).get("attachment", "secure")
        rate = LONGING_RATE * (0.2 + rel.affection / 100.0) * ATTACH_FACTOR.get(att, 1.0)
        rel.last_interaction_at = ctx.clock.now() - (-math.log(1.0 - v) / rate) * 3600.0
    rel.stage = ctx.rel.compute_stage(char, rel)
    await ctx.rel._save(rel)
    out = f"{zh}：{old:.2f} → {v:.2f}"
    if key == "longing":
        hours = (ctx.clock.now() - rel.last_interaction_at) / 3600.0
        out += f"（等於 {hours:.0f} 小時沒聊；下一次聊天就會歸零）"
    if rel.stage != old_stage:
        out += f"\n關係階段：{STAGE_ZH.get(old_stage, old_stage)} → {STAGE_ZH.get(rel.stage, rel.stage)}"
    return out


async def set_state(ctx, char, key: str, value: float) -> str:
    if key not in ALL_DIMS:
        return "沒有這個狀態。"
    v = max(-1.0 if key == "mood" else 0.0, min(1.0, float(value)))
    st = await ctx.state.get(char)
    old = float(getattr(st, key))
    setattr(st, key, v)
    await ctx.state._save(st)
    return f"{STATE_ZH.get(key, key)}：{old:.2f} → {v:.2f}（之後會照常慢慢回到平常值）"


def _known_events(ctx, char) -> list[dict]:
    own = [_raw(e) for e in _raw(_raw(char).get("schedule")).get("random_events") or []]
    cross = [e for e in ctx.sched.crossover_library if char.id in e["texts"]]
    return [e for e in own if e.get("id")] + cross + list(ctx.sched.library)


def search_events(ctx, char, query: str, limit: int = 25) -> list[tuple[str, str]]:
    """[(id, 顯示文字)]：角色專屬 → 交集 → 共用。"""
    q, out = (query or "").strip().lower(), []
    for e in _known_events(ctx, char):
        text = e.get("text") or e["texts"][char.id]
        if not q or q in str(e["id"]).lower() or q in text:
            out.append((str(e["id"]), ("交集｜" if "texts" in e else "") + text))
        if len(out) >= limit:
            break
    return out


async def force_event(ctx, char, event_id: str, hours: float = 2.0) -> str:
    """讓一件事現在就發生（持續 hours 小時）。交集會同時加到每個參與的角色身上。"""
    known = _known_events(ctx, char)
    ev = next((e for e in known if str(e["id"]) == event_id), None)
    if ev is None:          # 自動完成選單沒跳出來時，直接打關鍵字也行
        hits = search_events(ctx, char, event_id, limit=10)
        if len(hits) == 1:
            ev = next(e for e in known if str(e["id"]) == hits[0][0])
        elif hits:
            return "符合的有好幾個，把想要的那個英文代號貼進 event 再試一次：\n" + "\n".join(
                f"`{i}` {t}" for i, t in hits)
        else:
            return "找不到這個事件。可以打中文關鍵字（例如「颱風」「晚餐」）或英文代號。"
    people = {c: ctx.characters[c] for c in ev["texts"] if c in ctx.characters} if "texts" in ev else {char.id: char}
    now = ctx.clock.now()
    for cid, ch in people.items():
        local = datetime.fromtimestamp(now, _tz(ch))
        lo = local.hour + local.minute / 60.0 + local.second / 3600.0
        mine = ev if "texts" not in ev else {
            "id": f"x_{ev['id']}", "text": ev["texts"][cid], "effects": _raw(ev.get("effects")).get(cid) or {},
            "status": _raw(ev.get("status")).get(cid) or ""}
        item = ctx.sched._plan_event(mine, "cross" if "texts" in ev else "dev", "custom", round(lo, 4),
                                     round(lo + max(0.1, float(hours)), 4), 0)
        item["wx"] = True
        ds = local.date().isoformat()
        plan = await ctx.sched.plan_for(ch, ds)
        plan["events"] = [e for e in plan.get("events") or [] if e.get("id") != item["id"]] + [item]
        await ctx.sched._save_plan(cid, ds, plan)
    return "發生了：\n" + "\n".join(
        f"• {ch.get('name', c)}：{ev['texts'][c] if 'texts' in ev else ev['text']}" for c, ch in people.items())


async def reset_secrets(ctx, char, uid: int) -> str:
    await ctx.db.execute("DELETE FROM kv WHERE key=?", (f"secret:{char.id}:{uid}",))
    return "已經當作沒跟這個人說過任何心事（聊天紀錄和記憶裡提過的不會消失）。"


# ------------------------------------------------------------------ 查看
def weather_text(ctx) -> str:
    wx = getattr(ctx, "weather", None)
    if wx is None:
        return "真實天氣沒有開（config.yaml 的 weather.enabled），冷熱照月份估。"
    if not wx.fetched_at:
        return "還沒抓到天氣資料（剛開機，或連不上 api.open-meteo.com）。"
    now = ctx.clock.now()
    lines = [wx.describe(now) or "資料太舊，先當作不知道天氣。", f"更新：<t:{int(wx.fetched_at)}:R>"]
    from companion.state.weather import KINDS
    hit = [k for k in KINDS if wx.matches(k, now)]
    lines.append("現在會發生的天氣事件類型：" + ("、".join(hit) or "無"))
    return "\n".join(lines)


async def weather_full(ctx, uid: int) -> str:
    """角色這邊的天氣，加上這個人自己設定的城市。"""
    out = [weather_text(ctx)]
    raw = await ctx.db.fetchone("SELECT value FROM kv WHERE key=?", (f"city:{uid}",))
    if raw:
        city = json.loads(raw["value"])
        pool = getattr(ctx, "weather_pool", None)
        wx = await pool.get(city["lat"], city["lon"], city.get("name", "")) if pool is not None else None
        out.append(f"\n你設定的城市：{city.get('label') or city.get('name')}")
        out.append((wx.describe(ctx.clock.now()).replace("你那邊", "那邊", 1) if wx else "") or "還抓不到那邊的天氣。")
    else:
        out.append("\n你沒設定城市（/settings city），帶傘照角色這邊的天氣猜。")
    return "\n".join(out)


def news_text(ctx, char) -> str:
    news = getattr(ctx, "news", None)
    if news is None:
        return "新聞沒有開（config.yaml 的 news.enabled）。"
    if not news.fetched_at:
        return "還沒抓到新聞（剛開機，或連不上新聞來源）。"
    from companion.state.news import light
    items = news.headlines(news.max_items)
    if not items:
        return "新聞資料太舊，先當作沒看新聞。"
    ds = datetime.fromtimestamp(ctx.clock.now(), _tz(char)).date().isoformat()
    seen = news.seen_today(char, ds, char.get("interests") or [])
    lines = [f"更新：<t:{int(news.fetched_at)}:R>，共 {len(items)} 則（☕ = 輕鬆、可以拿來閒聊）"]
    lines += [f"{'☕' if light(it) else '・'} {it['title']}" for it in items]
    lines.append(f"\n{char.get('name', char.id)}今天看到的：" + (f"「{seen['title']}」" if seen else "今天沒滑到（或沒有輕鬆的新聞）"))
    return "\n".join(lines)


async def crossover_text(ctx, days: int = 3) -> str:
    """今天起幾天的角色交集（還沒發生的也會列出來）。"""
    out = []
    for char in ctx.characters.values():
        today = datetime.fromtimestamp(ctx.clock.now(), _tz(char)).date()
        for i in range(max(1, min(int(days), 7))):
            ds = (today + timedelta(days=i)).isoformat()
            plan = await ctx.sched.plan_for(char, ds)
            for e in plan.get("events") or []:
                if e.get("src") == "cross":
                    out.append((ds, float(e["lo"]), e["id"], char.get("name", char.id), e["text"]))
    if not out:
        return f"接下來 {days} 天沒有角色交集。用 /dev event 可以馬上讓一件發生。"
    lib = {f"x_{e['id']}": e for e in ctx.sched.crossover_library}
    lines, last = [], None
    for ds, lo, eid, name, text in sorted(out):
        if (ds, eid) != last:
            lines.append(f"**{ds[5:]} {int(lo) % 24:02d}:{int(lo % 1 * 60):02d}**　`{eid[2:]}`")
            det = pick_details(lib.get(eid) or {}, ds)
            if det:
                lines.append("　細節：" + "；".join(f"{k}：{v}" for k, v in det))
            last = (ds, eid)
        lines.append(f"　{name}：{text}")
    return "\n".join(lines)


async def secrets_text(ctx, char, uid: int) -> str:
    rel = await ctx.rel.get(char.id, uid)
    items = await ctx.pipeline.secret_progress(char, uid, rel)
    if not items:
        return "這個角色沒有寫心事（角色 yaml 的 secrets）。"
    lines = [f"信任 {rel.trust:.1f}、熟悉 {rel.familiarity:.1f}、{STAGE_ZH.get(rel.stage, rel.stage)}"]
    waiting = False
    for s in items:
        w = _raw(s.get("when"))
        need = "、".join(x for x in (
            f"信任 {w['trust']}" if "trust" in w else "", f"熟悉 {w['familiarity']}" if "familiarity" in w else "",
            STAGE_ZH.get(w.get("stage"), "")) if x)
        if s["told_at"]:
            mark = f"✅ <t:{int(s['told_at'])}:d> 說過了"
        elif waiting:
            mark = "🔒 要先說完前一段"
        elif s["unlocked"]:
            mark = "🔓 可以說了，等氣氛對"
        else:
            mark = f"🔒 需要{need}"
        waiting = waiting or not s["told_at"]
        lines.append(f"`{s['id']}` {mark}\n　{s['text']}")
    return "\n".join(lines)


async def care_text(ctx, char, uid: int) -> str:
    s = await ctx.pipeline.lean_status(char, uid, fresh=True)
    return (f"最近 14 天私訊：{s['days']} 天有聊、共 {s['msgs']} 則、{s['nights']} 個晚上聊到凌晨 1～5 點、"
            f"{s['lonely_days']} 天提過「只有你」之類的話 → " + ("會偶爾溫和關心" if s["lean"] else "一般，不會特別做什麼"))


async def log_text(ctx, char, limit: int = 15, uid: int | None = None) -> str:
    rows = await ctx.db.fetchall(
        "SELECT ts, user_id, decision, detail_json FROM decision_log WHERE character_id=? "
        + ("AND user_id=? " if uid else "") + "ORDER BY id DESC LIMIT ?",
        (char.id, *([uid] if uid else []), max(1, min(int(limit), 30))))
    if not rows:
        return "沒有紀錄。"
    out = []
    for r in rows:
        try:
            d = json.loads(r["detail_json"] or "{}")
        except Exception:
            d = {}
        d.pop("probs", None)
        det = "，".join(f"{k}={v}" for k, v in d.items() if v not in (None, "", [], False))
        out.append(f"<t:{int(r['ts'])}:T> **{r['decision']}** {det[:90]}")
    return "\n".join(out)


def prompt_text(ctx, char, uid: int) -> str:
    """上一次送給模型的完整內容（只留在記憶體，重開就沒了）；沒有就空字串。"""
    hit = ctx.pipeline.__dict__.get("_last_prompt", {}).get((char.id, int(uid)))
    if not hit:
        return ""
    return "\n\n".join(f"===== {m.get('role')} =====\n{m.get('content') or m.get('tool_calls') or ''}" for m in hit)


# ---------------- 更像真人（v12）：/debug human、/dev human ----------------
HUMAN_PARTS = {
    "hesitate": "猶豫／收回／錯字改法",
    "overlook": "漏看訊息",
    "mimic": "學你說話／越熟越隨便",
    "rhythm": "你的作息",
    "memory": "記憶清楚程度",
    "opinion": "主見／被敷衍",
}
HUMAN_FORCE = {
    "ghost": "打了幾秒字又不傳（下次不用文字回時）",
    "pause": "打到一半停一下",
    "unsend": "害羞收回（私訊）",
    "edit": "錯字：直接改",
    "resend": "錯字：刪掉重傳",
    "star": "錯字：補一則「*正確字」",
    "leave": "錯字：不改",
    "overlook": "下一批連發一定漏看一則",
}


async def human_text(ctx, char, uid: int, part: str) -> str:
    p = ctx.pipeline
    if part == "hesitate":
        return await p.hesitate_report(char, uid)
    if part == "overlook":
        items = await p.overlook_status(char, f"dm:{uid}")
        lines = [f"- 「{i['text']}」{i['age_min']} 分鐘前，之後聊了 {i['turns']} 輪" for i in items]
        return "私訊裡還沒發現的漏看：\n" + ("\n".join(lines) or "（沒有）")
    if part == "mimic":
        return await p.mimic_describe(char, uid)
    if part == "rhythm":
        if not hasattr(p, "rhythm_profile"):
            return "作息功能沒有載入。"
        return "```\n" + await p.rhythm_describe(uid, char=char) + "\n```"
    if part == "memory":
        lines = await ctx.mem.retriever.haze_report(char.id, uid)
        return "\n".join(lines) or "（還沒有記憶）"
    if part == "opinion":
        from companion.behavior import opinion as op
        rows = await ctx.db.fetchall(
            "SELECT ts, decision, detail_json FROM decision_log WHERE character_id=? AND user_id=? "
            "AND decision IN ('opinion','brushoff') ORDER BY id DESC LIMIT 5", (char.id, uid))
        ops = "\n".join("- " + o["text"] for o in op.opinions_of(char)) or "（沒有設定 opinions）"
        recent = "\n".join(f"<t:{int(r['ts'])}:R> {r['decision']} {r['detail_json']}" for r in rows) or "（最近沒有）"
        return f"敢講程度 {op.assertiveness_of(char):.2f}\n{ops}\n最近：\n{recent}"
    return f"不認得：{part}"


def force_human(ctx, char, uid: int, kind: str) -> str:
    if kind not in HUMAN_FORCE:
        return f"不認得：{kind}"
    if kind == "overlook":
        ctx.pipeline.force_overlook(char.id, uid)
    else:
        ctx.pipeline.force_hesitate(char.id, uid, kind)
    return f"好，下一次有機會時會：{HUMAN_FORCE[kind]}（跳過機率和冷卻；對方難過、私訊限定這些安全條件照舊）。"
