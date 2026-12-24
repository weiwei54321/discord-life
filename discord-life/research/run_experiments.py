"""research/README.md 裡的數字都由這支程式產生：python research/run_experiments.py（不連網、不呼叫模型）。"""
from __future__ import annotations

import random
import statistics as st
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from companion.behavior.decide import plan_reply_timing  # noqa: E402
from companion.behavior.postprocess import postprocess  # noqa: E402
from companion.config import load_characters, load_config  # noqa: E402
from companion.reminders import parse_when  # noqa: E402
from companion.state.engine import StateEngine  # noqa: E402
from companion.types import Activity, Appraisal, CharacterState, Relationship  # noqa: E402

import os  # noqa: E402
os.chdir(ROOT)
CFG = load_config("config.yaml")
CHARS = load_characters(CFG)
N = 20000


def make(cls, **kw):
    """依欄位名建立物件，其他欄位用預設值（沒有預設的補 0 / 空字串）。"""
    import dataclasses as dc
    args = {}
    for f in dc.fields(cls):
        if f.name in kw:
            args[f.name] = kw[f.name]
        elif f.default is dc.MISSING and f.default_factory is dc.MISSING:
            args[f.name] = "" if "str" in str(f.type) else 0
    return cls(**args)


def exp_ou():
    print("\n[實驗 1] OU 精確解：更新頻率不影響分布（mu=0.2, x0=-0.8, theta=1/6, sigma=0.15, 6 小時後）")
    import math
    mu, x0, th, sg, T = 0.2, -0.8, 1 / 6, 0.15, 6.0
    mean = mu + (x0 - mu) * math.exp(-th * T)
    sd = sg * math.sqrt((1 - math.exp(-2 * th * T)) / (2 * th))
    print(f"  理論值            平均 {mean:+.4f}  標準差 {sd:.4f}")
    for name, k in (("一次算完", 1), ("每小時", 6), ("每 5 分鐘", 72)):
        rng, xs = random.Random(1), []
        for _ in range(N):
            x = x0
            for _ in range(k):
                x = StateEngine.ou_step(x, mu, th, sg, T / k, rng)
            xs.append(x)
        print(f"  {name:<8}（{k:>2} 步）  平均 {st.mean(xs):+.4f}  標準差 {st.pstdev(xs):.4f}")
    # 對照組：常見的寫法「每次更新乘固定係數」
    for name, k in (("每小時", 6), ("每 5 分鐘", 72)):
        x = x0
        for _ in range(k):
            x = mu + (x - mu) * 0.95
        print(f"  對照：每次更新都 *0.95，{name} → 平均 {x:+.4f}")


def exp_timing():
    print(f"\n[實驗 2] 回覆時機（每格 {N} 次；情境為人工設定）")
    rested = dict(mood=0.2, energy=0.7, social=0.6)
    tired = dict(mood=-0.3, energy=0.2, social=0.25, sleepiness=0.8)
    cases = [("正在聊（1 分鐘前剛說過話）", rested, dict(heat_gap_s=60, silence_s=60, local_hour=15), {}),
             ("隔了 5 小時、精神好", rested, dict(heat_gap_s=18000, silence_s=18000, local_hour=15), {}),
             ("隔了 5 小時、深夜很累", tired, dict(heat_gap_s=18000, silence_s=18000, local_hour=1), {}),
             ("同上，但問了問題", tired, dict(heat_gap_s=18000, silence_s=18000, local_hour=1, batch_text="你明天有空嗎？"), {}),
             ("同上，但對方很難過", tired, dict(heat_gap_s=18000, silence_s=18000, local_hour=1), dict(distress_level=0.6))]
    print("  情境 | 角色 | 1 分內 | 5 分內 | 晚回 | 中位秒數 | 第 95 百分位")
    for label, s, ctx, ap in cases:
        for cid in ("xiaoyu", "ahqing"):
            rng = random.Random(2)
            ch = CHARS[cid]
            state = make(CharacterState, character_id=cid, **s)
            rel = make(Relationship, character_id=cid, user_id=1, affection=30.0, trust=30.0, familiarity=30.0, longing=0.2)
            act = make(Activity, name="free", availability=1.0)
            appr = Appraisal(reply_need="normal", **ap)
            ts = [plan_reply_timing(act, state, rel, appr, rng, CFG, {"char": ch, **ctx}) for _ in range(N)]
            d = sorted(t.delay_s for t in ts)
            late = sum(t.mode in ("late", "very_late") for t in ts) / N
            print(f"  {label} | {cid} | {sum(x <= 60 for x in d) / N:.1%} | {sum(x <= 300 for x in d) / N:.1%} | {late:.1%}"
                  f" | {d[N // 2]:.0f} | {d[int(N * .95)]:.0f}")


def exp_period():
    print(f"\n[實驗 3] 句尾句號保留率（小雨，每格 {N} 次）")
    ch = CHARS["xiaoyu"]
    rel = make(Relationship, character_id="xiaoyu", user_id=1, affection=30.0)
    for mood in (0.6, 0.0, -0.4, -0.9):
        rng, kept = random.Random(3), 0
        state = make(CharacterState, character_id="xiaoyu", mood=mood, energy=0.6, social=0.5)
        for _ in range(N):
            kept += postprocess("我知道了。", plan="normal", char=ch, state=state, rel=rel, rng=rng, cfg=CFG)[-1].endswith("。")
        print(f"  心情 {mood:+.1f}：{kept / N:.1%}")


# 這組句子在寫解析器之後才寫，第一次執行前沒有拿來調整解析器。None = 應該要反問，不能自己猜。
NOW = datetime(2026, 12, 22, 14, 5, tzinfo=ZoneInfo("Asia/Taipei"))      # 週二
HELD_OUT = [
    ("下午五點半記得叫我去倒垃圾", "2026-12-22 17:30"), ("明晚八點提醒我打給外婆", "2026-12-23 20:00"),
    ("後天早上十點半提醒我去領包裹", "2026-12-24 10:30"), ("大後天中午提醒我訂餐廳", "2026-12-25 12:00"),
    ("四十五分鐘後提醒我關瓦斯", "2026-12-22 14:50"), ("兩個小時後叫我起來走走", "2026-12-22 16:05"),
    ("再過二十分鐘叫我一聲", "2026-12-22 14:25"), ("今晚九點四十五提醒我看直播", "2026-12-22 21:45"),
    ("禮拜四下午三點一刻提醒我回診", "2026-12-24 15:15"), ("下禮拜一早上九點叫我交作業", "2026-12-28 09:00"),
    ("這個禮拜六晚上七點提醒我聚餐", "2026-12-26 19:00"), ("1月15號下午兩點提醒我面試", "2027-01-15 14:00"),
    ("元旦早上六點叫我看日出", "2027-01-01 06:00"), ("跨年晚上十一點五十提醒我倒數", "2026-12-31 23:50"),
    ("下個月十號提醒我繳卡費", "2027-01-10 10:00"), ("30號晚上提醒我收行李", "2026-12-30 20:00"),
    ("傍晚六點提醒我收衣服", "2026-12-22 18:00"), ("凌晨四點叫我起床趕飛機", "2026-12-23 04:00"),
    ("清晨五點半叫我去跑步", "2026-12-23 05:30"), ("中午十二點半提醒我吃藥", "2026-12-23 12:30"),
    ("明天16:20提醒我接妹妹", "2026-12-23 16:20"), ("明天下午4點20提醒我接妹妹", "2026-12-23 16:20"),
    ("remind me at 6pm to water the plants", "2026-12-22 18:00"), ("remind me in 2 hours to stretch", "2026-12-22 16:05"),
    ("remind me on friday at 10am to call the bank", "2026-12-25 10:00"), ("一個小時又十分鐘後提醒我", "2026-12-22 15:15"),
    ("三天後下午一點提醒我換床單", "2026-12-25 13:00"), ("兩個禮拜後提醒我續借書", "2027-01-05 10:00"),
    ("明天上午十一點零五分提醒我開票", "2026-12-23 11:05"), ("晚上十點提醒我吃藥", "2026-12-22 22:00"),
    ("明年三月三號提醒我報稅", "2027-03-03 10:00"), ("聖誕節下午三點提醒我交換禮物", "2026-12-25 15:00"),
    ("每天晚上十一點提醒我睡覺", "2026-12-22 23:00"), ("每週五下午五點提醒我寫週報", "2026-12-25 17:00"),
    ("每個月一號早上九點提醒我記帳", "2027-01-01 09:00"), ("週末早上十點叫我起床", "2026-12-26 10:00"),
    ("等等三點半提醒我開會", "2026-12-22 15:30"), ("後天提醒我帶雨傘", "2026-12-24 10:00"),
    ("月底晚上八點提醒我對帳", "2026-12-31 20:00"), ("下週五提醒我還錢", "2027-01-01 10:00"),
    ("提醒我買牛奶", None), ("改天提醒我洗車", None), ("有空的時候提醒我回信", None), ("到時候叫我", None),
    ("記得提醒我帶鑰匙", None), ("這禮拜提醒我剪頭髮", None), ("每隔一小時提醒我喝水", None), ("我買了三點水的字帖 提醒我練字", None),
]


def exp_parser():
    print(f"\n[實驗 4] 時間解析（只有規則、沒有模型；{len(HELD_OUT)} 句新句子）")
    res, bad = Counter(), []
    for text, want in HELD_OUT:
        w = parse_when(text, NOW)
        got = w.at.strftime("%Y-%m-%d %H:%M") if w.at else None
        kind = "時間正確" if want and got == want else "正確反問" if want is None and got is None else \
            "有時間但沒看懂（會反問）" if got is None else "記成錯的時間"
        res[kind] += 1
        if got != want:
            bad.append((text, want, got))
    for k, v in res.most_common():
        print(f"  {k}: {v}")
    for b in bad:
        print("  不符：", b)


if __name__ == "__main__":
    exp_ou()
    exp_timing()
    exp_period()
    exp_parser()
