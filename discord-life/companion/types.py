"""共用型別。所有模組都從這裡 import，不要在別處重複定義。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol


class Obj:
    """dict 的屬性存取包裝：obj.models.chat、obj.get('x', default)。巢狀 dict 自動包裝。"""

    def __init__(self, data: dict | None = None):
        object.__setattr__(self, "_d", data or {})

    def __getattr__(self, k: str) -> Any:
        try:
            v = self._d[k]
        except KeyError:
            raise AttributeError(k) from None
        return Obj(v) if isinstance(v, dict) else v

    def get(self, k: str, default: Any = None) -> Any:
        v = self._d.get(k, default)
        return Obj(v) if isinstance(v, dict) else v

    def __getitem__(self, k: str) -> Any:
        v = self._d[k]
        return Obj(v) if isinstance(v, dict) else v

    def __contains__(self, k: str) -> bool:
        return k in self._d

    def raw(self) -> dict:
        return self._d


# cfg = Obj(config.yaml)；char = Obj(characters/<id>.yaml)。時間一律是 epoch 秒（float, UTC）。


@dataclass
class CharacterState:
    character_id: str
    mood: float = 0.0        # -1..1
    energy: float = 0.7      # 0..1
    social: float = 0.5      # 0..1
    last_tick_at: float = 0.0
    activity: str = "free"   # sleep / work / class / free
    # ---- v7 新增狀態（皆 0..1；存在 character_state.extra_json）----
    hunger: float = 0.3        # 餓
    sleepiness: float = 0.2    # 睏
    sickness: float = 0.0      # 身體不舒服（生病/頭痛/經痛…）
    stress: float = 0.2        # 壓力
    anxiety: float = 0.1       # 焦慮
    irritability: float = 0.1  # 煩躁
    excitement: float = 0.2    # 興奮
    loneliness: float = 0.2    # 寂寞
    boredom: float = 0.2       # 無聊
    focus: float = 0.3         # 專注（高 = 正在專心做事，回得慢又短）
    soreness: float = 0.0      # 痠痛（運動、久坐）
    chilly: float = 0.1        # 覺得冷
    sweaty: float = 0.1        # 覺得熱
    relaxed: float = 0.4       # 放鬆
    playful: float = 0.3       # 調皮、想鬧人
    shy: float = 0.15          # 害羞
    touched: float = 0.05      # 感動、心裡暖暖的
    proud: float = 0.1         # 得意、有成就感
    curious: float = 0.3       # 好奇
    insecure: float = 0.15     # 沒安全感


@dataclass
class Relationship:
    character_id: str
    user_id: int
    affection: float = 20.0   # 0..100
    trust: float = 20.0
    familiarity: float = 5.0
    longing: float = 0.0      # 0..1
    stage: str = "stranger"   # stranger / acquaintance / close
    nickname: str = ""
    last_interaction_at: float = 0.0
    msg_count: int = 0
    tension: float = 0.0      # 0..1 吵架/鬧彆扭的緊繃度（已衰減；pipeline 會依安全規則覆寫成有效值）


@dataclass
class Activity:
    name: str                 # sleep / work / class / free
    availability: float       # 0..1，1 = 隨時能回
    until: float              # 此活動結束（epoch）
    presence: str             # online / idle / dnd
    wake_at: Optional[float] = None   # name == sleep 時的起床時間
    label: str = ""           # 給 prompt 的自然語言，例如「在趕稿」
    status: str = ""          # Discord 自訂狀態（例如「😵 失眠中」）；空 = 用 label


@dataclass
class Appraisal:
    reply_need: str = "normal"      # none / react / short / normal / deep
    react_emoji: str = ""
    valence_impact: float = 0.0     # -1..1
    intensity: float = 0.0          # 0..1
    user_emotion: str = ""
    distress_level: float = 0.0     # 0..1，>=0.7 視為危機
    affection_delta: float = 0.0
    retrieval_query: str = ""
    needs_tool: bool = False
    tool_kinds: list[str] = field(default_factory=list)   # calc|search|fetch|document；needs_tool = bool(tool_kinds)
    topics: list[str] = field(default_factory=list)
    directed_hostility: float = 0.0   # 0..1 對方對「角色本人」的敵意/輕蔑（吵架張力用；預設 0）
    apology: bool = False             # 對方在道歉/示好和解（吵架張力用；預設 False）
    memory_correction: bool = False   # 對方在更正/否認角色「記得的事」（記憶修正用；預設 False）
    correction_hint: str = ""         # 被更正的內容簡述（給修正與回覆提示用）


@dataclass
class Timing:
    """decide.plan_reply_timing 的結果。mode: now|soon|late|very_late（內部另有 sleep = 睡覺中，交給 wake_reply）。"""
    mode: str = "now"
    delay_s: Optional[float] = 5.0
    seen_marker: bool = False
    ack: Optional[str] = None          # 'react' | 'short_ack' | None（只在 late/very_late 才會有）
    forced: str = ""                   # 被強制 now/soon 的原因（空字串 = 一般隨機）
    reasons: list[str] = field(default_factory=list)
    probs: dict[str, float] = field(default_factory=dict)
    woken: bool = False                # 原本在睡、被危機訊息震醒（延遲照樣 1–5 秒；提示詞要說是被吵醒的）


@dataclass
class Memory:
    id: int
    character_id: str
    subject_user_id: int
    content: str
    category: str = "fact"          # fact / event / preference / promise / joke / self
    importance: int = 3             # 1..5
    sensitivity: str = "normal"     # normal / private
    keywords: list[str] = field(default_factory=list)
    created_at: float = 0.0
    score: float = 0.0


@dataclass
class Msg:
    """一則已收到的訊息（已通過白名單）。"""
    discord_id: int
    channel_id: int
    guild_id: Optional[int]         # DM 為 None
    author_id: int
    author_name: str
    content: str
    created_at: float
    is_dm: bool = True
    mentioned: bool = False         # 被 @、被回覆或被叫名字
    attachments: int = 0
    media: list[dict] = field(default_factory=list)   # {kind,url,name,content_type,size,id}
    annotated: bool = False         # media 已被轉成文字標籤寫進 content
    files: list[dict] = field(default_factory=list)   # 非圖片附件 {ref,url,name,size,author_id}；模型用 read_document(ref) 讀
    talking_to: str = ""            # 這則是在跟「別的角色」講話時，那個角色的 id（@、回覆或叫名字；吃醋用）
    reminders_taken: bool = False   # 這批訊息裡的提醒已經處理過（take_reminders 只做一次）


@dataclass
class ChatResult:
    text: str
    finish_reason: str = "stop"
    tool_calls: list[dict] = field(default_factory=list)
    cost: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0       # 供應商回報的隱藏思考 token（理論上 reasoning 關掉時應為 0）


class Sender(Protocol):
    """Discord 層實作；pipeline 只透過它送訊息（方便用終端機/假物件測試）。"""
    async def show_typing(self, seconds: float) -> None: ...
    async def send(self, text: str, *, reply_to: int | None = None) -> int: ...
    async def edit(self, msg_id: int, text: str) -> None: ...
    async def react(self, msg_id: int, emoji: str) -> None: ...
    # 選用：async def send_media(self, item: dict, *, reply_to: int | None = None) -> int
    # item = {kind: emoji|sticker|library|user|gif, name, ...}；沒實作時 pipeline 以 getattr 退回純文字或略過
    # 選用：async def delete(self, msg_id: int) -> None
    # 收回（刪除）自己剛送出的訊息（害羞收回、錯字收回重傳）；沒實作時 pipeline 以 getattr 退回編輯改字或不收回
    def interrupted(self) -> bool: ...   # 送出途中使用者又傳了新訊息


@dataclass
class AppContext:
    cfg: Obj
    db: Any            # companion.db.DB
    llm: Any           # companion.llm.LLM
    clock: Any         # companion.clock.Clock
    rng: Any           # random.Random
    access: Any        # companion.access.Access
    state: Any         # state.engine.StateEngine
    rel: Any           # state.relationship.RelationshipStore
    sched: Any         # state.schedule.Scheduler
    mem: Any           # memory.MemorySystem
    pipeline: Any = None   # pipeline.Pipeline
    characters: dict[str, Obj] = field(default_factory=dict)
    vision: Any = None     # companion.vision.Vision（可為 None）
    media: Any = None      # companion.media.MediaService（可為 None）
    arcs: Any = None          # companion.state.arcs.ArcManager（可為 None）
    special_days: Any = None  # companion.state.calendar.SpecialDays（可為 None）
    tension: Any = None       # companion.state.quarrel.TensionEngine（可為 None）
    weather: Any = None       # companion.state.weather.Weather（可為 None）
    weather_pool: Any = None  # companion.state.weather.WeatherPool：使用者自己設定的城市（可為 None）
    news: Any = None          # companion.state.news.News（可為 None）
    bot_ids: dict[int, str] = field(default_factory=dict)   # Discord bot 帳號 id → 角色 id（連上線後才有）
