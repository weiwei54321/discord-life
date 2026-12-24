# 模組介面約定（給想改程式的人）

設計想法與實驗見 `research/README.md`。共用型別在 `companion/types.py`，設定鍵在 `config.yaml`。
慣例：Python ≥3.10、`from __future__ import annotations`、全部 async（除非標明同步）、時間一律 epoch 秒(float, UTC)、
`rng` 是注入的 `random.Random`、`clock` 是注入的 `Clock`（絕不直接呼叫 `time.time()`）。`cfg`/`char` 是 `types.Obj`。
跨模組只依照下列簽名呼叫；改簽名時請一併更新這份文件與測試。

## 資料表（db.py 必須完全照此建立；他人以此寫 SQL）
所有 id 欄位 `character_id TEXT`、`user_id INTEGER`。
- `character_state(character_id PK, mood REAL, energy REAL, social REAL, last_tick_at REAL, activity TEXT)`
- `relationships(character_id, user_id, affection, trust, familiarity, longing REAL, stage TEXT, nickname TEXT, last_interaction_at REAL, msg_count INT, dm_channel_id INT, PRIMARY KEY(character_id,user_id))`
- `user_settings(user_id PK, timezone TEXT, quiet_start TEXT, quiet_end TEXT, proactive_on INT DEFAULT 1, call_me TEXT)`
- `messages(id INTEGER PK AUTOINCREMENT, character_id, guild_id INT NULL, channel_id INT, author_id INT, role TEXT /*user|assistant|other*/, content TEXT, discord_msg_id INT, created_at REAL, extracted INT DEFAULT 0, scope_key TEXT)`  scope_key = `dm:<user_id>` 或 `ch:<channel_id>`
- `memories(id INTEGER PK AUTOINCREMENT, character_id, subject_user_id INT, guild_id INT NULL, category TEXT, content TEXT, keywords TEXT /*json list*/, importance INT, sensitivity TEXT, emotion TEXT, created_at REAL, updated_at REAL, last_accessed_at REAL, access_count INT DEFAULT 0, superseded_by INT NULL, embedding BLOB, embedding_model TEXT, due_at REAL NULL, followup_question TEXT NULL, followup_done INT DEFAULT 0)`
- `core_profiles(character_id, user_id, content TEXT, updated_at REAL, PRIMARY KEY(character_id,user_id))`
- `diaries(id INTEGER PK AUTOINCREMENT, character_id, user_id, period TEXT /*day|week*/, start_at REAL, end_at REAL, content TEXT, embedding BLOB, created_at REAL)`
- `daily_plans(character_id, date TEXT, plan_json TEXT, PRIMARY KEY(character_id,date))`
- `scheduled_actions(id INTEGER PK AUTOINCREMENT, character_id, user_id INT, channel_id INT, kind TEXT /*wake_reply|follow_up|proactive*/, due_at REAL, payload_json TEXT, status TEXT DEFAULT 'pending')`
- `channel_config(guild_id INT, channel_id INT, chime_in_allowed INT DEFAULT 0, PRIMARY KEY(guild_id,channel_id))`
- `allow_users(user_id PK)`, `allow_guilds(guild_id PK)`, `allow_roles(role_id PK)`（v6；只在白名單伺服器有效）, `kv(key TEXT PK, value TEXT)`
- `tool_log(id PK AUTOINCREMENT, ts REAL, character_id, user_id INT, code TEXT, output TEXT, duration_ms INT)`
- `usage_log(id PK AUTOINCREMENT, ts REAL, character_id TEXT NULL, purpose TEXT, model TEXT, prompt_tokens INT, completion_tokens INT, cost REAL)`
- `decision_log(id PK AUTOINCREMENT, ts REAL, character_id, user_id INT, decision TEXT, detail_json TEXT)`
- `memory_audit(id INTEGER PK AUTOINCREMENT, ts REAL, character_id, user_id INT, memory_id INT, action TEXT /*UPDATE|DELETE|EDIT|ADD...|CONTRADICT|FORGET|FORGET_ALL*/, old_content TEXT, new_content TEXT, source TEXT /*correction|edit(user_edit)|forget|extract*/)` 與 `memories.source TEXT DEFAULT 'extract'`（schema_version 4；`superseded_by=-1` 表示軟刪除）。`/memory forget`、`forget-all` 的稽核列不留內容（forget-all 還會抹掉該使用者既有稽核列的內容）。
- `media_cache(key TEXT PK, description TEXT, created_at REAL)`（schema_version 2；vision.py 的描述快取）

- `media_library(id INTEGER PK, guild_id INT, uploader_id INT, sha256 TEXT UNIQUE, path, kind, description, category, tags TEXT /*json*/, embedding BLOB, created_at REAL, last_used_at REAL, use_count INT DEFAULT 0, removed INT DEFAULT 0)`、`user_settings.media_reuse INT DEFAULT 1`（schema_version 3；`companion/media/` 使用）

傳圖：`Sender.send_media(item: dict, *, reply_to: int|None=None) -> int`（選用；失敗回 0；pipeline 以 getattr 檢查，沒有時 emoji/gif 退回 `send(text)`，其餘略過）。item = `{kind: emoji|sticker|library|user|gif, name, ...}`（emoji: `text`；sticker: `sticker_id`；library/user: `path`；gif: `url`）。`AppContext.media` = `companion.media.MediaService`（可為 None）。assistant 訊息以 `[貼圖：名稱]`/`[表情 :名稱:]`/`[圖片：描述]`/`[GIF：關鍵字]` 記入 messages；`decision_log` 的 `media_sent` 供冷卻/每小時上限計算。

媒體理解：`companion/vision.py` 的 `Vision(cfg, llm, db, clock).annotate(text, media)`；`Msg.media`/`Msg.annotated`；`LLM.chat(..., model=None)` 可覆寫模型；`AppContext.vision`。

## A. core（`config.py clock.py db.py llm.py llm_params.py access.py tools/pyeval.py`, `app.py`, `characters/*.yaml`）
```python
# config.py
def load_dotenv(path="." ) -> None                      # 極簡 .env 解析，不覆蓋已存在的環境變數
def load_config(path="config.yaml") -> Obj
def load_characters(cfg: Obj) -> dict[str, Obj]         # characters/*.yaml（跳過 _ 開頭），驗證必填欄位
# clock.py
class Clock:
    def __init__(self, speed: float = 1.0)              # speed>1 加速（測試）
    def now(self) -> float
    async def sleep(self, seconds: float) -> None       # 依 speed 縮短
    def local(self, tz: str) -> datetime                # 帶時區的現在時間
# db.py
class DB:
    @classmethod
    async def open(cls, path: str) -> "DB"              # WAL、建表、migration（kv.schema_version）
    async def execute(self, sql, params=()) -> int      # 回 lastrowid；寫入以內部 asyncio.Lock 序列化並 commit
    async def executemany(self, sql, seq) -> None
    async def fetchone(self, sql, params=()) -> dict | None
    async def fetchall(self, sql, params=()) -> list[dict]
    async def close(self) -> None
# llm.py
class LLM:
    def __init__(self, cfg: Obj, db: DB, clock: Clock)  # 讀 OPENROUTER_API_KEY
    async def chat(self, messages: list[dict], *, purpose: str, character_id: str|None=None,
                   params: dict|None=None, tools: list[dict]|None=None,
                   reasoning: dict|None=None, session_id: str|None=None) -> ChatResult
    async def chat_json(self, messages, schema: dict, *, purpose, character_id=None,
                        params=None, reasoning=None) -> dict   # response_format json_schema；失敗時退回解析文字中的 JSON；仍失敗 raise LLMError
    async def embed(self, texts: list[str]) -> "np.ndarray"    # float32 (n, dim)，已 L2 正規化
    async def today_cost(self) -> float                         # usage_log 今日(本地日)加總
    async def aclose(self) -> None
class LLMError(Exception)
# 行為：429/5xx 指數退避重試；每次呼叫寫 usage_log（讀回應 usage.cost）；預算超過時
# purpose 以 "proactive"/"chime" 開頭者 raise BudgetExceeded（子類別 LLMError）。
# llm_params.py（同步純函式）
def derive_params(cfg, char, state: CharacterState, plan: str, recent_catchphrase_rate: float = 0.0,
                  stop_names: list[str] = ()) -> dict   # 回傳 temperature/top_p/presence_penalty/frequency_penalty/max_tokens/stop(+cfg.sampling.extra)
def reasoning_for(cfg, purpose_kind: str) -> dict       # "chat"|"utility"|"extraction"
# access.py
class Access:
    def __init__(self, cfg, db, owner_id: int)
    async def load(self) -> None
    def is_owner(self, user_id: int) -> bool
    def user_allowed(self, user_id: int) -> bool        # owner 恆 True
    def guild_allowed(self, guild_id: int) -> bool
    def may_trigger(self, user_id: int, guild_id: int|None) -> bool   # DM: user_allowed；伺服器: guild 與 user 都允許
    async def add_user(self, uid) / remove_user / add_guild / remove_guild; def list_users(); def list_guilds()
# tools/pyeval.py
PYEVAL_TOOL: dict                                        # OpenAI tool schema，name="pyeval"，參數 {code: string}
async def run_pyeval(code: str, cfg: Obj, db: DB, clock: Clock, character_id: str, user_id: int) -> str
# 簽名不變。內部：子行程以 bootstrap（stdin 傳入程式碼）先裝 audit hook（擋沙盒外檔案/網路/子行程/ctypes）；POSIX rlimit、Windows Job Object；
# cfg.pyeval.max_code_chars/memory_mb/allow_network/allow_subprocess。audit hook 是安全網，不是安全邊界。
# companion/backup.py：backup_loop(cfg) / backup_now(cfg) / list_backups / restore_sync；app.py --restore FILE --yes
# 子程序 `sys.executable -I -c`，env 清空(只留 SYSTEMROOT/PATH 之類必要的)，cwd=sandbox，逾時殺掉，輸出截斷，寫 tool_log
```
`app.py`：`--check`、`--chat <char_id>`（可加 `--seed N --clock-speed X`）、`--reembed`、預設正式啟動；
bootstrap（版本檢查→load_dotenv→缺套件且 AUTO_INSTALL=1 則 pip install 後 `os.execv` 重啟）後，呼叫
`companion.runtime.build_context(cfg_overrides) -> AppContext`、`companion.runtime.run_discord(ctx)`、`companion.console.run_chat(ctx, char_id)`、`companion.runtime.run_check(ctx)`、`companion.runtime.reembed(ctx)`（這些由 E 實作）。

## B. state（`state/engine.py relationship.py schedule.py appraisal.py`）
```python
class StateEngine:
    def __init__(self, db, clock, rng, sched)           # sched: Scheduler，用來取晝夜/活動基準
    async def get(self, char: Obj) -> CharacterState    # 惰性用 OU 精確解推進到 now 並寫回；無資料則依 temperament 初始化
    async def apply_impact(self, char, valence: float, intensity: float, energy_cost: float = 0.0) -> CharacterState
    async def tick(self, char) -> CharacterState        # 背景 5 分鐘 tick
    @staticmethod
    def ou_step(x0, mu, theta, sigma, dt_hours, rng) -> float   # 純函式，精確解
def describe_state(state: CharacterState, rel: Relationship) -> str   # 自然語言：「你有點累，心情不錯，有點想他」（不含數字）
class RelationshipStore:
    def __init__(self, db, clock)
    async def get(self, char_id: str, user_id: int) -> Relationship          # 不存在則建立
    async def on_interaction(self, char: Obj, user_id: int, appraisal: Appraisal) -> Relationship  # 每日上限、longing 歸零、msg_count++、更新 stage
    async def update_longing(self, char: Obj, user_id: int) -> Relationship  # 依隔多久與 attachment 累積
    async def users_with_dm(self, char_id: str) -> list[Relationship]        # dm_channel_id 不為空者
    async def set_dm_channel(self, char_id, user_id, channel_id) -> None
    def describe(self, char: Obj, rel: Relationship) -> str                  # 關係的自然語言描述
class Scheduler:
    def __init__(self, db, clock, rng_factory)          # rng_factory(seed:str)->Random，每日計畫用 hash(角色,日期) 當 seed
    async def plan_for(self, char: Obj, date_str: str) -> dict
    async def current_activity(self, char: Obj, at: float|None = None) -> Activity
    async def today_events(self, char: Obj) -> list[str]
    def baseline(self, char: Obj, at: float) -> tuple[float, float, float]   # (mood_mu, energy_mu, social_mu) 含晝夜節律，同步
# appraisal.py
async def appraise(llm, char: Obj, *, state: CharacterState, rel: Relationship, activity: Activity,
                   recent: list[dict], batch_text: str) -> Appraisal
# recent = [{"role": "user|assistant", "name": str, "content": str}, ...] 最近 4 則；失敗時回預設 Appraisal(reply_need="normal")
```

## C. memory（`memory/__init__.py store.py retrieve.py extract.py profile.py diary.py`）
`memory/__init__.py` 匯出 `MemorySystem`：
```python
class MemorySystem:
    def __init__(self, db, llm, clock, rng, cfg)
    async def start(self) -> None                       # 載入 numpy 快取、啟動背景 worker
    async def stop(self) -> None
    async def recall(self, char: Obj, user_id: int, query: str, *, in_guild: bool, k: int | None = None) -> list[str]
        # 回傳已格式化行，如「三週前：她說最近胃食道逆流，醫生交代不能喝咖啡」；in_guild 時排除 private 與 superseded；低於門檻不回；更新 access_count
    async def profile(self, char: Obj, user_id: int) -> str          # 核心潛意識檔（無則 ""）
    async def latest_diary(self, char: Obj, user_id: int) -> str
    async def due_followups(self, char: Obj, user_id: int) -> list[dict]   # [{"id","question"}]，due_at<=now 且未完成
    async def mark_followup_done(self, memory_id: int) -> None
    async def note_message(self, char: Obj, user_id: int, scope_key: str) -> None   # 檢查觸發條件(累積N則/閒置/睡前)，只丟進背景佇列，立即返回
    async def run_nightly(self, char: Obj, user_id: int) -> None     # 核心檔重寫 + 當日日記 +（週日）週回憶錄
    async def list_memories(self, char_id: str, user_id: int, limit: int = 30) -> list[dict]   # [{"id","content","category","importance","created_at"}]
    async def forget(self, char_id: str, user_id: int, memory_id: int) -> bool
    async def forget_all(self, char_id: str, user_id: int) -> int
    # --- v4：記憶更正 / 編輯 / 稽核（相容擴充）
    def correct_async(self, char: Obj, user_id: int, user_text: str, hint: str = "", *, in_guild: bool = False)  # 背景；用本輪 recall 命中 + 再檢索，交給 extractor.correct
    async def edit_memory(self, char_id: str, user_id: int, memory_id: int, new_content: str, *, any_user: bool = False) -> int | None
        # 新增 importance=4、source='user_edit' 的記憶並 supersede 舊的 + 稽核 EDIT；<=200 字，空/過長 raise ValueError；非本人/已被取代回 None（any_user=True 給 owner）
    async def get_memory(self, char_id: str, user_id: int, memory_id: int, *, any_user: bool = False) -> dict | None
    async def memory_history(self, char_id: str, user_id: int, memory_id: int, *, any_user: bool = False) -> list[dict]   # memory_audit 的版本鏈紀錄，舊→新
# memory/extract.py：Extractor.correct(char, user_id, user_text, recalled_context: list[{"id","content"}]) -> {"action": UPDATE|DELETE|NONE, "target_id", "new_id"}
#   只接受 recalled_context 內且屬於該使用者、未被取代的 id；confidence < memory.correction_min_confidence、new_content 空或 >200 字 → NONE；
#   UPDATE = 新增(source='correction') + supersede；DELETE = superseded_by=-1（軟刪除，無替代者）；private 不會被降級。
    async def reembed_all(self) -> int
async def log_message(db, clock, *, character_id, guild_id, channel_id, author_id, role, content, discord_msg_id, scope_key) -> int   # 在 memory/store.py，寫 messages
async def recent_messages(db, character_id: str, scope_key: str, limit: int) -> list[dict]       # 舊→新，欄位含 role/author_id/content/created_at
```
提取/合併用 `llm.chat_json(..., reasoning=reasoning_for(cfg,"extraction"))`；提取結果寫入前一律 `llm.embed`；只提煉白名單者(author_id 在 messages 中 role='user')的訊息；
合併判斷 ADD/DUPLICATE/UPDATE/CONTRADICT；舊記憶只標 `superseded_by`。

## D. behavior / prompt / pipeline（`behavior/*.py prompt/builder.py prompt/templates/* pipeline.py`）
```python
# behavior/postprocess.py（同步純函式，所有機率用傳入的 rng）
def postprocess(text: str, *, plan: str, char: Obj, state: CharacterState, rel: Relationship,
                rng, cfg: Obj, truncated: bool = False) -> list[str]   # 回傳氣泡列表
# 確定性僅四項：OpenCC s2twp、截斷裁到完整句、氣泡數/字數安全上限(計畫值×cfg.behavior.safe_cap_mult)、標題與編號清單改寫；
# 其餘習慣(去句號/收斂驚嘆號/加～/切氣泡/哈哈長度)皆為 char.texting_habits 機率×狀態；絕不刪「我是AI」之類內容。
PLAN_LIMITS = {"short": (1, 15), "normal": (2, 25), "deep": (4, 100)}   # (氣泡數, 每泡字數或總字數說明)
# behavior/typing.py
def typing_delay(text: str, char: Obj, state: CharacterState, rng) -> float
def maybe_typo(text: str, char: Obj, state: CharacterState, rng) -> tuple[str, str] | None   # (有錯字版, 正確版)
def addendum_delay(rng) -> float                                    # 20~60 秒
# behavior/decide.py
def reply_delay(activity: Activity, state: CharacterState, rel: Relationship, appraisal: Appraisal, rng, cfg) -> float | None   # None=睡覺中需延後到 activity.wake_at；distress>=0.7 一律短延遲
def chime_in_probability(char, state, rel, text: str, minutes_since_last: float, cfg) -> float
def proactive_score(state, rel, activity, local_hour: int, quiet: tuple[str,str], cfg) -> float
def pick_proactive_kind(char, rel, activity, rng, has_followup: bool, has_event: bool) -> str   # good_morning|good_night|follow_up|share_life|miss_you
def plan_reply_timing(activity, state, rel, appraisal, rng, cfg, context: dict | None = None) -> Timing
# Timing(mode: now|soon|late|very_late（內部另有 "sleep"=睡覺中走 wake_reply）, delay_s, seen_marker: bool, ack: 'react'|'short_ack'|None, forced, reasons, probs)
# context（皆選用）：char, local_hour, heat_gap_s(距角色上一則訊息秒數), silence_s, last_assistant_question, batch_text, late_today, since_last_late_s, force, continuous
# 硬規則：distress/情緒/深談/明確問句/needs_tool/思念高的第一則/owner 指令 → 只會 now/soon；角色最後一則訊息在 behavior.timing.continuous_window_min 內 → 絕不 late/very_late。
# cfg 沒有 behavior.timing 區塊時 pipeline 仍用舊的 reply_delay（永不晚回）。
# behavior/debounce.py
class Debouncer:
    def __init__(self, clock, window_s: float)
    async def submit(self, key: str, msg: Msg, on_batch)   # 同 key 在 window 內連發合併；on_batch(list[Msg]) 以 asyncio task 觸發；新訊息到達時重置計時
# prompt/builder.py
def build_chat_messages(*, cfg, char, user_name: str, profile: str, memories: list[str], diary: str,
                        followups: list[str], state_desc: str, rel_desc: str, activity: Activity,
                        today_events: list[str], now_local: datetime, plan: str, hints: list[str],
                        history: list[dict], batch_text: str, in_guild: bool, tool_enabled: bool) -> list[dict]
# 靜態在前（人設/規則）→ 動態在後；history 為 [{"role","name","content"}]；規則含「禁止提及記憶/紀錄」「被認真問是否AI不否認」「危機時溫柔關心並附 safety.crisis_resources」
# pipeline.py
class Pipeline:
    def __init__(self, ctx: AppContext)
    async def respond(self, char: Obj, batch: list[Msg], sender: Sender) -> None      # 完整流程；睡覺中則寫 scheduled_actions(wake_reply) 後返回
    async def proactive(self, char: Obj, user_id: int, kind: str, sender: Sender) -> None
    async def maybe_chime_in(self, char: Obj, batch: list[Msg], sender: Sender) -> bool  # 兩關判斷，通過則回覆並回 True
    async def run_scheduled(self, char: Obj, action: dict, sender: Sender) -> None       # scheduled_actions 到期執行（wake_reply/follow_up）
    async def tick_proactive(self, char: Obj, make_sender) -> None                       # 每 5 分鐘：對每個有 DM 的使用者算 proactive_score 並決定是否發；make_sender(user_id)->Sender
```
scheduled_actions kinds：`wake_reply`、`follow_up`/`proactive`，以及新的 `late_reply`：
payload = {channel_id, guild_id, msgs:[asdict(Msg)], reply_to(原訊息 discord id), appraisal:{reply_need,intensity,user_emotion,distress_level},
timing:{mode(late|very_late), delay_s, scheduled_at}, seen_marker, last_msg_ts}；due_at = 收到時間 + delay。
同 (character, channel, user) 只會有一列 pending 的 late_reply，後續訊息併入 msgs（連續聊天/急迫則 due_at 提前到 now+15~45s）；
狀態可為 pending/running/done/failed/expired/merged（merged = 被緊急訊息接手或併進 wake_reply）。到期時走完整 `_respond(mode="late")`（appraisal/記憶/狀態當下重算，附「晚回」提示）。
逾 `min(behavior.timing.stale_drop_hours, behavior.catchup_max_hours)` 靜默 expired；`ctx.paused` 時 `process_due_actions` 不處理任何到期動作。
decision_log 新增：`timing`、`late_reply_scheduled`、`late_reply_merged`、`late_reply_takeover`。owner 指令 `/debug timing` 顯示最近 10 筆 timing。
pipeline 內寫入 messages 用 `memory.store.log_message`；非白名單者的訊息僅作 history（role='other'），不提煉；
上下文含非白名單者訊息時不附 pyeval；pyeval 工具迴圈最多 `cfg.pyeval.max_tool_calls_per_turn` 次。

## E. discord / runtime（`bot.py commands.py runtime.py console.py`）
```python
# runtime.py
async def build_context(overrides: dict | None = None, *, seed: int | None = None, clock_speed: float = 1.0) -> AppContext   # 建 DB/LLM/Access/State/Memory/Pipeline，載入角色
async def run_discord(ctx: AppContext) -> None      # 每角色一個 CharacterBot；supervisor 指數退避重啟；背景任務：state tick(5分)、proactive tick、scheduled_actions 輪詢(30秒)、nightly(角色入睡時)；SIGTERM/Ctrl+C 優雅關閉
async def run_check(ctx) -> int                      # 驗證設定/API key/模型 ID(GET /models 與 /embeddings/models)/各 token 格式；回 exit code
async def reembed(ctx) -> None
# bot.py
class CharacterBot(discord.Client):   # intents: message_content, dm_messages, guilds, messages, reactions；忽略所有 bot 作者；
    # on_message: access.may_trigger → 非白名單訊息只 log_message(role='other')；白名單者：判斷 mentioned(@/回覆bot/叫別名/DM) → Debouncer → pipeline.respond；
    # 伺服器未被叫且頻道在 channel_config.chime_in_allowed → pipeline.maybe_chime_in；on_typing 延長 debounce；presence 隨 Activity 更新；記錄 dm_channel_id
class DiscordSender:                   # 實作 types.Sender（typing context、send、edit、add_reaction、interrupted 旗標）
# commands.py：register(bot, ctx, char)，app_commands：/settings /memory(list|show|edit|history|forget|forget-all) 及 owner 專用 /allow /admin(channel,reload,pause,backup now|list) /debug(state|tools|cost)，owner 以 ctx.access.is_owner 檢查，回覆 ephemeral
# console.py
async def run_chat(ctx, char_id: str) -> None      # 終端機對話：以 OWNER_ID（或 0）為使用者，用 ConsoleSender 實作 Sender（印出氣泡與 typing 秒數），完整走 pipeline
```

## 網路工具（companion/tools/web.py、registry.py）
`web.web_search(query,n,cfg)`（別名 `bing_search`；`web.search_engines` 順序，預設 bing→duckduckgo）、`web.fetch_url(url,cfg)`、`web.read_document(source,cfg,db=None)`；皆不 raise，回 dict/list（失敗帶 `error`）。
`registry.tool_specs(cfg, enabled:set[str])`、`registry.execute_tool(name,args,*,ctx,char,user_id,batch_files)->str`；外部內容以 `<網頁內容 來源=…>` 包裝。`Appraisal.tool_kinds`（calc|search|fetch|document；`needs_tool = bool(tool_kinds)`）、`Msg.files`（附件引用 f1…）。每日上限以 `tool_log` 滾動 24h 計；不改 schema。

## 人味功能（schema v5：劇情弧 / 特殊日子 / 吵架張力 / 刪改訊息）
**資料表/欄位（schema_version 5；migration 以數字順序執行，ALTER 重複欄位會被略過）**
- `story_arcs(id PK, character_id, arc_id, started_at, phase_idx, phase_started_at, ended_at)`：進行中 = `ended_at IS NULL`，每角色最多一列。
- `relationships.tension REAL DEFAULT 0`、`relationships.tension_at REAL`（0..1 吵架張力與上次更新時間；讀取時依半衰期衰減）。
- `user_settings.birthday TEXT`（`MM-DD`，`/settings birthday`）。
- `messages.deleted_at REAL NULL`（使用者收回訊息的時間；`privacy.purge_deleted_messages` 為 true 時 content 改 `[已刪除]` 且 `extracted=1`）。
- kv 鍵：`arcroll:<char>`（當日是否擲過）、`arc_crisis:<char>`、`sd:<char>:<user>:<key>`（特殊日子已送出）、`tensionrise:<char>:<user>`（每日上升額度）、`tension_neglect:<char>:<user>`、`tension_promise:<memory_id>`、`msgedit:<discord_msg_id>`、`edithint:<char>:<user>`。
- decision_log 新 decision：`tension`、`msg_deleted`、`msg_edited`、`notice`、`proactive_sent:special_day`。

**型別**：`Relationship.tension: float = 0.0`（pipeline 會寫入「有效值」，distress>=0.5 時為 0）；`Appraisal.directed_hostility: float = 0.0`、`Appraisal.apology: bool = False`（appraisal JSON schema 新增這兩欄，缺省向下相容）；`AppContext.arcs / special_days / tension`（皆可為 None = 功能關閉）。

```python
# state/arcs.py
class ArcManager:
    def __init__(self, db, clock, rng_factory, enabled=True)
    async def current_arc(self, char, *, blocked=False) -> dict|None   # {arc_id,text,phase_idx,phase_text,effects,availability_mult,mention_prob,day_index,total_days,...}
    async def advance(self, char, *, blocked=False) -> dict|None       # 冪等；每本地日只擲一次（seed = "arc:<char>:<date>"）；24h 內有危機不開新弧
    async def note_crisis(self, char_id) -> None
    async def force_start(self, char, arc_id) -> dict|None             # 除錯/測試
    def cached_arc(char_id) / cached_effects(char_id) / cached_availability_mult(char_id)   # 同步，供 Scheduler.baseline 使用
def templates(char) -> list[dict]; def mention_hint(arc) -> str; async def arc_diary_context(db, char, now) -> str
# Scheduler.arcs（選用）：current_activity 乘上 availability_mult、baseline 加上階段 effects、today_events 附加「（這幾天）…」
# state/calendar.py
class SpecialDays:
    def __init__(self, db, clock, cfg=None, enabled=True)
    async def due(self, char, user_id, now=None, *, include_sent=False) -> list[{kind: birthday|anniversary|holiday, text, key, [name]}]
    async def today(self, char, user_id, now=None) -> list   # = due(include_sent=True)，聊天提示用
    async def mark_sent(self, char, user_id, key) -> None    # 每個 key（含日期）一天一次
    async def birthday_of(char_id, user_id) -> 'MM-DD'|None  # user_settings.birthday 優先，其次記憶中含「生日」者
def holidays_on(date) -> [(名稱, 描述)]; LUNAR（2026–2035 農曆節日國曆日期表）; should_greet_now(...)
# state/quarrel.py
class TensionEngine:
    def __init__(self, db, clock, cfg=None, enabled=None)
    async def current(self, char, user_id) -> float; async def set(...); async def bump(...)
    async def on_appraisal(self, char, user_id, appraisal, text="") -> TensionUpdate(before, after, event, effective)
    async def check_neglect(self, char, user_id) -> bool; async def check_broken_promises(self, char, user_id) -> int
def effective(tension, distress) -> float   # distress>=0.5 → 0（安全覆寫）
# behavior/human.py：HumanMixin（Pipeline 繼承）
#   handle_deleted(char, channel_id, discord_msg_id, sender) / handle_edited(char, channel_id, discord_msg_id, new_content, sender) -> 結果標籤
#   maybe_notice(char, kind: delete|edit, msg, sender, *, sensitive) -> 'noticed'|原因；notice(char, kind, msg, sender) -> bool（不呼叫 appraisal；優先用角色 yaml notice_phrases）
# decide.pick_proactive_kind(..., has_special_day=False, tension=0.0)；KINDS 新增 special_day
# decide.timing_probs：context["tension"] 對「晚回」機率做溫和倍率（forced 與連續對話硬規則優先）
```
角色 yaml 新欄位：`arcs:`（範本見 `characters/_template.yaml`）、`notice_phrases: {delete: [...], edit: [...]}`、`temperament.grudge`（0..1，預設 0.4）、`temperament.curiosity`（0..1，預設 0.5）。
bot.py：`on_message_delete / on_raw_message_delete / on_message_edit / on_raw_message_edit`（cached 與 raw 以同一路徑去重）→ `CharacterBot.handle_human_event(kind, channel_id, msg_id, new_content)`。
commands.py：`/settings birthday:MM-DD`、`/debug tension`、`/debug arc`、`/admin tension user:<User> [value:0~1]`。


## v7 增補（更多狀態 / 事件庫 / 額度）
- DB v7：`character_state.extra_json`（10 個新狀態 JSON）、`allow_users.daily_quota`（NULL = 預設，0 = 不限）。
- `CharacterState` 新欄位（0..1）：hunger sleepiness sickness stress anxiety irritability excitement loneliness boredom focus。
- `StateEngine`：`baseline_all(char, at)`、`extra_baseline(char, at)`、`apply_interaction(char, appraisal)`、`last_interaction(cid)`；`engine.notable_states(state)` 給提示詞。
- `Scheduler(db, clock, rng_factory, *, events_path=None, max_events_per_day=4, event_rate=1.0)`；同步方法 `event_effects(char, at) -> dict`、`active_events(char, at)`；`Activity.status` = 事件的 Discord 狀態。
- 事件格式（`characters/_events.yaml` 與角色 `schedule.random_events`）：id text prob window effects status show_when_sleeping tags days months excludes；角色鍵 `event_tags` `event_rate` `shared_events`。
- `Access`：`quota_for` `set_quota` `used_today` `over_quota` `remaining_today` `consume(uid, msg_id, char_id)` `user_stats`；`Access(cfg, db, owner_id, clock=None)`。
- `decide.pick_proactive_kind(..., state=None)`。

## v8 增補（防重複 / 共同回憶 / 再加 10 個狀態；DB 版本不變，仍是 v7）
- `CharacterState` 再加（0..1）：soreness chilly sweaty relaxed playful shy touched proud curious insecure；一樣存在 `extra_json`，舊資料缺的鍵由基準線補上。temperament 新鍵：playfulness shyness insecurity cold_sensitivity heat_sensitivity。
- `behavior/repetition.py`（純函式）：`style_hint` `mark_told` `told_states` `is_repeat` `asked_to_repeat`。HumanMixin：`_own_rows` `_repeat_hints` `_recent_proactive_hint` `_retry_if_repeat`。只讀同一個 scope_key 的角色訊息。
- `memory/milestones.py`：`milestone_days(cfg)`、`gather(db, char_id, user_id, *, first, now, tz) -> list[str]`（只取該使用者、sensitivity=normal、未被取代的記憶）。
- 回覆計畫新增 `letter`（5 泡、共 160 字；只用在共同回憶）。
- `engine.presence_status(state, prev="")`；`CharacterBot.state_status(activity)`、`set_presence(activity, state_label="")`。
- decision_log 新增：`repeat_retry`、`repeat_retry_failed`。

## v9 增補（提醒；DB 版本不變，仍是 v7）
- `scheduled_actions(kind='reminder')`：payload `{text, repeat, tz, guild_id, src_msg, name, created_at, orig_due, attempts, sent_at, last_text}`；repeat 為 `""|daily|weekly:0,2|monthly:5|yearly:12-25`。送達前一直是 pending。`process_due_actions` 不處理它，由 `runtime.reminder_loop` 每 5 秒輪詢。
- `companion/reminders.py`：純函式（`parse_when`、`settle`、`next_at`、`when_label`…）與 `ReminderBook(db, clock)`。
- `behavior/reminding.py`：RemindMixin（Pipeline 繼承）`take_reminders(char, batch, sender)`（bot 在排隊等回覆鎖之前呼叫；同一批以 `Msg.reminders_taken` 只處理一次）、`deliver_reminder(char, row, sender, *, to_dm=False) -> 結果標籤`。
- kv：`remnote:<char>:<uid>:<channel>`（還沒跟對方講的結果）、`remask:…`（在等對方說時間）。decision_log 不寫提醒內容。
- `DiscordSender.ping_user_id`（下一則訊息標註此人）、`refresh_member(guild_id)`。
- `Pipeline._wait_reply`：回覆前的等待，對方又傳新訊息就立刻結束。

## v10 增補（角色交集 / 真實天氣 / 自然收尾 / 心事 / 溫和關心 / 吃醋 / 開發者指令；DB 版本不變，仍是 v7）
- `state/crossover.py`：`load_crossovers(path)`、`pick_for_day(library, date, rng_factory, day_ok, rate)`；只用日期當種子，所有角色算出同一份。事件選填 `details`（槽位 → 候選值），`pick_details(ev, date)` 以「事件 id + 日期」固定種子抽、`details_note(ev, date, at_hour)` 產生提示詞說明，由 `Scheduler.today_events` 接在交集事件後面（沒 details 時提示詞不變）。每日計畫多一個鍵 `cross`（有 = 算過了，舊計畫讀到時補上），事件 `src="cross"`、id 前綴 `x_`。`Scheduler(..., crossovers=None, crossover_rate=1.0)`。
- `state/weather.py`：`Weather.from_config(cfg, clock)`、`refresh()`、`loop()`；同步查詢 `temp_at` `matches(kind, at)` `first_match` `rain_soon` `describe`。不知道一律回 None／空字串。`ctx.weather = sched.weather`（可為 None）。事件的 `weather` 鍵由 `Scheduler._settle_weather` 定案，寫回計畫的 `wx: true|false`，定案後不變。
- `behavior/life.py`：LifeMixin（Pipeline 繼承）。`_life_hints(...) -> (提示, meta)` 一輪最多一件；`_life_sent` 在真的送出後才記錄。對方難過、吵架中、道歉、伺服器裡一律不做。`force_life(char_id, uid, kind)`。
- 心事：角色 yaml `secrets: [{id, when: {trust, familiarity, stage}, surface, text, keys}]`。沒解鎖時模型只看得到 surface；伺服器的提示詞完全不含心事。
- `Msg.talking_to`（在跟哪個別的角色說話）、`AppContext.bot_ids`（bot 帳號 id → 角色 id）、`_respond(..., chime_hint="")`。
- kv：`wind:<char>:<uid>`、`secret:<char>:<uid>`、`wxhint:<char>:<uid>`（forget-all 會清）、`care:<uid>`、`jealous:<uid>`（只有時間，所有角色共用）。
- decision_log 新增：`life_wind_down` `life_care` `life_weather` `secret_told` `secret_not_yet` `jealous`（都不含對話內容）。
- `dev_tools.py`：`/dev`、`/debug weather|crossover|secrets|care|log|prompt` 的實作；`commands.py` 只做註冊與 owner 檢查。`Pipeline._last_prompt` 只留在記憶體。

## v11 增補（新聞 / 每人城市天氣 / pyeval 名單 / 名字誤判；DB 版本不變）
- `state/news.py`：`News.from_config(cfg, clock)`、`refresh()`、`loop()`、`headlines(n)`、`seen_today(char, date, interests)`；純函式 `parse_rss`、`light`、`talks_about_news`。`ctx.news`（可為 None）。
- `state/weather.py`：`geocode(name) -> {name, label, lat, lon} | None`、`WeatherPool(clock).get(lat, lon, place) -> Weather | None`（用到才抓，同座標共用）。`ctx.weather_pool`。
- kv：`city:<uid>`（/settings city 設定，forget-all 不會清，它是設定不是記憶）。
- LifeMixin 新增 `_news_line(char)`、`_news_hint(text)`、`_user_weather(uid)`、`_rain_source(uid)`、`_user_weather_line(uid)`（只在私訊）。
- Pipeline `_pyeval_users_ok(history, batch)`：owner 或 `pyeval.allow_users`；不符合時只拿掉 pyeval，其他工具照常。
- 角色 yaml 選填 `name_false_hits`；`bot.alias_hit(content, names, ignore=())`、`bot.name_hit(content, char)`；`_talking_to` 只算 `ctx.bot_ids` 裡有上線的角色。
- `reminders`：英文完整星期（on friday、next monday、this tuesday）；「三點水」「兩點一線」不是時間。

## v12 增補（猶豫 / 漏看 / 學說話 / 作息 / 記憶模糊 / 主見 / 被敷衍；DB 版本不變）
- `Pipeline` 多繼承 `HesitateMixin`（behavior/hesitate.py）、`MimicMixin`（behavior/mimic.py）、`OverlookMixin`（behavior/overlook.py）、`RhythmMixin`（state/user_rhythm.py）；`HumanMixin` 繼承 `OpinionMixin`（behavior/opinion.py）。都不呼叫模型。
- Sender 選用 `async def delete(msg_id)`（DiscordSender 有實作）；沒有時刪除重傳退回 edit、害羞收回不做。
- `_send_bubbles(..., rel=None, appraisal=None, batch_text="")`：有 rel 才會猶豫、收回、依熟悉度選錯字改法；沒給（提醒）完全照舊。收回的氣泡在 messages 留內容並標 `deleted_at`，`_load_history` 經 `retracted_view` 顯示成「（你傳了又收回：…）」。
- none/react 路徑呼叫 `_ghost_typing`；`retract_hints(history)`。
- 漏看：`_overlook_pick` 回傳 (看得到的 batch, 漏看的)；只重建 batch_text，batch 本身、appraisal、timing 用完整的。`_load_history` 排除 `_overlook_hidden_ids`；送出後 `_overlook_sent` 記到 kv `overlook:<char>:<scope>`；`_overlook_hints` 之後提醒補一句。
- 學說話：`_mimic_hints(char, uid, rel, appraisal, mode, in_guild)`、`_mimic_post(char, uid, rel, appraisal=None)` 傳給 `postprocess(..., casual=, habits=)`；kv `mimic:<char>:<uid>`。postprocess 的 `casualness()` 依熟悉度平滑變化，casual=0 時輸出與亂數抽取完全不變。
- 作息：`_rhythm_hint(char, uid, in_guild, now_local, at_ts=, rel=, appraisal=)`（只在私訊）、`_rhythm_mult(uid, now_ts, tz=, char=)` 乘在主動訊息的 λ、`_rhythm_kind(...)` 調整早安/晚安；kv `rhythm:<char>:<uid>`；`rhythm_describe(uid, char=)`。
- 記憶模糊：`MemorySystem.recall` 改用 `Retriever.render(char_id, hits)`（clear / vague / fuzzy；依角色、記憶 id、當地日期決定，同一天只會變清楚）；`fuzzy.sharpen_lines(lines)` 在 distress ≥ 0.5 時拿掉模糊標記；`Retriever.haze_report(char_id, uid)`。
- 主見：角色 yaml `opinions:`（字串或 `{text, keys}`）、`temperament.assertiveness`；靜態提示詞加「你的喜好和看法」；appraisal 多 `seeks_agreement`、`opinion_topic`（以屬性掛在 Appraisal 上，讀取用 getattr）。kv `opinion:<char>:<uid>`。
- 被敷衍：`TensionEngine.check_brushoff`，經 `_tension_update` 呼叫；上限 `BRUSHOFF_CEILING = 0.25`；kv `tension_brushoff:<char>:<uid>`。
- 角色 yaml 新增選填：`temperament.mimicry`、`texting_habits.casual`、`texting_habits.mimic_avoid`、`texting_habits.hesitate`、`texting_habits.unsend_phrases`。
- decision_log 新增：`ghost_typing`、`hesitate_pause`、`typo_fix`、`unsend`、`unsend_failed`、`overlook`、`overlook_noticed`、`overlook_cleared`、`overlook_expired`、`mimic_adopt`、`mimic_fade`、`rhythm_hint`、`opinion`、`brushoff`；`proactive_trigger` 多 `rhythm`。
- 指令：`/debug human part:<hesitate|overlook|mimic|rhythm|memory|opinion>`、`/dev human kind:<ghost|pause|unsend|edit|resend|star|leave|overlook>`（dev_tools `human_text`、`force_human`）。
