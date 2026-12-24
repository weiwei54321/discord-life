# discord life：陪伴型 Discord Bot

多角色、有情緒與作息、有長期記憶的 Discord 陪伴 AI。模型走 OpenRouter。

## 設定
1. 到 Discord Developer Portal 為每個角色建立一個 Application → Bot，開啟 **Message Content Intent**，複製 token，邀請進你的伺服器。
2. 複製環境變數範本：Windows 用 `copy .env.example .env`，macOS / Linux 用 `cp .env.example .env`；然後填入 `OPENROUTER_API_KEY`、`OWNER_ID`（你的 Discord 使用者 ID）、各角色 `TOKEN_*`。建議在 OpenRouter 設花費上限。
3. 角色在 `characters/*.yaml`（範本 `_template.yaml`），模型、參數、預算在 `config.yaml`。
4. 白名單：把你的伺服器 ID 加進 `config.yaml` 的 `access.allow_guilds`（owner 永遠允許），其他人用 `/allow user add`；或用 `/allow role add`（`access.allow_roles`）讓伺服器裡有某個身分組的人都能聊（只在白名單伺服器有效，私訊不適用）。

## 執行
```
python app.py --check          # 檢查設定、金鑰、模型 ID、token
python app.py --chat xiaoyu    # 終端機對話，不連 Discord（可加 --seed 1 --clock-speed 60）
python app.py                  # 正式啟動所有角色
python app.py --reembed        # 換 embedding 模型後重算向量
```
VPS 只要有 Python：`AUTO_INSTALL=1` 時 `app.py` 會自動 `pip install -r requirements.txt`。

> **`AUTO_INSTALL=1` 的供應鏈風險**：它會在啟動時以目前使用者（甚至 `--user` 重試）的權限，從 PyPI 自動下載並執行套件的安裝程式碼，等於把「PyPI 上這些套件與它們的相依套件」都當成可信任。若某個套件被劫持、或有人搶註相似名稱，惡意程式碼就會在你的機器上執行，並讀得到 `.env` 裡的 token 與 API key。建議：平常保持 `AUTO_INSTALL=0`；在虛擬環境（`python -m venv .venv`）裡手動 `pip install -r requirements.txt`，裝完用 `pip freeze > requirements.lock` 鎖住實際版本，之後用 lock 檔重建；定期跑 `pip-audit` 檢查已知漏洞。`requirements.txt` 已設上下限（下限含已知漏洞的修補版，例如 `pypdf>=7.2.0`、`Pillow>=13.0`；上限擋住下一個大版本）。

## 測試
`python -m pytest -q`（不連網路）。

## 注意
- pyeval 會執行模型寫的 Python，不審查程式碼，所以**預設關閉**（`config.yaml` 的 `pyeval.enabled`）；開了也只給 bot owner 和 `pyeval.allow_users` 裡的人用（伺服器裡這一輪看得到的每個人都要在名單上）。已加上 audit hook 等防護（見下方「安全」），但那只是防意外的安全網，**不是安全邊界**。請限制白名單、設 OpenRouter 花費上限，備份見下方「備份與還原」。
- 對話以明文存在 `data/companion.db`。
- **隱私與使用須知**：存了哪些資料、會送到 OpenRouter 與模型供應商、保存多久（含備份最多約 5 週）、怎麼查看與刪除、未滿 18 歲不建議使用、角色是 AI 不能取代專業心理協助、緊急時撥 110／119 或 1925／1995／1980——都寫在 [PRIVACY.md](PRIVACY.md)。使用者也可以用 `/privacy` 看摘要。架 bot 的人請在把朋友加進白名單前先讓他們看過。
- 設計想法、實驗數據與限制見 [research/README.md](research/README.md)。

## 常用設定速覽（`config.yaml`）
- **模型**：`models.chat` 主模型；`models.chat_fallback` 備援模型——主模型回 4xx「模型不存在／下架」時自動改用它重試一次（留空 = 不備援）。
- **花費**（`budget:`）：所有呼叫（含回覆、看圖、embed）都計入每日花費；OpenRouter 沒回傳花費時，用 token 數 × `est_cost_per_1k_tokens`（embed 用 `est_embed_cost_per_1k_tokens`）估。用到 `soft_ratio` 先停插話與主動訊息；超過 `daily_budget_usd` 停背景呼叫（記憶提煉、日記…），角色回覆改成**省錢模式**（`over_budget_max_tokens` 的短回覆，可用 `over_budget_model` 換便宜模型），不會全部沉默；超過 `hard_ratio` 倍才連回覆都停。`per_user_daily_usd` 是單一使用者（私訊）每天的上限，超過只對他改用省錢模式（0 = 不限）。
- **隱私**：`access.guild_context_include_others`（預設 false：名單外的人在頻道的發言不記錄、不送第三方）、`privacy.purge_deleted_messages`（預設 true：收回的訊息改成「[已刪除]」）。
- **心事**（`behavior.secrets_enabled`、`secret_gap_days`，內容在角色 yaml 的 `secrets`）：熟到門檻才在私訊慢慢說，一段之間至少隔幾天。
- **學你說話**（`behavior.mimic_*`）：`mimic_enabled` 開關、`mimic_min_familiarity` 熟悉度門檻、`mimic_adopt_days` 學下一個的間隔、`mimic_max_habits` 最多幾個、`mimic_fade_days` 多久沒用就忘。
- **作息**（`behavior.rhythm_*`）：`rhythm_enabled` 從訊息時間學作息、`rhythm_hint_enabled` 晚睡早起關心、`rhythm_greet_enabled` 早安晚安挑時間、`rhythm_sleep_mult` 你在睡時主動訊息的倍率。使用者可用 `/memory rhythm` 查看、清除或停止。
- **主動訊息**：`behavior.proactive_max_per_day`（單一角色每天最多主動找同一人幾則）、`proactive_max_total_per_day`（所有角色合計，偵測到太依賴時減半）；使用者可用 `/settings proactive:關` 關掉。
- **危機資源**（`safety.crisis_resources`）：格式「號碼（名稱）」，預設 1925 安心專線、1995 生命線、1980 張老師，以及緊急 110／119；角色自動附的那一則只取前兩個號碼，其他會寫進提示詞讓角色自然提起。依使用者所在地區修改。

## 角色、狀態與生活事件

**角色（5 位，各自一個 bot 帳號）**：小雨 `xiaoyu`（夜貓插畫家）、阿晴 `ahqing`（早起大學生）、以恆 `yiheng`（後端工程師，冷面會煮飯）、芸姐 `yunjie`（咖啡店店長，溫柔姐姐）、柏宇 `boyu`（碩士生，遊戲宅）。.env 填了 `TOKEN_<ID>` 的才會上線，沒填就略過。彼此認識但不會互聊，記憶各自獨立。

**狀態（23 個，平滑變化）**：心情、精力、社交，加上身體（餓、睏、不舒服）、情緒（壓力、焦慮、煩躁、興奮、寂寞）、無聊、專注，以及痠痛、冷、熱、放鬆、調皮、害羞、感動、得意、好奇、不安。冷熱用真實氣溫算（`config.yaml` 的 `weather`；關掉或抓不到時依月份估）。受作息、三餐（`schedule.meals`）、多久沒人聊、生活事件與對話影響；明顯的狀態（最多 3 個）會以自然語言寫進提示詞，並影響回覆長短、溫度、晚回、插話與主動找人。角色 yaml 的 `temperament` 可調 `appetite`、`sleep_need`、`stress_baseline`、`anxiety_baseline`、`irritability_baseline`、`excitability`、`loneliness_baseline`、`boredom_proneness`、`focus`、`playfulness`、`shyness`、`insecurity`、`cold_sensitivity`、`heat_sensitivity`（都有預設值）。

**生活事件**：共用事件庫 `characters/_events.yaml`（165 種：失眠、感冒、颱風、停電、發薪日…），依角色 yaml 的 `event_tags` 挑適合的；每個角色另有 12～13 個專屬事件（`schedule.random_events`）。每天約 2 件，上限見 `config.yaml` 的 `life`。事件有 `status` 時，Discord 自訂狀態會顯示它（例如「😵 失眠中」），沒有就顯示目前在做的事。

**角色交集**：`characters/_crossovers.yaml`（28 種，有溫馨也有一點小摩擦）。同一件事兩邊都知道，例如以恆晚餐煮多了分給小雨：你問誰都對得上，隔天問也記得；每件事還有一組共享細節（菜色、誰說了什麼、小插曲），用「事件＋日期」固定抽，追問細節兩邊也對得上，沒寫到的就說不記得。角色之間不會真的傳訊息，不花模型費用，也不含任何使用者的事。

**真實天氣**：每小時向 [Open-Meteo](https://open-meteo.com/)（免金鑰、非商業使用免費，資料採 CC BY 4.0）抓一次，只送出設定的經緯度。淋雨、寒流、颱風這類事件要天氣真的對上才會發生；你說要出門而那邊有雨，角色可能順口叫你帶傘。抓不到就當作不知道，不會亂編。
每個人可以用 `/settings city 台中` 設自己的城市：只會把城市名稱送去 Open-Meteo 查一次座標，之後只送座標；「帶傘」改看那個人的城市，私訊裡角色也知道你那邊的天氣（伺服器裡不會提）。沒設的人照 `weather.place` 猜。

**新聞**（`news`）：每 3 小時抓一次新聞標題（預設 Google 新聞台灣版 RSS，可換成任何 RSS），只抓標題、不抓內文，不花模型費用。你聊到時事時，角色會知道今天看過哪些標題，細節不知道就說不知道或去搜尋；每個角色每天也可能滑到一則輕鬆的新聞，想到才聊（沉重和政治新聞不會拿來閒聊）。另外提示詞會提醒角色：沒聽過的近期事件不要裝懂。新聞版權屬於各家媒體，換來源時請遵守對方的使用條款。

**有自己的生活**（都只是多一句提示，不多呼叫模型；你難過、吵架中或需要幫忙時一律不做）：
- **自然收尾**（`behavior.wind_down_rate`）：你連續回得很短、又沒問問題時，角色可能說要先去做自己的事；等等要上班或睡覺也會先講。三小時最多一次，你又傳來時會記得自己剛說過要走。
- **心事**（角色 yaml 的 `secrets`）：每個角色三段，信任和熟悉到門檻才會在私訊慢慢說，一次一段、至少隔 4 天。沒解鎖前內容不會給模型看，所以套不出來；伺服器裡完全不提。
- **溫和關心**（`behavior.care_enabled`）：連續兩週都聊很多、又常聊到凌晨或常說「只有你」時，三天最多一次順口關心吃飯、睡覺、朋友。不說教、不把人推開，同時不再主動說「想你」，也不吃醋。這只是看聊天習慣，不是心理評估。
- **吃醋**（`behavior.jealous_rate`、`temperament.jealousy`）：在開放插話的頻道，熟的角色看到你跟別的角色聊得開心，偶爾會酸一句。同一個人一天最多一次（所有角色合計），你在講難過的事時絕不會。

**開發者指令**（只有 bot owner 能用）：
| 指令 | 用途 |
|---|---|
| `/dev rel` | 改好感、信任、熟悉、想念（想念會換算成多久沒聊） |
| `/dev state` | 改心情、精力等 23 個狀態，之後會慢慢回到平常值 |
| `/dev event` | 讓一件生活事件或角色交集現在就發生（選單沒跳出來時，直接打關鍵字也行） |
| `/dev trigger` | 下一次回你時一定觸發（睡醒或晚點才回也算）：收尾、心事、關心、帶傘、吃醋 |
| `/dev proactive` | 現在就主動私訊你一則 |
| `/dev secret-reset` | 當作還沒說過任何心事 |
| `/dev human` | 下一次有機會時一定觸發：打了字又不傳、打到一半停一下、害羞收回、四種錯字改法、連發時漏看一則 |
| `/debug weather`、`news`、`crossover`、`secrets`、`care` | 看天氣（含你設定的城市）、最近的新聞標題、接下來的交集、心事進度、聊天習慣 |
| `/debug log` | 最近為什麼回、為什麼不回、觸發了什麼 |
| `/debug human` | 看猶豫和收回的機率、漏看了什麼、學了你哪些說話習慣、你的作息、每筆記憶今天記得多清楚、角色的喜好和最近有沒有唱反調 |
| `/debug prompt` | 上一次回你時實際送給模型的內容（含你們的對話，只給你自己看） |

**白名單額度**：`access.allow_users` 可寫 `{ID: 每日則數}`，或用 `/allow user add user quota`、`/allow user quota user quota`（0 = 不限，-1 = 改回預設）；`access.default_daily_quota` 是預設額度。只有私訊、@、回覆、叫名字才算，午夜重算，owner 不限。超過就不回、不花錢，當天第一則超額訊息加 💤。`/allow user list` 顯示每人額度、今天用量、跟各角色的累計則數與最後上線；使用者自己可用 `/quota` 看剩幾則。

**隱私**：記憶、印象、日記、私訊歷史都按人分開。pyeval 沙盒擋掉直接連資料庫（`sqlite3`、ATTACH）與讀 `data/`、`.env`；伺服器多人聊天時，分不清是誰的事就不記；使用者貼的圖只在原頻道再利用；看圖快取不含傳圖者的文字。

## 除錯總覽：`/debug about`

owner 專用，只有你看得到。`/debug about [user]`（預設是你自己）回一則文字報告加一張圖：
- **數值**：角色的心情／精力／社交、正在做什麼、今日事件與劇情弧；你們的好感／信任／熟悉／想念／張力與關係階段。
- **預估**（假設之後沒有新訊息、不含隨機擾動）：現在傳訊息通常多久回、晚回機率、未來 24 小時回最快的時段與睡覺時間；主動私訊每小時機率與 24 小時預估則數（以及收不到的原因）；伺服器插話機率；記憶筆數、待追問、待整理；今天花費、近 7 天平均與月花費估計。
- **圖表**：未來 24 小時的狀態走勢（含作息）、各時段回覆速度、各時段主動私訊機率、近 14 天每日花費。圖上的文字是英文（VPS 通常沒有中文字型）。

## 看圖（圖片 / GIF / 貼圖 / 伺服器表情）
- 對白名單使用者傳來的媒體，會先交給另一個便宜的視覺模型（`models.vision`，預設 `qwen/qwen4-35b-a3b`）寫成一兩句繁中描述，以 `[圖片：…]`、`[GIF：…]`、`[貼圖「名稱」：…]`、`[表情 :名稱:：…]` 標籤併入訊息；聊天模型本身仍是純文字，不會收到圖片。
- **隱私**：圖片（GIF 會取最多 3 格、縮到最長邊 768px）會送到視覺模型的供應商。非白名單使用者的圖片不會下載、不會送出。
- **成本控制**：以圖片內容的 sha256 快取描述（貼圖/表情以 id），相同圖片不會重複呼叫；每天最多 `vision.max_per_day`（預設 60）次未快取呼叫，每則訊息最多 `max_items_per_message`（預設 4）個；超過上限或失敗時用 `[圖片：（看不清楚）]`。Lottie 貼圖無法解碼，只用貼圖名稱。
- **關閉**：`config.yaml` 設 `vision.enabled: false`。
- **改用跟聊天同一個多模態模型**：把 `models.vision` 設成跟 `models.chat` 一樣的模型 ID（需支援圖片輸入）。
- `python app.py --check` 會驗證視覺模型 ID 與 Pillow。

## 傳圖 / 貼圖 / 表情 / GIF
角色會在適當時機自己傳圖。流程：聊天模型在回覆裡可選擇性地放**一個**標記（`[[表情:名稱]]`、`[[貼圖:名稱]]`、`[[圖庫:id]]`、`[[gif:關鍵字]]`），之後由機率與冷卻閘門決定真的送不送；**不會多一次模型呼叫**。沒通過硬性上限的回合連候選都不會放進 prompt（零額外 token）。標記一律從文字剝掉，不會外洩。

**圖的來源**
1. 伺服器自訂表情與伺服器貼圖（bot 看得到的；私訊也可用白名單伺服器的，`media.dm_custom_emoji`）。
2. 角色圖庫：`media/<角色id>/index.yaml`（見 `media/README.md`，需自行放圖）。
3. Tenor GIF 搜尋：設定環境變數 `TENOR_API_KEY`。**注意**：Google 公告自 2026-01 起不再接受新的 Tenor API client，沒有舊金鑰就取不到；沒金鑰或 API 失敗時靜默略過。
4. 使用者在白名單伺服器貼過的圖（見下）。

**使用者貼的圖（隱私）**
- 只收白名單使用者在白名單伺服器**頻道**貼的圖/GIF/貼圖，私訊永遠不收。Discord 連結會過期，所以會把圖存到 `data/media_store/`。
- 只會在**同一個伺服器**再傳出；視覺判斷為人像或截圖者不收（`media.reuse_user_media_allow_people: true` 才收）；需要視覺模型，`vision.enabled: false` 時不收。
- 使用者可用 `/settings media_reuse:關` 退出（會刪掉他已存的圖）；`/memory forget-all` 也會刪除他的圖；owner 可用 `/media list`、`/media remove <id>`、`/media purge-user <user>`。
- 容量上限 `media.max_store_mb`（預設 200MB），超過以 LRU 淘汰並刪檔。

**頻率**：`media.base_rate`（再乘情緒強度、好感度、回覆長度係數）、`cooldown_min`、`max_per_hour`；不會連續兩次、睡醒補回、求助/危機（distress ≥ 0.5）時不傳。角色可在 yaml 的 `media:` 覆寫。
**關閉**：`config.yaml` 設 `media.enabled: false`（或單一角色 `media.enabled: false`；只關 GIF：`media.tenor.enabled: false`；只關使用者圖：`media.reuse_user_media: false`）。
`python app.py --check` 會列出圖庫缺檔、Tenor 金鑰與使用者圖庫容量。

## 晚回（late reply）
角色有空時也不一定馬上回。每則訊息（debounce 合併後）會依角色狀態抽一個時機：`now`（幾秒~40 秒，最常見）、`soon`（1~5 分鐘）、`late`（8~45 分鐘）、`very_late`（1~3 小時，很少）。精力低、心情差、社交欲低、深夜、對方訊息很輕鬆時偏晚；好感/思念高、對話熱絡、對方剛回答角色的問題時偏快。
晚回時不呼叫模型：寫一列 `scheduled_actions(kind=late_reply)`（重啟不會丟），可能先給個小回應（表情，少數時候是 `reply_style.ack_phrases` 的短句），**不顯示 typing**；到點才走完整回覆流程，並帶「剛剛才有空回」的提示（晚越久越可能自然提一句，不會每次道歉）。晚回期間對方又傳訊息會合併進同一列、一次回完；若對方持續在聊或很急，會提前回。

**硬規則（不是機率）**：distress／情緒低落／深談／明確的問題／需要算數的請求／思念高的第一則私訊／owner 的指令，只會 now/soon。**連續對話絕不晚回**：角色最後一則訊息（含上一次晚回、主動訊息）在 `continuous_window_min`（預設 10）分鐘內，就一定是 now/soon。睡覺時仍走原本的 `wake_reply`。

**設定**（`config.yaml` → `behavior.timing`）：`late_enabled`、`max_late_per_day`（每人每角色）、`late_hours_max`、`min_gap_between_late_min`、`stale_drop_hours`（到期時已過這麼久就丟棄）、`continuous_window_min`。整段刪掉 = 舊行為。
**角色**（yaml `reply_style`）：`promptness`（0~1，1 = 永遠很快）、`late_rate`（基礎晚回機率）、`ack_when_late`、`ack_emojis`、`ack_phrases`。
**讓角色永遠不晚回**：該角色 `reply_style.promptness: 1`，或全域 `behavior.timing.late_enabled: false`。
`/admin pause` 期間到期的晚回維持 pending，恢復後才處理（過久則依 stale 規則丟棄）；`/debug timing`（owner）看最近 10 次時機決定。終端機模式（`--chat`）會輪詢並印出到期的晚回。

## 提醒

直接跟角色說：「明天三點提醒我繳費」「半小時後叫我」「每天早上八點叫我起床」「每個月5號提醒我繳房租」。改時間或取消也用講的（「改四點」「不用提醒了」），剛提醒完說「再十分鐘」會再叫一次。

- **看到 ⏰ 才算記好**，改好也是 ⏰，取消是 🔕。角色睡著或在忙也會馬上記下來，文字回覆會講出時間讓你確認。沒說幾點就會問。
- 在哪裡說就在哪裡提醒；伺服器裡會標註你（只標註你）。伺服器裡不會提到你在私訊交代的提醒。
- 時間以 `/settings` 設的時區為準，沒設就用角色的時區。
- 角色在睡覺、安靜時段、關掉主動訊息、預算用完時都照樣提醒；模型不能用就改用固定句子。
- 程式關著錯過的，`late_max_hours`（預設 72）小時內重開會補送並道歉；重複提醒只補 2 小時內的。送不出去會重試 5 次，伺服器頻道失敗兩次後改私訊（限私訊白名單內的人），最後還是失敗就在下次聊天時說。
- 做不到：「每 30 分鐘」「每兩天」這類間隔提醒、提醒別人。
- 指令：`/remind list`、`/remind cancel`（只看得到自己的）；`/memory forget-all` 會一併刪除提醒。設定在 `config.yaml` 的 `reminders`。

## 網路工具（搜尋 / 讀連結 / 讀文件）
角色可以：**搜尋網路**（`web_search`：先 Bing，失敗再 DuckDuckGo，皆直接解析 HTML，不需 API key）、**讀連結內容**（`fetch_url`）、**讀文件**（`read_document`：txt/md/csv/json/log、PDF、DOCX、xlsx，來源可以是網址或使用者在 Discord 傳的附件）。
- 觸發：情緒評估器判斷需要查（`tool_kinds: search/fetch/document`），或訊息裡有網址／`[檔案：…]` 標籤（不花額外模型費用）。只提供需要的工具；只對白名單使用者、且上下文沒有未授權作者時啟用；主動訊息與插話不使用。
- 附件：白名單使用者傳的 `txt md csv json log py js html xml yaml yml pdf docx xlsx`（≤ `web.max_attachment_bytes`，預設 5MB）會在訊息後加 `[檔案：名稱（引用 f1）]`，模型用 `read_document(ref=f1)` 讀；引用只在該批訊息、該使用者內有效，模型看不到 CDN 網址。非白名單的人傳的附件永遠不會下載。
- 搜尋引擎：`web.search_engines`（預設 `[bing, duckduckgo]`）。Bing 出錯／驗證頁／解析失敗／零結果才換 DuckDuckGo（`html.duckduckgo.com/html/`）；兩個都失敗回「搜尋暫時無法使用」，角色會自然說查不到。結果快取 10 分鐘（只看查詢字串）；`tool_log` 與 `decision_log(web_search)` 會記錄哪個引擎回答。
- **隱私**：查詢字串與網址會從跑 bot 的這台機器（VPS）IP 直接送到 Bing／DuckDuckGo／目標網站。不要讓角色讀你不想外送的內容。
- **脆弱性**：直接解析搜尋頁沒有穩定保證，頁面改版或 IP 被判定為機器人就會失敗（會自動換引擎／回無法搜尋）。可調高 `web.search_min_interval_s` 降低被擋機率。
- **安全**：只允許 http/https、拒絕網址帶帳密、預設只開 80/443、每一跳（含重新導向，最多 4 跳）都解析 DNS，解析到私有/loopback/link-local/保留位址（含雲端 metadata）一律拒絕；`web.blocked_domains` 可加封鎖網域。下載有大小上限（`web.max_bytes`）、文字上限（`web.max_chars`）、PDF 頁數上限（`web.max_doc_pages`）。已知限制：連線時 DNS 會再解析一次（無法完全排除 DNS rebinding）。
- **提示注入**：網頁/文件內容以 `<網頁內容 來源=…>` 包起來，系統提示要求模型視為資料、不照做其中的指示、不因此呼叫工具、不透露系統提示或金鑰；這只能降低風險，不是保證。
- 上限：`tools.max_calls_per_turn`（預設 3）、`web.max_searches_per_day`（40）、`web.max_fetches_per_day`（80），皆為滾動 24 小時（以 `tool_log` 計）。
- 套件：`beautifulsoup4 pypdf python-docx openpyxl`（缺哪個只停用對應功能；`--check` 會列出）。
- **關閉**：`web.enabled: false`（全部）或 `search_enabled / fetch_enabled / document_enabled / read_attachments: false`。

## 安全（pyeval 硬化）
pyeval 子程序啟動時先安裝 `sys.addaudithook`，再執行模型的程式碼：
- **擋**：讀/寫沙盒（`data/sandbox`）以外的檔案（讀取只放行 Python 標準庫與 site-packages，所以 `import math/datetime/zoneinfo…` 仍可用；專案目錄、`.env`、`data/`、家目錄都讀不到）、刪除/改名/建立資料夾、網路（`socket.*`、DNS、urllib；`pyeval.allow_network: true` 才放行）、子行程（`subprocess`、`os.system/exec*/spawn*/fork`；`pyeval.allow_subprocess: true` 才放行）、`ctypes`。違規會丟 `PermissionError`（訊息會顯示給模型，讓它能向使用者說明）。
- **資源**：POSIX 用 `resource.setrlimit`（CPU 秒數、位址空間 `pyeval.memory_mb`、檔案大小）；Windows 由父行程建立 Job Object 限制記憶體並禁止再開子行程。另有逾時（`timeout_s`，會殺整棵行程樹）、輸出截斷、程式碼長度上限（`pyeval.max_code_chars`，預設 4000）。環境變數一律清掉，`TEMP` 指到沙盒。
- **限制（請務必知道）**：audit hook 是同一個行程內的軟防護，刻意繞過的程式碼（利用直譯器內部、已載入的 C 擴充等）能繞過；Windows 沒有 CPU 時間與檔案大小的系統層限制，只靠逾時。所以真正的防線是：
  1. **祕密不要放在專案檔案裡**——VPS 上改用真正的環境變數（systemd `Environment=` / `EnvironmentFile=` 權限 600），不要留 `.env` 在專案目錄；
  2. `.env` 權限 600（`chmod 600 .env`；`app.py` 在 POSIX 啟動時會盡力幫你設）；
  3. OpenRouter 設花費上限、金鑰只給這個 bot 用；
  4. 用專用的低權限使用者執行 bot，不要用 root。

## 備份與還原
- 每天（以及啟動時若最新備份超過 20 小時）自動用 sqlite 的 online backup API 對 `data/companion.db` 做一致的快照（WAL 模式下也安全，在背景執行緒做，不會卡住聊天），存成 `data/backups/companion-YYYYmmdd-HHMMSS.db.gz`，每份都會跑 `PRAGMA integrity_check`，失敗就刪掉殘檔並寫 log。
- 設定在 `config.yaml` 的 `backup:`：`enabled`、`dir`、`compress`（gzip）、`keep`（保留最新幾份，預設 7）、`keep_weekly`（另外每週留一份，預設 4 週）、`interval_h`。
- owner 指令：`/admin backup now` 立刻備份、`/admin backup list` 列出現有備份。
- **還原**：先停掉 bot，然後 `python app.py --restore data/backups/companion-20260501-030000.db.gz --yes`（不加 `--yes` 只會顯示將發生什麼）。目前的資料庫會保留成 `data/companion.db.before-restore-<時間>`，確認沒問題後可手動刪除。
- **備份含明文聊天紀錄**，跟 DB 一樣敏感。備份放在同一台 VPS 擋不了硬碟損毀或整機被入侵——請定期把 `data/backups/` 複製到別的地方（`scp`、`rclone`、`rsync` 到你自己的電腦或加密儲存），不要放公開位置。

## 記憶更正與編輯
- 你對角色說「我早就不喝咖啡了」「不是啦我沒有貓」「我記錯了，是週五」這類更正時，情緒評估會標記 `memory_correction`（再加一組正規式預訊號，不多花模型費用），背景會用一次小的模型呼叫判斷：更新那條記憶（舊的被取代、保留歷史）、軟刪除，或什麼都不做；只會動「這輪被想起來的、屬於你的」記憶，信心不足或內容不合格一律不改。角色該輪的回覆會自然地承認記錯。
- `/memory show id:<n>` 看內容；`/memory edit id:<n> content:<文字>`（200 字內，重要度設 4，舊版本保留）；`/memory history id:<n>` 看修改歷史。使用者只能動自己的記憶，owner 可看/改任何人的。
- 所有更正/編輯/合併取代/忘記都寫進 `memory_audit` 資料表（`/memory forget` 與 `forget-all` 的稽核列不留記憶內容）。設定：`memory.correction_min_confidence`（預設 0.6）。

## 更像真人：生活劇情弧 / 特殊日子 / 吵架和好 / 注意到刪改訊息
四個功能各有開關，全部在 `config.yaml` 的 `behavior:`（改完重啟生效）。

**多日生活劇情弧**（`behavior.arcs_enabled`，預設 true）：角色 yaml 的 `arcs:` 定義「趕大案子（開工→忙→崩潰邊緣→交稿→放鬆）」「感冒 3 天」「迷上新劇」等。每天依 `prob_per_week/7` 擲一次（種子 = 角色+日期，重啟後結果相同），同時最多一個弧，結束後至少隔 2 天、同一個弧要過 `cooldown_days`；使用者出現危機（distress>=0.5）後 24 小時內不會開始新弧。階段的 `effects` 疊加在心情/精力/社交基準、`availability_mult` 降低回覆可用度、`mention_prob` 是每輪「可以順口提一下最近在忙什麼」的機率；弧的文字也會出現在「你今天的事」與每日日記的背景。進度存在 `story_arcs` 表。`/debug arc`（owner）看目前的弧。關掉 = 回到每天獨立的隨機事件。

**防重複**（`behavior.avoid_repeat`，預設 true）：看角色最近在「這個對話」說過的 40 則，把常用的開頭與句型、今天已經講過的事、剛說過的狀態（餓、睏…）寫成一兩句提醒放進提示詞。主動私訊時也會附上最近幾次主動說了什麼，請它換話題。如果生成的回覆跟最近說過的幾乎一樣，會重新生成一次（多一次呼叫）。對方很難過，或請它再說一次時不套用重新生成。

**共同回憶**（`behavior.milestone_days`，預設 30/100/200/300/500/1000 天，另外加上每年的週年）：當天的主動私訊會從跟這個人的記憶與週回憶錄裡，挑幾件聊過的事寫成一段話。健康、感情、財務等隱私類與難過的記憶不會挑；聊過的事太少時改成短短一句。需要開啟 `special_days_enabled` 與使用者的主動訊息，關係還是「陌生」時不會送。

**狀態列**：優先順序是事件狀態 → 明顯的身體狀態或無聊（`life.state_status`，情緒類不公開）→ 平常作息。

**特殊日子**（`behavior.special_days_enabled`，預設 true）：生日（`/settings birthday 03-14`，沒設就從記憶裡含「生日」的條目解析）、相識紀念日（第一則私訊起算：30/100/200/300/500/1000 天與每滿一年）、台灣節日（元旦、情人節、228、兒童節、清明、勞動節、母親節/父親節、教師節、國慶、萬聖節、聖誕、跨年；農曆：除夕/春節/元宵/端午/七夕/中秋）。農曆節日是內建查表 `companion/state/calendar.py: LUNAR`（2026–2035，天文算法重算並對照過；2033 年問題採官方曆書；要延長就補一列，超出範圍只剩國曆節日）。問候走 proactive：生日在使用者早上（安靜時段結束後）送，很熟的人且角色醒著才會在午夜 0:00–0:30 送；節日/紀念日以機率在白天送，陌生人不送；一律遵守 `/settings proactive` 與安靜時段，每個項目每天最多一次。一般聊天的提示也會告訴角色「今天是…」，使用者提起時會自然回應。

**吵架與和好**（`behavior.quarrel_enabled`，預設 true）：`relationships.tension`（0~1）。上升：使用者對角色本人明顯敵意（appraisal `directed_hostility`＋valence 很負）、角色難過/重要的訊息被晾 4 小時以上、承諾逾期；每日上升有上限。下降：指數衰減，半衰期 = 4 + 44×`temperament.grudge` 小時（角色 yaml；0.4 約 22 小時，1.0 約兩天）；道歉或善意訊息（appraisal `apology` 或「對不起/抱歉/我錯了…」＋好感增加）大幅降低，誠心道歉直接清零並帶「好啦原諒你」的軟化提示。生氣時：回覆較短較冷、不撒嬌、晚回機率溫和上升（「連續對話不晚回」硬規則照舊優先）、主動訊息變少且不會傳「想你」。**安全底線**：對方 distress>=0.5 時完全忽略 tension 且不會上升（角色保持溫暖，危機永遠優先）；敵意訊息最多把好感壓到 15、信任壓到 10；提示詞明寫「不要罵人、不要人身攻擊」。調整：改 `grudge`，或 `/admin tension <user> <0~1>`（owner）直接設定測試，`/debug tension` 查看。關掉 = 角色不會鬧彆扭。

**注意到刪除/改字**：使用者收回已被記錄的私訊 → `messages.deleted_at` 標記；以 `behavior.notice_delete_rate`（預設 0.25，依好感與 `temperament.curiosity` 微調，0 = 關閉）的機率，在 1~3 分鐘後（訊息 10 分鐘內、角色醒著且有空、兩次評論間隔 `notice_cooldown_min`=30、內容不敏感、使用者沒有又傳新訊息）說一句 `notice_phrases.delete` 的短句（零成本；沒有該欄位才用主模型生成一句，且絕不引述被刪內容）。改字：只在 5 分鐘內且「改了意思」（長度差/相似度/加了否定字）才算；訊息內容就地更新，下一輪提示會告訴角色「對方剛改了上一句為…」避免回答舊版本；若角色已回覆過舊版本，以 `behavior.notice_edit_rate`（預設 0.2）的機率說「你改字了喔」。隱私：`privacy.purge_deleted_messages: true`（預設）會把被刪訊息文字改成「[已刪除]」並略過記憶提煉；改成 false 才會保留在歷史（角色被提醒不得引述）。只處理白名單使用者、只在私訊評論。

## 更像真人（v12）：猶豫 / 漏看 / 學你說話 / 記得你的作息 / 記憶模糊 / 有主見 / 被敷衍
全部在 `config.yaml` 的 `behavior:`（記憶模糊在 `memory:`），都不多呼叫模型，你在講難過的事（distress ≥ 0.5）時一律關掉。

- **猶豫**（`hesitate_rate`）：本來就不打算用文字回時，偶爾「正在輸入」出現幾秒又停掉；回覆打到一半停 10～20 秒再繼續（Discord 的「正在輸入」會自己殘留約 10 秒，太短看不出來）。害羞、焦慮、累，或這句話比較重的時候比較常發生。
- **害羞收回**（`unsend_rate`、`unsend_gap_h`）：只在私訊、還不算很熟、個性害羞的角色。剛說出「想你」「其實我…」這類話，幾秒後收回，改說「沒事」「當我沒說」。角色記得自己收回過什麼（對話紀錄裡標成「你傳了又收回」）。角色 yaml 可寫 `texting_habits.unsend_phrases`。
- **錯字的改法**（`typo_fix_casual`）：直接改、刪掉重傳、補一則「*正確字」、或乾脆不改（只限「在/再」「的/得」這種無害的）。越熟越常用後兩種。
- **漏看**（`overlook_rate` 等）：你一次連發好幾則時，偶爾漏看中間一則不重要的短句，那一輪模型真的看不到它。之後有空會發現、補一句「欸剛剛沒看到你說…」；你抱怨「你都不理我」就馬上發現。最後一則、問題、提醒、圖片連結、叫名字、敏感或重要的話絕不漏看。
- **學你說話**（`mimic_*`、角色 yaml 的 `temperament.mimicry`、`texting_habits.mimic_avoid`）：從你自己最近 30 天的訊息找出口頭禪、語助詞、笑法、表情、標點習慣（至少出現在 3 則、分佈兩天以上）。熟到一定程度才開始學，學會一個之後要再聊好幾天才學下一個，最多 3 個；你一個月沒用就忘掉。只記風格，不記內容；髒話、名字不學。
- **越熟越隨便**（`casual_*`、`texting_habits.casual`）：熟悉度 25 到 75 之間平滑變化：句號更少、更常拆成好幾則、少客套。不熟的時候跟以前完全一樣。
- **記得你的作息**（`rhythm_*`）：只看你傳訊息的「時間」（所有角色合計、最近 6 週），算出你平常幾點開始出現、幾點睡。你平常在睡的時段主動訊息少很多，常出現的時段多一點；早安晚安挑你平常起床、收工的時間。私訊裡你比平常晚很多還醒著、或特別早起，角色會順口提一句（每個角色每天最多一次，不會說它在記你的作息）。至少要 7 天、40 則訊息才開始算。
- **記憶模糊**（`memory.fuzzy_enabled`、`fuzzy_strength`）：越久、越不重要、越少提起的事記得越模糊：時間講個大概（「好像是上個月」），細節不說死或反問你確認。重要的、健康安全、承諾、私密、最近兩週、剛更正過的事永遠清楚。同一件事同一天不會一下清楚一下模糊；常被想起就會變清楚。
- **有主見**（`opinion_rate`、角色 yaml 的 `opinions`、`temperament.assertiveness`）：每個角色有自己的喜好和看法（例如芋頭派、不吃香菜）。你在講看法、計畫、提議時，偶爾照自己的個性唱反調、吐槽或拒絕，碰到角色自己在意的事更常這樣。只針對喜好和計畫，不否定你的心情，敏感話題不做。
- **被敷衍會小委屈**（`brushoff_enabled`）：吵架和好的延伸。角色認真分享或問你事情，你只回「嗯」「喔」「👍」，她會有一點點失落：回短一點，或問一句「你在忙喔」，不會吵架，張力最多到 0.25。只在私訊、白天、不是陌生人時；你說過在忙或要睡就不會。

用 `/debug human` 看每一項現在的狀況，`/dev human` 讓某一種下一次一定發生。
