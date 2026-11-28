# UP-Fall & Le2i UAGF Web AI Agent 系統設計文件 (System Design Document)

本文件完整說明 **UP-Fall & Le2i UAGF 智慧跌倒監控 Web + AI Agent** 的設計脈絡，涵蓋：
**Problem → Requirements → Architecture → Components → Data → AI/Analytics → Domain Knowledge → Algorithm → Implementation → How to Run → Results**。

---

## 1. Problem（問題定義與痛點）

獨居長者與居家照護場域中，跌倒若未及時被察覺與處置，極易因長時間倒地受困造成二次傷害。然而傳統或單純將深度學習模型／LLM 直接串接的監控系統，常面臨以下工程與安全問題：

1. **串流推論與離線訓練落差**：
   - UAGF 模型是在完整視訊片段（補零／降採樣至 300 幀、原生幀率）上訓練；直接搬到即時 Webcam 或上傳影片串流時，會出現開頭短視窗（大量補零）、人員從畫面邊緣半身進入導致關節正規化異常、連續切換影片造成緩衝區殘留舊倒地骨架等問題，進而引發「剛播放就誤報跌倒」。
   - 相反地，若為了追趕即時播放速度而粗暴跳幀丟棄影格，又會破壞時序模型所需的速度特徵（motion stream），導致真實跌倒機率被壓低而漏報。
2. **誤報後缺乏互動查證機制**：
   - 日常行為（如撿東西、綁鞋帶、蹲下、坐臥）容易產生高跌倒風險分數；系統需要能主動語音詢問並理解自然語言回應（如「我在撿筆沒事」或模糊的「我有點痛但應該站得起來」）。
3. **LLM 幻覺與資安／隱私風險**：
   - 若直接將緊急通報權交給 LLM，或將原始 RGB 影像與裸骨架座標傳送給外部雲端文本 LLM，會產生不可預測的決策風險與個資隱私外洩問題。

---

## 2. Requirements（系統需求）

### 2.1 功能性需求 (Functional Requirements)
- **FR1 — 雙來源即時影像擷取**：支援瀏覽器 Webcam 即時串流（WebSocket）與多格式影片檔案上傳（由後端 OpenCV 逐幀解碼串流）。
- **FR2 — 骨架抽取與跌倒分類**：即時抽取 COCO-17 人體骨架座標，並透過 **UAGF (Motion-SE)** 模型計算 `ADL` / `FALL` 機率與風險等級。
- **FR3 — 主動語音／文字守護互動**：偵測到疑似跌倒後，透過瀏覽器 TTS 語音詢問「您還好嗎？」，並支援 STT 語音辨識、快速回覆按鈕與自然語言對話。
- **FR4 — 語意理解與容錯降級**：明確指令走確定性規則快速解析；模糊語意交由外部 LLM 分析；當 LLM 斷線、逾時或鑑權失敗時自動降級為規則備援。
- **FR5 — 逾時無回應與視覺複驗**：詢問後超過 `VOICE_TIMEOUT_SEC`（預設 `20` 秒）無回應時，自動擷取當前現場 RGB 畫面進行多模態視覺／姿態幾何研判，確認為持續倒地或已自行起身恢復。
- **FR6 — 審計紀錄與模擬通報**：所有跌倒事件、對話紀錄、AI 判斷與模擬通報（SMS、緊急電話、119）皆須寫入本地 SQLite 並呈現在前端介面。

### 2.2 非功能性與安全需求 (Non-Functional & Safety Requirements)
- **NFR1 — 職責嚴格隔離**：**LLM 絕不取代 UAGF 進行跌倒偵測，亦絕不直接觸發緊急通報**；緊急升級與通報必須由確定性 `PolicyEngine` 裁決。
- **NFR2 — 隱私最小化**：送往外部文本 LLM 的 `FallEventContext` 僅包含純量機率、倒地秒數、風險與狀態標籤，**絕不包含原始 RGB 影格或人體骨架座標陣列**。
- **NFR3 — 時序完整性與狀態隔離**：影片串流不得隨意丟棄送入 UAGF 的影格；每次上傳新影片或切換攝影機來源時，必須完全重置工作階段緩衝區與人體追蹤框。
- **NFR4 — 監控迴圈高可用性**：外部 API 異常不得影響 FastAPI 主事件迴圈與骨架推論執行。

---

## 3. Architecture（系統架構）

### 3.1 系統分層與資料流架構

```mermaid
flowchart TD
    subgraph Client["Web Browser 前端 (static/index.html + app.js)"]
        CAM["Webcam 擷取 / 影片上傳"]
        UI["RGB 與 COCO-17 骨架即時繪製"]
        VOICE["Web Speech API (TTS / STT) + 文字輸入 + 20s 逾時計時"]
        PANEL["事件紀錄 / 模擬通報 / Agent 狀態面板"]
    end

    subgraph Server["FastAPI Backend (app.py)"]
        WS["WebSocket /ws/infer/{session_id}"]
        VID["POST /api/video/{session_id} & stream_video_to_ws"]
        POSE["PoseEngine (MMPose RTMDet + RTMPose-s / YOLO-Pose)"]
        SESS["SessionManager (300 幀滑動視窗 / 誤報過濾 / 跌倒後監控)"]
        UAGF["UAGFAdapter -> external_uagf (Motion-SE 推論)"]
    end

    subgraph AgentLayer["Fall Response & Safety Policy"]
        AGENT["FallResponseAgent"]
        RULE["Rule-First Parser (高信心快速路徑)"]
        LLM["LLMClient (OpenAI 相容 / Gemini / MockLocal)"]
        VIS["Vision Analyzer (Vision LLM / analyze_pose_geometry)"]
        POLICY["PolicyEngine (確定性風險與通報裁決)"]
    end

    subgraph Storage["Persistence & Dispatch"]
        DB[("EventStore (SQLite events.db)")]
        NOTIF["DemoNotifier (模擬 SMS / 電話 / 119)"]
    end

    CAM --> WS
    CAM --> VID
    WS --> POSE
    VID --> POSE
    POSE --> SESS
    SESS --> UAGF
    UAGF --> SESS
    SESS -->|"即時推論結果與語音提示"| UI
    SESS -->|"結構化 FallEventContext (無影像與裸骨架)"| AGENT
    VOICE -->|"/api/chat & /api/no-response"| AGENT
    AGENT --> RULE
    RULE -->|"模糊語意"| LLM
    AGENT -->|"逾時截圖研判"| VIS
    RULE --> POLICY
    LLM --> POLICY
    VIS --> POLICY
    POLICY --> NOTIF
    POLICY --> DB
    SESS --> DB
    NOTIF --> PANEL
    DB --> PANEL
```

### 3.2 確定性事件生命週期狀態機 (State Machine)

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> MONITORING: 收到有效骨架影格
    MONITORING --> VOICE_CHECK: "UAGF 判定 FALL (非冷卻期與誤報過濾)"
    VOICE_CHECK --> POST_FALL_MONITOR: "使用者回覆 SAFE / UNCERTAIN"
    VOICE_CHECK --> MONITORING: "UAGF 恢復 ADL 且姿態直立"
    VOICE_CHECK --> EMERGENCY: "使用者回覆 HELP 或 20s 逾時仍倒地"
    VOICE_CHECK --> MONITORING: "20s 逾時但視覺/姿態判定已起身恢復"
    POST_FALL_MONITOR --> MONITORING: "受測者恢復日常活動"
    POST_FALL_MONITOR --> EMERGENCY: "持續未動逾 20s 或主動求助"
    EMERGENCY --> MONITORING: "切換/重置串流或人工解除"
```

---

## 4. Components（核心元件職責）

| 元件路徑 | 類別 / 函式 | 核心職責 |
|---|---|---|
| [app.py](file:///d:/AI_Security/uagf_upfall_web_agent/app.py) | `app`, `infer_ws`, `stream_video_to_ws`, `upload_and_play_video`, `stop_video`, `chat`, `no_response` | FastAPI HTTP/WebSocket 入口；負責非同步視訊解碼串流、工作執行緒卸載、跨影片重置與 Agent API 路由。 |
| [pose_engine.py](file:///d:/AI_Security/uagf_upfall_web_agent/pose_engine.py) | `PoseEngine`, `MMPoseEngine`, `YOLOPoseEngine` | 雙引擎姿態抽取器（預設 MMPose `RTMDet-tiny` + `RTMPose-s`，含 `det_interval=8` 框追蹤與 Windows MMCV 相容修補；失敗可降級 YOLO）。 |
| [session_manager.py](file:///d:/AI_Security/uagf_upfall_web_agent/session_manager.py) | `SessionManager`, `SessionState` | 管理每條 session 的 300 幀環形佇列 (`deque`)、空場景與邊緣入鏡過濾、5 秒警報冷卻、跌倒後持續狀態追蹤與 `FallEventContext` 組裝。 |
| [uagf_adapter.py](file:///d:/AI_Security/uagf_upfall_web_agent/uagf_adapter.py) | `UAGFAdapter` | 隔離 Web 格式與深度學習模型實作，強制檢查輸出契約 (`fall_probability`, `adl_probability`, `decision_threshold`)。 |
| [external_uagf/my_uagf_adapter.py](file:///d:/AI_Security/uagf_upfall_web_agent/external_uagf/my_uagf_adapter.py) | `Runtime`, `original_le2i_preprocess`, `predict_window` | 原版 Le2i UAGF (Motion-SE) 前處理與 checkpoint 載入推論介面，支援動態指定 `UAGF_SEED`、`UAGF_FOLD`、`UAGF_DEVICE`。 |
| [agent/fall_response_agent.py](file:///d:/AI_Security/uagf_upfall_web_agent/agent/fall_response_agent.py) | `FallResponseAgent` | 協調 Rule-First 解析、外部 LLM 調用、故障備援 (`fallback_parse`)、逾時視覺分析與寫入延伸審計日誌。 |
| [agent/llm_client.py](file:///d:/AI_Security/uagf_upfall_web_agent/agent/llm_client.py) | `LLMClient`, `OpenAICompatibleProvider`, `GeminiProvider`, `MockLocalProvider` | 無框架依賴（僅用 `requests`）的多供應商轉接器，強制執行 JSON 解析與 Pydantic 結構驗證。 |
| [agent/prompt_builder.py](file:///d:/AI_Security/uagf_upfall_web_agent/agent/prompt_builder.py) | `build_llm_prompt` | 將 `FallEventContext` 編譯為精簡、不含原始影像與骨架陣列的結構化提示詞。 |
| [agent/vision_analyzer.py](file:///d:/AI_Security/uagf_upfall_web_agent/agent/vision_analyzer.py) | `analyze_pose_geometry`, `analyze_image_with_pose_engine` | 當外部 Vision LLM 無法使用或逾時時，對 RGB 截圖執行本地骨架幾何分析（長寬比、軀幹水平夾角、頭部高度）。 |
| [agent/policy_engine.py](file:///d:/AI_Security/uagf_upfall_web_agent/agent/policy_engine.py) | `PolicyEngine` | 確定性安全策略決策核心，依意圖、倒地時間、跌倒機率與恢復旗標計算 `target_risk`、`target_state` 與是否啟動通報。 |
| [agent/schemas.py](file:///d:/AI_Security/uagf_upfall_web_agent/agent/schemas.py) | `FallEventContext`, `LLMResponse`, `VisionAnalysisResult`, `PolicyDecision`, `AgentChatResponse`, `AgentStatus` | 全系統跨模組資料驗證契約 (Pydantic v2)。 |
| [event_store.py](file:///d:/AI_Security/uagf_upfall_web_agent/event_store.py) | `EventStore` | 執行緒安全的 SQLite (`events.db`) 儲存層，支援自動資料表遷移與雙向寫入（偵測事件 + Agent 對話審計）。 |
| [notifier.py](file:///d:/AI_Security/uagf_upfall_web_agent/notifier.py) | `DemoNotifier` | 模擬通報器（產生 `SIMULATED_SMS`、`SIMULATED_PHONE_CALL`、`SIMULATED_119_REPORT` 記錄供 UI 展示，不會實際發送）。 |
| [config.py](file:///d:/AI_Security/uagf_upfall_web_agent/config.py) | `Settings` | 從 `.env` 載入推論引擎、模型門檻、語音逾時與 LLM 參數。 |
| [static/](file:///d:/AI_Security/uagf_upfall_web_agent/static/app.js) / [docs/](file:///d:/AI_Security/uagf_upfall_web_agent/docs/app.js) | `index.html`, `app.js`, `styles.css` | 本地 Web 介面與 GitHub Pages 雙模式前端，提供骨架 Canvas 渲染、Web Audio 警示蜂鳴、Web Speech STT/TTS 與回音消除。 |

---

## 5. Data（資料格式、資料庫與隱私邊界）

### 5.1 影像與骨架輸入資料契約
- **影像前處理**：`app.py` 接收到 Webcam JPEG 二進位或影片影格後，若寬度 `w > 480` 則等比縮放至 `480px` 寬度以兼顧推論速度與辨識度。
- **Web 骨架緩衝格式**：單幀為 `(17, 3)` `float32` 陣列 `[x/W, y/H, confidence]`，依 COCO-17 關節順序排列；滑動視窗為 `(T_web, 17, 3)`，最大長度 `UAGF_WINDOW_SIZE = 300`。
- **類別索引契約**（[external_uagf/configs/labels.json](file:///d:/AI_Security/uagf_upfall_web_agent/external_uagf/configs/labels.json)）：`{"ADL": 0, "FALL": 1}`。

### 5.2 FallEventContext（送往文本 LLM 的隱私安全結構）
`SessionManager.get_event_context()` 僅擷取下列純量欄位，確保裸影像與裸骨架不出後端（[agent/schemas.py](file:///d:/AI_Security/uagf_upfall_web_agent/agent/schemas.py#L28-L35)）：
```json
{
  "event_id": "FALL_84640",
  "session_id": "bcdc2f724e5e",
  "state": "VOICE_CHECK",
  "detection": {
    "model": "UAGF",
    "dataset": "Le2i",
    "adl_probability": 0.2627,
    "fall_probability": 0.7373,
    "decision_threshold": 0.70
  },
  "monitoring": {
    "ground_duration_sec": 12.0,
    "movement_level": "LOW",
    "recovery_detected": false
  },
  "risk": { "level": "HIGH" },
  "voice": { "previous_intent": null }
}
```

### 5.3 SQLite 審計資料庫結構 (`events.db`)
`EventStore` 建立並自動遷移 `events` 資料表（共 19 欄）：
- **基礎偵測欄位**：`id`, `session_id`, `created_at` (UTC ISO-8601), `category` (`FALL`/`ADL`), `probability`, `raw_label`, `risk`, `note`
- **延伸 Agent 審計欄位**：`event_id`, `adl_probability`, `fall_probability`, `event_state`, `risk_level`, `user_message`, `intent`, `intent_source`, `llm_model`, `agent_reply`, `notification_state` (`TRIGGERED`/`NONE`)

---

## 6. AI / Analytics（深度學習模型與 AI 代理人分析）

### 6.1 UAGF Motion-SE 模型架構 ([external_uagf/model/uagf.py](file:///d:/AI_Security/uagf_upfall_web_agent/external_uagf/model/uagf.py))
**UAGF (Uncertainty-guided Adaptive Gated Fusion)** 接收三路輸入（Joint、Bone、Motion）與時間遮罩 `mask`，透過三個異質專家骨幹提取動作特徵，再依各自預測不確定度動態加權融合：

1. **Expert 1 — `TwoStreamAGCNBackbone` (`out_dim = 256`)**：
   - 分別對 Joint 與 Bone 串流進行 `BatchNorm1d(51)` 與 8 層 `TCN_GCN_Unit`（通道 `3 → 32 → 64 → 128`，時間步長降採樣 `stride=2` 兩次），每層整合 COCO-17 拓撲三子集自適應圖卷積 (`UnitAdaptiveGCN`：Self、Inward、Outward 加上可學習動態注意力鄰接矩陣 `PA + alpha * dynamic`) 與 9x1 時序卷積 (`UnitTCN`)。
   - 兩路特徵串接 (`512-D`) 後經線性層與 LayerNorm 融合為 `256-D`。
2. **Expert 2 — `BoneTransformer` (`out_dim = 256`)**：
   - 對 Bone 串流投射至 `d = 128`，加上可學習關節位置編碼 `jp` 與時間位置編碼 `tp` (`SEQ_LEN=300`)。
   - 先經 2 層空間 TransformerEncoder（關節間注意力）並平均池化，再經 2 層時間 TransformerEncoder（配合 `src_key_padding_mask` 忽略補零影格），輸出 `256-D`。
3. **Expert 3 — `MotionGraphTCN` (`use_se=True`, `out_dim = 256`)**：
   - 先經 `TCN_GCN_Unit(3, 64)`，再展開為 `17*64 = 1088` 通道，送入多尺度 1D 卷積分支（kernel `3, 5, 7` 與空洞卷積 `kernel=3, dilation=2`，各 64 通道共 `256-D`）。
   - 經 `SEBlock1D(256, reduction=16)` 進行通道注意力重校正 (Motion-SE)，再做 `stride=2` 時序混洗與遮罩平均池化。
4. **不確定度導向自適應閘門融合 (Uncertainty-Guided Adaptive Gated Fusion)**：
   - 三路 `256-D` 特徵經各自 `Adapter` 與分類頭 `heads` 產生分支 logits，透過 `uncertainty(logits)` 計算 3 項不確定指標：`[entropy, 1 - margin, 1 - top1_prob]`（共 `3 × 3 = 9-D`）。
   - `gate` MLP (`9 → 32 → 3`) + `softmax` 產生動態權重 `alpha`，加權融合特徵 `fused = sum(alpha_i * z_i)`，最終經 `final` MLP (`256 → 128 → 2`) 與 `softmax` 輸出 `[P(ADL), P(FALL)]`。

### 6.2 LLM 與多模態視覺研判管線
- **文字互動分流**：`FallResponseAgent.classify_rule_intent()` 優先匹配高信心確定性句型（如拒絕求助否定句、明顯傷痛或無力詞、日常動作解釋、平安確認）；僅當偵測到混合／模糊語意（如「有點痛但應該可以自己起來」）或未知語句時才呼叫外部 `LLMClient`。
- **20 秒逾時視覺複驗**：當前端 20 秒倒數逾時，`captureCurrentRGBFrame()` 截取當前 RGB 畫面送至 `/api/no-response/{session_id}`：
  1. 若外部 Vision LLM（如 Gemini / GPT-4o）啟用且可用，傳入 RGB 截圖分析是否倒地；
  2. 若外部 Vision 不可用或失敗，自動切換為本地 `analyze_image_with_pose_engine()`，以即時骨架計算幾何特徵產出確定性視覺描述與預估倒地機率。

---

## 7. Domain Knowledge（領域知識與實務防呆機制）

1. **COCO-17 骨架拓撲與髖部中心正規化**：
   - 依 `constants.py` 定義之 16 條骨骼邊建立有向樹 `PARENT`（供 Bone 向量 `joint[v] - joint[parent[v]]` 計算）。
   - `le2i.py` 的 `normalize_joint` 以左/右髖關節 (`11, 12`) 為原點中心，並以全序列第 95 百分位半徑作為縮放尺度，使特徵具備空間平移與人體尺度不變性。
   - **邊緣缺髖部陷阱**：若人員剛從畫面底部或側邊半身入鏡導致雙側髖關節信心度 `<= 0.05`，`normalize_joint` 的 `center` 會退化為影像左上角 `(0, 0)`，造成正規化座標與 `motion` 速度瞬間劇烈跳變，進而污染整個 300 幀滑動視窗。
2. **人體姿態幾何判準**：
   - **直立姿態 (`_is_posture_upright`)**：僅採計高信心度 (`> 0.20`) 之肩膀 (`5, 6`)、髖部 (`11, 12`) 與頭部 (`0, 1, 2`) 關鍵點，要求 `hips_y - shoulders_y >= 0.10`、頭部高於肩膀（`nose_y <= shoulders_y + 0.05`）且包圍盒高度足夠（`body_h >= body_w * 0.85 or body_h >= 0.28`）。
   - **倒地幾何 (`analyze_pose_geometry`)**：結合身體長寬比 (`body_w / body_h >= 0.95`)、軀幹水平夾角 (`torso_angle_deg <= 38°`)、頭部貼近軀幹／髖部高度與整體位置靠下方 (`max_y >= 0.45 or mean_y >= 0.42`) 綜合判定。
3. **警報冷卻與語音防回音**：
   - **5 秒警報冷卻**：同一工作階段觸發 `FALL` 警報後，於 `5.0` 秒內即使使用者回覆「我沒事」後影片仍持續送出殘留倒地幀，也不重複發出語音詢問或建立重複 `FALL` 事件（`test_fall_5s_cooldown.py`）。
   - **TTS/STT 防自體回音**：前端 `speak()` 播音期間強制關閉麥克風，播畢後等待 `1200ms` 聲學殘響緩衝期再開啟 `SpeechRecognition`，並結合硬體 `echoCancellation` 與關鍵字庫 `isEchoOfAi()` 過濾系統自身播音內容。

---

## 8. Algorithm（核心演算法與決策邏輯）

### 8.1 前處理與三串流張量建構 (`original_le2i_preprocess`)
1. `canonical_pose`：將 `(T, 17, 3)` 轉換為標準形狀 `(3, T, 17, 1)` 並截斷置信度至 `[0, 1]`。
2. `select_primary_track`：若多人同時出現，依 `presence + 0.05 * motion` 選出主目標人員。
3. `pad_or_reduce_300`：若 `T <= 300` 則尾端補零至 `300` 幀；若 `T > 300` 則以 `rint(linspace(0, T-1, 300))` 均勻抽樣至 `300` 幀。
4. `streams_and_masks`：
   - `joint`：經 `normalize_joint` 髖部置中與 95% 半徑正規化。
   - `bone`：`j[:, :, v] - j[:, :, PARENT[v]]`，置信度取 `min(j_v, j_p)`。
   - `motion`：`j[:, 1:] - j[:, :-1]`，第 0 幀補零。
   - `mask`：各時間步任一關節置信度 `> 0.05` 為 `True`。

### 8.2 線上滑動視窗與誤報過濾演算法 (`SessionManager.add_pose`)
1. **無人偵測處理**：高信心關鍵點 (`> 0.20`) 少於 `4` 個時視為 `NO_PERSON`，累加 `absence_streak` 並歸零 `presence_streak`；當人員在缺席 `>= 4` 幀後重新進入（或開頭即貼近畫面邊緣），清空舊緩衝區並啟動 `entering_mode = True`。
2. **邊緣殘缺入口防護**：若緩衝區為空 (`len(frames) == 0`)、人物貼近畫面邊緣且尚未偵測到任一側髖部 (`pose[11,2] <= 0.20 and pose[12,2] <= 0.20`)，回傳 `BUFFERING_ENTRY` 而不將該殘缺影格寫入 `frames`，避免 `(0, 0)` 正規化漂移污染後續 300 幀。
3. **推論排程**：`stride = settings.uagf_stride or 10`，`min_frames = min(stride, 15)`。當 `len(frames) >= min_frames` 且每 `stride` 幀呼叫 `UAGFAdapter.predict(raw_window)` 取得 `fall_probability` 與 `label`（預設使用 checkpoint 驗證門檻，如 `seed=42, fold=1` 為 `0.70`）。
4. **開頭與邊緣誤報抑制 (`UPRIGHT_POSTURE_SUPPRESSED` / `EDGE_ENTRY_SUPPRESSED`)**：
   - 當人物處於邊緣截斷或剛進入畫面 (`presence_streak < 25` / 邊緣截斷 `< 15` 幀) 且姿態直立時，抑制為 `ADL`。
   - 當處於啟動穩定窗口 (`len(frames) < 40` 或 `presence_streak < 40`)、目前未在跌倒中 (`not active_fall`) 且最近 5 幀與 10 幀皆明顯直立時，抑制短視窗補零誤報；**穩定窗口過後不再覆蓋模型真實跌倒判定**。
   - 被抑制的事件不會觸發「跌倒後已恢復 (ADL)」的資料庫誤寫。
5. **風險分級 (`_risk(p, ground_time)`)**：
   - `ground_time >= 20s` 且 `p >= 0.80` → `EMERGENCY`
   - `ground_time >= 10s` 或 `p >= 0.90` → `HIGH`
   - `p >= fall_threshold` → `MEDIUM`
   - 其餘 → `LOW`

### 8.3 PolicyEngine 確定性決策表 (`agent/policy_engine.py`)
- `SAFE` → `risk = LOW`, `state = POST_FALL_MONITOR`, `active_fall = False`, `notifications = []`
- `HELP` → `risk = EMERGENCY`（若 `ground_sec >= 20` 或 `fall_p >= 0.95`）否則 `HIGH`, `state = EMERGENCY`, `active_fall = True`, **觸發 `notifier.simulate()`**
- `UNCERTAIN` → `state = POST_FALL_MONITOR`, `active_fall = True`；若 `ground_sec >= 20` 升為 `HIGH` 並觸發通知，否則維持 `MEDIUM` 持續觀察
- `NO_RESPONSE` → 若 `recovery_detected == True` 轉回 `LOW / MONITORING` 解除警報；否則升為 `HIGH / EMERGENCY` 並夾帶截圖與視覺研判結果觸發通知
- `INFO` / `UNKNOWN` → 回報狀態或請求再次確認，維持監控

---

## 9. Implementation（實作細節與關鍵工程設計）

1. **無丟幀非同步視訊串流與時鐘暖機校正 ([app.py](file:///d:/AI_Security/uagf_upfall_web_agent/app.py#L249-L396))**：
   - `_process_video_frame` 透過 `asyncio.to_thread()` 完全卸載至背景執行緒，維持 FastAPI 事件迴圈零阻塞。
   - `stream_video_to_ws` **不對 OpenCV 解碼使用 `cap.grab()` 跳幀**，確保 100% 影格完整送入 `PoseEngine` 與 `UAGF` 以維持原生 FPS 時序；並在第 1 幀及前 12 幀 CUDA/模型暖機後自動重校 `start_wall_time`，僅在落後時略過非事件幀的 JPEG Base64 編碼，事件與語音提示幀則一律立即送出。
2. **跨來源／跨影片完整狀態隔離 ([app.py](file:///d:/AI_Security/uagf_upfall_web_agent/app.py#L401-L433), [pose_engine.py](file:///d:/AI_Security/uagf_upfall_web_agent/pose_engine.py#L112-L114), [static/app.js](file:///d:/AI_Security/uagf_upfall_web_agent/static/app.js#L250-L263))**：
   - 上傳新影片或停止串流時，`_cancel_video_task()` 會取消並 `await` 舊非同步任務完全結束後，同步呼叫 `sessions.reset(session_id)` 與 `pose_engine.reset()`（清除追蹤框 `last_box`），前端同步執行 `resetLiveMetricsUI()` 重置顯示數值與冷卻時間戳。
3. **Windows MMCV 相容性修補 ([pose_engine.py](file:///d:/AI_Security/uagf_upfall_web_agent/pose_engine.py#L66-L83))**：
   - 攔截 `mmcv.utils.ext_loader.load_ext` 並將 `mmcv.ops.batched_nms` 替換為 `torchvision.ops.batched_nms`，使 MMDetection / MMPose 可直接在 Windows 環境無需自行編譯 C++ CUDA 擴充即可執行 GPU 推論。
4. **雙向 WebSocket 傳輸背壓控制 ([static/app.js](file:///d:/AI_Security/uagf_upfall_web_agent/static/app.js#L372-L427))**：
   - Webcam 模式下使用 `isFrameInFlight`（含 `250ms` 超時保護）與 `ws.bufferedAmount` 檢查，防止推論未完成前影像幀堆積導致畫面延遲。

---

## 10. How to Run（環境設定與執行方式）

### 10.1 環境需求與 `.env` 設定
確認 Python 環境已安裝 `torch`、`numpy`、`fastapi`、`uvicorn`、`opencv-python`、`pydantic`、`requests`、`python-dotenv`，以及姿態套件 `mmpose` / `mmdet`（或降級用 `ultralytics`）。
於專案根目錄設定 `.env`（可參考 `.env.example`）：
```ini
POSE_ENGINE=mmpose
POSE_CONFIG=body_2d_keypoint/rtmpose/coco/rtmpose-s_8xb256-420e_coco-256x192.py
POSE_CHECKPOINT=external_uagf/pose_assets/rtmpose-s_simcc-aic-coco_pt-aic-coco_420e-256x192-fcb2599b_20230126.pth
POSE_DET_MODEL=rtmdet_tiny_8xb32-300e_coco

UAGF_ADAPTER_MODULE=external_uagf.my_uagf_adapter
UAGF_DEVICE=cuda:0
UAGF_WINDOW_SIZE=300
UAGF_STRIDE=10
# 留空表示採用 checkpoint 驗證門檻（seed 42 / fold 1 為 0.70）
FALL_THRESHOLD=

VOICE_TIMEOUT_SEC=20
LLM_ENABLED=true
LLM_PROVIDER=gemini
LLM_MODEL=gemini-1.5-flash
LLM_API_KEY=<YOUR_API_KEY>
```

### 10.2 啟動伺服器
```bash
# 方式一：直接執行 app.py
python app.py

# 方式二：使用 uvicorn 或 Windows 批次檔
python -X utf8 -m uvicorn app:app --host 127.0.0.1 --port 8000
# 或雙擊 start_server.bat
```
啟動後使用瀏覽器開啟 `http://127.0.0.1:8000/` 即可使用 Webcam 或上傳影片測試。

### 10.3 執行驗證與回歸測試
```bash
# 1. 驗證 15 組 UAGF checkpoint 與前處理數值與原版 Notebook 完全一致
python verify_runtime.py

# 2. 驗證 Agent 七大情境 (Normal ADL, SAFE, HELP, Ambiguous LLM, Timeout, Offline Fallback, RGB Vision)
python scratch/test_agent_scenarios.py

# 3. 驗證串流播放、跨影片重置、開頭無誤報、5 秒冷卻與 API 端點
python scratch/test_stream_ws_real.py
python scratch/test_video_start_no_false_alarm.py
python scratch/test_fall_5s_cooldown.py
python scratch/test_edge_entry.py
python scratch/test_recovery_escalation.py
python scratch/test_api_endpoints.py
```

---

## 11. Results（模型基準與系統實測結果）

### 11.1 Le2i 基準資料集 5-Fold 交叉驗證指標
資料來源：[external_uagf/reference/original_seed42_le2i_summary.json](file:///d:/AI_Security/uagf_upfall_web_agent/external_uagf/reference/original_seed42_le2i_summary.json)（Protocol: 5-fold stratified group/subject-disjoint CV, `n=190` clips across `107` unique groups, `UAGF Motion-SE` trained from scratch）：

| 指標 (Metric) | 5-Fold Mean ± Std | Fold 1 (預設部署權重, threshold=`0.70`) | Pooled @ `0.50` (`n=190`) |
|---|---|---|---|
| **Accuracy** | `0.9430 ± 0.0481` | `0.8750` | `0.9105` |
| **Balanced Accuracy** | `0.9399 ± 0.0466` | `0.8813` | `0.9112` |
| **Precision (FALL)** | `0.9619 ± 0.0852` | `0.8095` | `0.8851` |
| **Sensitivity / Recall (FALL)** | `0.9161 ± 0.0681` | `0.9444` | `0.9167` |
| **Specificity (ADL)** | `0.9636 ± 0.0813` | `0.8182` | `0.9057` |
| **F1 (FALL)** | `0.9352 ± 0.0508` | `0.8718` | `0.9006` |
| **Macro F1** | `0.9419 ± 0.0483` | `0.8749` | `0.9096` |
| **ROC-AUC** | `0.9718 ± 0.0460` | `0.8914` | `0.9782` |
| **PR-AUC** | `0.9593 ± 0.0740` | `0.8278` | `0.9743` |

### 11.2 執行期數值一致性驗證 (`verify_runtime.py`)
- **Strict Checkpoints Loaded**：全部 `15` 組權重（`seed 42 / 123 / 2026` × `fold 1..5`）皆通過 strict state dict 與 threshold 一致性校驗。
- **Preprocessing & Inference Parity**：與原始訓練 Notebook AST 抽取函式在 `sample.npz` 上比對完全一致（`rtol=1e-6, atol=1e-7`，`ADL=0.6704`, `FALL=0.3296`, `gate_weights=[0.3834, 0.3199, 0.2967]`）。

### 11.3 端到端整合與回歸測試實測結果
| 測試腳本 | 涵蓋範圍 | 實測結果 |
|---|---|---|
| [scratch/test_agent_scenarios.py](file:///d:/AI_Security/uagf_upfall_web_agent/scratch/test_agent_scenarios.py) | 7 項單元測試 + TEST A~G（ADL、SAFE、HELP、模糊語意 LLM、逾時通報、LLM 離線備援、RGB 截圖視覺判斷） | **ALL PASS** (`Ran 7 tests in 0.118s`, TEST A–G 全數通過) |
| [scratch/test_stream_ws_real.py](file:///d:/AI_Security/uagf_upfall_web_agent/scratch/test_stream_ws_real.py) | 完整 `stream_video_to_ws` 即時串流推論（無丟幀） | **PASS**（`video (64).avi`: `max_p=0.7138` 觸發警報；`video (10).avi`: `max_p=0.7390` 觸發警報） |
| [scratch/test_video_start_no_false_alarm.py](file:///d:/AI_Security/uagf_upfall_web_agent/scratch/test_video_start_no_false_alarm.py) | 同工作階段重傳重置 + 多支實際影片開頭防誤報與真實跌倒保留偵測 | **PASS**（`video (50)`/`(9)`/`(53)`/`Subject1_adl` 開頭 0 誤報；`video (10)`/`(64)`/`Subject1_fall` 正常觸發） |
| [scratch/test_fall_5s_cooldown.py](file:///d:/AI_Security/uagf_upfall_web_agent/scratch/test_fall_5s_cooldown.py) | 跌倒警報 5 秒冷卻機制（冷卻內靜音、逾 5 秒後可再觸發） | **PASS** |
| [scratch/test_edge_entry.py](file:///d:/AI_Security/uagf_upfall_web_agent/scratch/test_edge_entry.py) | 畫面邊緣入鏡抑制與進入中心後真實跌倒偵測 | **PASS** |
| [scratch/test_recovery_escalation.py](file:///d:/AI_Security/uagf_upfall_web_agent/scratch/test_recovery_escalation.py) | 逾時未恢復升級通報 vs 自行起身恢復解除 vs 已口頭回覆免升級 | **PASS** |
| [scratch/test_api_endpoints.py](file:///d:/AI_Security/uagf_upfall_web_agent/scratch/test_api_endpoints.py) | `/api/session`、`/api/agent-status`、`/api/chat`、`/api/no-response`、`/api/events` 與安全不洩漏金鑰檢查 | **PASS** |
