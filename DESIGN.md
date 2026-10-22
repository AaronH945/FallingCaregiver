# UP-Fall & Le2i UAGF Web + AI Agent 系統架構設計

## 1. 核心設計原則 (Core Design Rules)

本專案將 **UP-Fall & Le2i UAGF 跌倒偵測模型** 與 **External LLM (大型語言模型)** 結合為智慧守護系統。

### 職責嚴格隔離原則：LLM 絕不取代 UAGF！

各模組之核心權責分工如下：

- **UAGF (Motion-SE 深度學習模型)**：
  - 專注負責人體 3D 骨架動作時序特徵之 **ADL（日常生活動作）/ FALL（跌倒）機率分類**。
  - 核心權重、時序視窗與分類門檻值保持獨立運作。
- **Post-Fall Monitoring (跌倒後監控)**：
  - 倒地持續秒數計時（Ground Duration）、關節微動分析（Movement Level: LOW/MEDIUM/HIGH）、自發起身恢復姿態辨識（Recovery Posture: Upright Detection）。
- **Risk Engine + State Machine (風險引擎與狀態機)**：
  - 狀態管理：`IDLE` → `MONITORING` → `FALL_DETECTED` → `VOICE_CHECK` → `POST_FALL_MONITOR` → `EMERGENCY`。
  - 風險等級評估：`LOW` / `MEDIUM` / `HIGH` / `EMERGENCY`。
- **Fall Response Agent (守護代理人)**：
  - **Rule-First Parser**：快速路徑，常見明確指令（例如「我沒事」、「救命」、「我站不起來」）直接走確定性規則，低延遲且免去外部 API 調用。
  - **External LLM Client**：針對模糊、語意複雜或自相矛盾之自然語言（例如「我有點痛，但我應該可以自己起來」）進行語意意圖分類（`SAFE` / `HELP` / `UNCERTAIN` / `INFO` / `UNKNOWN`）、生成親切安慰之對話回覆、摘要事件說明。
- **Policy Engine (確定性安全策略引擎)**：
  - LLM 意圖僅作為決策引擎的**輸入特徵**之一，LLM 絕無最終緊急通報之決定權。
  - 綜合考量：跌倒機率、倒地時間、姿態直立恢復、運動量、LLM 意圖、逾時未回應狀態。
- **Notification Module (通報執行模組)**：
  - 模擬 SMS 簡訊、緊急電話語音、119 救護通報。
  - 僅能由 Policy Engine 決定觸發，LLM 絕不可直接呼叫通報函式。

---

## 2. 系統目標架構 (Target Architecture)

```text
Web Browser (前端)
   │
   ├── Webcam / 上傳影片 (OpenCV / HTML5 Video)
   ├── RGB 影像顯示
   ├── 純人體骨架即時繪製 (COCO-17 關節與骨幹連線)
   ├── 文字對話輸入框
   ├── 麥克風 / 瀏覽器語音辨識 (Web Speech API STT)
   ├── 語音合成朗讀 (Web Speech API TTS)
   └── Agent Status 狀態面板 (LLM連線/模型/意圖/狀態/風險)
   │
   ▼
FastAPI Backend (後端伺服器)
   │
   ├── Pose Estimation (MMPose HRNet-W48 + RTMDet GPU / YOLO-Pose)
   ├── Le2i / UP-Fall UAGF (Motion-SE 300 幀滑動視窗推論)
   ├── Fall Event Context (結構化跌倒事件上下文，不傳輸原始影格與裸骨架)
   ├── Post-Fall Monitoring (倒地秒數、關節位移量、起身判定)
   ├── Risk Engine (風險計算)
   ├── Fall Response Agent
   │       │
   │       ├── 1. Rule-Based Intent Parser (高信心快速路徑)
   │       ├── 2. External LLM Client (OpenAI 相容轉接器 / 本地備援)
   │       └── 3. LLM Fallback (連線中斷/逾時/鑑權失敗優雅降級)
   │
   ├── Deterministic State Machine (IDLE / MONITORING / VOICE_CHECK / EMERGENCY)
   ├── Deterministic Policy Engine (安全決策，計算 target_risk 與通報升級)
   └── Notification Module (DemoNotifier: 模擬 SMS / 電話 / 119 通報)
           │
           ▼
     SMS / Phone / 119 模擬通報
```

---

## 3. Fall Event Context 與隱私安全 (Security & Privacy)

為落實資安與隱私最小化原則，後端**絕不**傳送原始 RGB 影格或原始人體骨架座標陣列給外部 LLM。
傳送給 LLM 的資料僅為精簡的結構化純量與狀態數值：

```json
{
  "event_id": "FALL_001",
  "state": "VOICE_CHECK",
  "detection": {
    "model": "UAGF",
    "dataset": "Le2i",
    "adl_probability": 0.08,
    "fall_probability": 0.92,
    "decision_threshold": 0.70
  },
  "monitoring": {
    "ground_duration_sec": 12.5,
    "movement_level": "LOW",
    "recovery_detected": false
  },
  "risk": {
    "level": "HIGH"
  },
  "voice": {
    "previous_intent": null
  }
}
```

---

## 4. LLM 抽象化與轉接器設計 (Adapter Pattern)

`agent/llm_client.py` 實作通用轉接器模式，不依賴單一特定 SDK 或龐大框架（如 LangChain / CrewAI）：

- `BaseLLMProvider`：抽象基底類別。
- `OpenAICompatibleProvider`：支援標準 OpenAI、DeepSeek、vLLM、Ollama、Groq 等相容端點。
- `MockLocalProvider`：離線單元測試與體驗展示備援。
- `LLMClient`：負責構建提示詞、發送請求、嚴格透過 Pydantic `LLMResponse` 驗證 JSON 輸出格式：

```json
{
  "intent": "SAFE | HELP | UNCERTAIN | INFO | UNKNOWN",
  "reply": "給使用者的同理溫暖簡短繁體中文回覆",
  "summary": "事件狀態與使用者意圖摘要",
  "confidence": 0.95
}
```

---

## 5. 確定性逾時處理 (Deterministic NO_RESPONSE)

`NO_RESPONSE` 逾時事件**絕不**由 LLM 決定。
系統於跌倒偵測並發出語音確認後啟動倒數（30 秒）。
若逾時未收到使用者回覆：
- 若經姿態辨識受測者已自行直立起身 (`recovery_detected == True`)，系統自動維持 `LOW` 風險，不啟動通報。
- 若受測者依然倒地未恢復，Policy Engine 確定性升級為 `HIGH` / `EMERGENCY`，並觸發模擬緊急通報。

---

## 6. 六大驗收場景 (Acceptance Scenarios)

| 場景 | 輸入與情境 | 預期意圖與來源 | 預期風險與通報 | 測試結果 |
|---|---|---|---|---|
| **TEST A** (正常 ADL) | 正常行走/起立 | - | Risk: `LOW`，無警報、無通報 | **PASS** |
| **TEST B** (跌倒後確認平安) | UAGF 跌倒後回覆「我沒事」 | `SAFE` (`RULE`) | Risk 降為 `LOW`，警報解除，維持監控 | **PASS** |
| **TEST C** (跌倒後主動求救) | UAGF 跌倒後回覆「我起不來，請幫我」 | `HELP` (`RULE`) | Risk 升為 `HIGH`/`EMERGENCY`，觸發模擬 SMS/電話/119 | **PASS** |
| **TEST D** (語意模糊歧義) | 使用者回覆「我有點痛，但我應該可以自己起來」 | `UNCERTAIN` (`LLM`) | 外部 LLM 分析，產生撫慰回覆，由 Policy Engine 決定維持戒備 | **PASS** |
| **TEST E** (逾時無回應) | 跌倒後 30 秒無回覆且倒地未起身 | `NO_RESPONSE` (`TIMEOUT`) | 確定性計時器觸發，Policy Engine 升級緊急通報 | **PASS** |
| **TEST F** (LLM 離線故障) | 模擬網路斷線 / API 金鑰失效 | `FALLBACK` | 優雅降級為確定性規則備援，主監控推論迴圈絕不崩潰 | **PASS** |
