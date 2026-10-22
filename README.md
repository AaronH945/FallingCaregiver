# UP-Fall & Le2i UAGF 智慧跌倒監控 Web + AI Agent

本專案整合 **Le2i / UP-Fall UAGF (Motion-SE) 深度學習跌倒偵測模型** 與 **External LLM (大型語言模型) 語音守護代理人**，建構端到端瀏覽器即時跌倒偵測、自然語言守護互動、確定性安全應變與模擬通報系統。

---

## 1. 核心設計原則：LLM 絕不取代 UAGF！

系統實施嚴格職責隔離：

- **UAGF (Motion-SE 深度學習模型)**：
  - 專注人體骨架 3D 時序特徵之 **ADL（日常活動）/ FALL（跌倒）分類**。
  - 模型權重與判定門檻值獨立運作，不受 LLM 影響。
- **Post-Fall Monitoring (跌倒後監控)**：
  - 倒地持續秒數計時（Ground Duration）、關節微動程度（Movement Level）、自主直立起身恢復辨識（Recovery Posture）。
- **Risk Engine + State Machine (風險引擎與狀態機)**：
  - 確定性管理事件生命週期（`IDLE` → `MONITORING` → `FALL_DETECTED` → `VOICE_CHECK` → `POST_FALL_MONITOR` → `EMERGENCY`）。
- **Fall Response Agent + External LLM (守護代理人)**：
  - **Rule-First Parser**：常見明確指令（如「我沒事」、「救命」、「起不來」）由確定性規則直接解析，低延遲且免呼叫外部 API。
  - **External LLM Client**：針對模糊、語意複雜或自相矛盾之自然語言（如「我有點痛，但我應該可以自己起來」）進行語意意圖分類（`SAFE` / `HELP` / `UNCERTAIN` / `INFO` / `UNKNOWN`）、生成親切安慰對話回覆、摘要事件說明。
- **Policy Engine (安全策略決策引擎)**：
  - LLM 意圖僅作為決策引擎的**輸入特徵**，安全關鍵決策（如通報與風險升級）由 Policy Engine 確定性評估。
- **Notification Module (通報執行模組)**：
  - 模擬 SMS 簡訊、緊急電話語音、119 救護通報。LLM 絕不直接觸發通報。

---

## 2. 系統架構 (Target Architecture)

```text
Skeleton (2D Pose)
   ↓
UAGF (Motion-SE 時序模型)
   ↓
Fall Event Context (結構化純量事件上下文，不傳輸原始影格與骨架)
   ↓
Fall Response Agent
   ├── Rules (高信心確定性規則優先)
   ├── External LLM (OpenAI-compatible 轉接器 / 本地備援)
   ├── State Machine (狀態機轉換)
   └── Policy Engine (確定性安全與通報決策)
   ↓
Web / Voice (STT & TTS) / Notification (SMS · Phone · 119)
```

---

## 3. 模組架構

```text
uagf_upfall_web_agent/
│
├── app.py                     # FastAPI 伺服器 (REST API + WebSocket)
├── config.py                  # 系統環境與 LLM 參數組態
├── pose_engine.py             # MMPose HRNet-W48 + RTMDet / YOLO-Pose 姿態辨識
├── session_manager.py         # 連線狀態、跌倒後監控與 Fall Event Context 建構
├── uagf_adapter.py            # UAGF 模型推論介面
├── notifier.py                # 模擬 SMS / Phone / 119 通報模組
├── event_store.py             # SQLite 事件資料庫 (支援延伸審計欄位)
│
├── agent/                     # AI Agent 模組
│   ├── __init__.py
│   ├── schemas.py             # Pydantic 結構定義 (FallEventContext, LLMResponse 等)
│   ├── llm_client.py          # 通用 LLMClient (OpenAI 相容轉接器 / 本地備援)
│   ├── prompt_builder.py      # 緊湊結構化提示詞建構器
│   ├── policy_engine.py       # 確定性安全與緊急應變策略引擎
│   └── fall_response_agent.py # Rule-First 分流、LLM 調用、容錯備援與日誌
│
├── static/                    # 本地 Web 前端
│   ├── index.html             # RGB + Skeleton + Agent Status + 守護對話
│   ├── app.js                 # WebSocket 串流、Web Speech STT/TTS、狀態面板
│   └── styles.css
│
├── docs/                      # GitHub Pages 線上版 (支援線上體驗與自訂後端連線)
└── scratch/                   # 驗收測試與除錯腳本
```

---

## 4. 環境變數設定 (.env)

系統支援標準 OpenAI 相容 API（包含 OpenAI, DeepSeek, vLLM, Ollama, Groq 等）。請於 `.env` 中設定：

```ini
# -----------------------------
# Pose (mmpose or yolo)
# -----------------------------
POSE_ENGINE=mmpose
POSE_CONFIG=external_uagf/pose_assets/td-hm_hrnet-w48_8xb32-210e_coco-256x192.py
POSE_CHECKPOINT=external_uagf/pose_assets/td-hm_hrnet-w48_8xb32-210e_coco-256x192-0e67c616_20220913.pth
POSE_DET_MODEL=rtmdet_tiny_8xb32-300e_coco

# -----------------------------
# UAGF 跌倒偵測
# -----------------------------
UAGF_ADAPTER_MODULE=external_uagf.my_uagf_adapter
UAGF_WINDOW_SIZE=300
UAGF_STRIDE=10
UAGF_CHECKPOINT=external_uagf/checkpoints/seed_42/fold1_best.pt

# -----------------------------
# External LLM Agent
# -----------------------------
LLM_ENABLED=true
LLM_PROVIDER=openai
LLM_API_KEY=your_openai_api_key_here
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1
LLM_TIMEOUT_SEC=15
LLM_TEMPERATURE=0.2
```

> **安全與隱私注意事項**：
> - API Key 僅由後端讀取，**絕對不會洩漏至前端瀏覽器**。
> - 送至 LLM 的內容僅包含純量事件特徵與文字訊息，**絕無原始影像或人體裸骨架資料**。

---

## 5. 啟動方式

1. 啟動後端伺服器：
```bash
python app.py
# 或點擊執行
start_server.bat
```

2. 開啟瀏覽器存取本機介面：
```text
http://127.0.0.1:8000/
```

亦可由 GitHub Pages 前端切換「連接後端伺服器」連線至 `http://127.0.0.1:8000`。

---

## 6. 六大驗收場景驗證 (Acceptance Test Suite)

執行自動化端到端驗收測試：
```bash
python scratch/test_agent_scenarios.py
```

驗證結果：
- **TEST A (Normal ADL)**: [PASS] 正常行走/起立姿態維持常態監控，無語音警報、無通報。
- **TEST B (FALL + SAFE)**: [PASS] 跌倒後回覆「我沒事」，Rule-First 快速解析為 SAFE，警報解除，維持日常監控。
- **TEST C (FALL + HELP)**: [PASS] 跌倒後回覆「我起不來，請幫我」，Rule-First 解析為 HELP，風險升級並觸發模擬 SMS、電話與 119 通報。
- **TEST D (Ambiguous Language)**: [PASS] 模糊語句「我有點痛，但我應該可以自己起來」自動交由 External LLM 分析意圖與生成撫慰回覆，且 LLM 無權直接發動通報。
- **TEST E (NO RESPONSE)**: [PASS] 跌倒後 30 秒無回覆且姿態未恢復，確定性計時器觸發，Policy Engine 確定性升級緊急應變。
- **TEST F (LLM Offline Fallback)**: [PASS] 模擬 API 連線中斷或鑑權失敗時，Agent 自動優雅降級為確定性備援規則，主監控推論迴圈絕不崩潰。
