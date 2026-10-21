# UP-Fall UAGF Web + AI Agent Design

## 1. 專案目標

將既有的 **UP-Fall UAGF 跌倒偵測模型** 整合成一個可由瀏覽器操作的智慧跌倒監控系統。

使用者可以：

- 使用 Webcam
- 上傳一段影片
- 同時觀看 RGB 畫面與純骨架畫面
- 查看 ADL / FALL 機率
- 與 AI Agent 使用文字對話
- 使用瀏覽器 STT 語音輸入
- 使用瀏覽器 TTS 語音輸出
- 查看 ADL / FALL 事件紀錄
- 跌倒發生後進入語音確認
- 模擬 SMS / 電話 / 119 通知流程

---

# 2. 核心原則

UAGF 負責：

```text
ADL / FALL detection
```

AI Agent 負責：

```text
Fall Event
→ Risk
→ Voice Interaction
→ User Response
→ Notification
→ Event Log
```

LLM 不取代 UAGF。

---

# 3. Workflow

```text
Webcam / Uploaded Video
          │
          ▼
      RGB Frame
          │
          ▼
   Pose Estimation
          │
          ▼
    Skeleton Frame
          │
          ▼
 UP-Fall preprocessing
          │
          ▼
  Sliding Window Buffer
          │
          ▼
        UAGF
          │
     ┌────┴────┐
     ▼         ▼
    ADL       FALL
               │
               ▼
       Fall Event Manager
               │
               ▼
        Risk Assessment
               │
               ▼
       Voice Interaction
               │
       「您還好嗎？」
               │
        ┌──────┼──────────┐
        ▼      ▼          ▼
       SAFE   HELP    NO_RESPONSE
        │      │          │
        │      └────┬─────┘
        │           ▼
        │   Emergency Response
        │           │
        │     ┌─────┼───────┐
        │     ▼     ▼       ▼
        │    SMS   Phone    119
        │   Demo    Demo    Demo
        │
        ▼
  Continue Monitoring
        │
        ▼
    Event Record
```

---

# 4. Web UI

```text
┌──────────────────────────────────────────────┐
│ UP-Fall UAGF 智慧跌倒監控 AI Agent         │
├──────────────────────┬───────────────────────┤
│ RGB                  │ Skeleton              │
│                      │                       │
│ Webcam / Video       │ Pure skeleton         │
│                      │                       │
├──────────────────────┼───────────────────────┤
│ AI Agent             │ Event Log             │
│                      │                       │
│ User: 我沒事         │ ADL                   │
│ AI: 持續監控中       │ FALL                  │
│                      │ Notifications         │
│ 🎤 STT   🔊 TTS      │ SMS / Phone / 119     │
└──────────────────────┴───────────────────────┘
```

---

# 5. UAGF Runtime Rule

Web 系統不得自行猜測 UP-Fall 模型的輸入。

必須從原始 UP-Fall UAGF 專案複製：

```text
window size
stride
joint topology
joint order
normalization
coordinate convention
padding / interpolation
label mapping
decision threshold
checkpoint
model definition
inference code
```

---

# 6. Required Runtime Interface

Web scaffold 傳入：

```python
raw_window.shape
==
(T_web, 17, 3)
```

這只是 Web Pose Buffer。

`external_uagf/my_uagf_adapter.py` 必須把它轉成：

```text
原始 UP-Fall UAGF 模型真正需要的 tensor
```

然後回：

```python
{
    "adl_probability": 0.08,
    "fall_probability": 0.92,
    "label": "FALL",
    "decision_threshold": ...,
    "source": "UPFALL_UAGF"
}
```

---

# 7. Agent Flow

## ADL

```text
UAGF = ADL
→ continue monitoring
→ optional event record
```

## FALL

```text
UAGF = FALL
→ create Fall Event
→ risk assessment
→ TTS:
  「偵測到您可能跌倒，您還好嗎？」
```

## SAFE

```text
User:
「我沒事」

→ SAFE
→ lower risk
→ continue monitoring
```

## HELP

```text
User:
「我需要幫忙」

→ HELP
→ simulate emergency notification
```

## NO RESPONSE

```text
No response after timeout
→ HIGH risk
→ simulate emergency notification
```

---

# 8. Emergency Simulation

開發 / Demo 階段：

```text
SIMULATED_SMS
SIMULATED_PHONE_CALL
SIMULATED_119_REPORT
```

全部只能顯示在 Web UI。

不能真的自動向 119 發送通報。

---

# 9. Architecture

```text
Browser
│
├── Webcam
├── Uploaded Video
├── Web Speech STT
└── Browser TTS
        │
        ▼
FastAPI
        │
        ├── PoseEngine
        │
        ├── Skeleton Buffer
        │
        ├── UAGF Adapter
        │       │
        │       ▼
        │   Copied UP-Fall Runtime
        │
        ├── Event Manager
        ├── Risk Agent
        ├── Voice Agent
        ├── Emergency Agent
        └── SQLite Event Store
```

---

# 10. Important Safety Boundary

```text
UAGF
→ detects

Agent
→ manages

Rule Engine
→ decides notification

LLM / Conversation
→ explains and interacts
```

不要讓 LLM：

- 直接從 raw skeleton 判斷跌倒
- 修改 UAGF probability
- 自動直接通報真實 119
- 繞過 deterministic emergency policy

---

# 11. Future Extensions

下一階段可加入：

- Post-fall LYING detection
- SITTING_UP
- STANDING
- WALKING
- Recovery state machine
- User / caregiver account
- Real LINE notification adapter
- Event clip saving
- Dashboard timeline
- Confidence graph
- UAGF expert-head / gate visualization
- LLM caregiver summary
