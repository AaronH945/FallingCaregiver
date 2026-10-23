# 從原 UAGF 電腦要複製哪些檔案

目標不是搬整個訓練環境，而是建立：

```text
UP-Fall UAGF Inference Runtime
```

Web 端只需要「能重現原本 UP-Fall 測試 / 推論結果」的檔案。

---

# 1. 必須複製

## A. 最佳模型權重

例如：

```text
best_model.pt
best_model.pth
checkpoint_best.pt
```

放到：

```text
external_uagf/
└── checkpoints/
    └── uagf_best.pt
```

---

## B. UAGF Model Definition

例如原專案：

```text
model/
├── uagf.py
├── stgcn.py
├── pose_transformer.py
├── cnn1d.py
├── se_block.py
├── gating.py
└── heads.py
```

完整複製到：

```text
external_uagf/
└── model/
    ├── uagf.py
    ├── stgcn.py
    ├── pose_transformer.py
    ├── cnn1d.py
    ├── se_block.py
    ├── gating.py
    └── heads.py
```

只要某個 model 檔會 import 另一個檔，就一起搬。

---

## C. 原始 UP-Fall Preprocessing

這是最重要的部分之一。

例如：

```text
preprocessing/
├── normalize.py
├── skeleton.py
├── window.py
├── transforms.py
└── dataset_utils.py
```

放到：

```text
external_uagf/
└── preprocessing/
```

必須保留：

```text
joint order
coordinate convention
normalization
window size
stride
padding
sampling
confidence handling
stream generation
```

---

## D. 原始 inference / test code

把最後真正跑出 UP-Fall 結果的：

```text
test.py
inference.py
evaluate.py
*.ipynb
```

至少複製一份。

建議放：

```text
external_uagf/
└── reference/
    ├── original_inference.py
    └── original_test.ipynb
```

這些 reference 不一定直接由 Web import。

它們的用途是確認：

```text
模型如何 build
checkpoint 怎麼 load
input shape
softmax / sigmoid
label mapping
threshold
preprocessing
```

---

## E. Config

例如：

```text
config.yaml
config.json
args.yaml
best_params.json
```

放：

```text
external_uagf/
└── configs/
```

---

## F. Label Mapping

一定要確認 UP-Fall 中：

```text
哪個 index 是 ADL
哪個 index 是 FALL
```

例如：

```json
{
  "ADL": 0,
  "FALL": 1
}
```

只是示意。

不要直接採用這個示意值。

應從原始程式複製真正 mapping。

放：

```text
external_uagf/
└── configs/
    └── labels.json
```

---

# 2. 如果有用，也必須複製

## Scaler / Statistics

例如：

```text
scaler.pkl
mean.npy
std.npy
normalization_stats.npz
```

放：

```text
external_uagf/
└── artifacts/
```

---

## XGBoost / Meta Classifier

如果 UP-Fall UAGF 最終輸出不是單純 Neural Head，
而是還接：

```text
XGBoost
Optuna-XGB
Meta classifier
```

則一起搬：

```text
xgb_model.json
xgb_model.pkl
meta_classifier.pkl
feature_scaler.pkl
feature_columns.json
```

放：

```text
external_uagf/
└── artifacts/
```

---

## Custom Graph / Adjacency

例如：

```text
graph.py
adjacency.npy
bone_pairs.json
```

放：

```text
external_uagf/
└── graph/
```

---

# 3. 不用複製

Web inference 通常不需要：

```text
完整 UP-Fall dataset
所有 training videos
training cache
tensorboard runs
wandb logs
大量 augmentation outputs
所有 epochs checkpoints
Optuna database
所有 fold intermediate files
```

除非原 inference code 實際依賴。

---

# 4. 最終建議階層

```text
uagf_upfall_web_agent/
│
├── app.py
├── config.py
├── pose_engine.py
├── uagf_adapter.py
├── session_manager.py
├── agent_service.py
├── event_store.py
├── notifier.py
│
├── static/
│   ├── index.html
│   ├── app.js
│   └── styles.css
│
├── docs/
│   ├── DESIGN.md
│   └── COPY_FROM_OLD_PC.md
│
└── external_uagf/
    │
    ├── __init__.py
    ├── my_uagf_adapter.py
    │
    ├── checkpoints/
    │   └── uagf_best.pt
    │
    ├── model/
    │   ├── uagf.py
    │   ├── stgcn.py
    │   ├── pose_transformer.py
    │   ├── cnn1d.py
    │   ├── se_block.py
    │   ├── gating.py
    │   └── heads.py
    │
    ├── preprocessing/
    │   ├── normalize.py
    │   ├── skeleton.py
    │   ├── window.py
    │   └── transforms.py
    │
    ├── graph/
    │   └── ...
    │
    ├── configs/
    │   ├── original_config.yaml
    │   └── labels.json
    │
    ├── artifacts/
    │   ├── scaler.pkl
    │   ├── mean.npy
    │   ├── std.npy
    │   ├── xgb_model.pkl
    │   └── ...
    │
    └── reference/
        ├── original_inference.py
        └── original_test.ipynb
```

實際沒有使用的檔案不用建立。

---

# 5. 搬完後先不要改模型

第一件事情是：

```text
在新電腦用原始 test/inference code
成功載入 checkpoint
```

確認同一筆 UP-Fall skeleton 的輸出與舊電腦一致。

例如：

```text
舊電腦：
P(FALL) = 0.8731

新電腦：
P(FALL) = 0.8731
```

允許極小 floating-point 誤差。

只有這一步通過後，再接 Web。

---

# 6. 對接 Web 時只修改 Adapter

理想狀況：

```text
原 UAGF 專案
       │
       ▼
my_uagf_adapter.py
       │
       ▼
Web Agent
```

不要為了 Web 重寫模型。

Web 只需要知道：

```python
result = predict_window(raw_window)
```

得到：

```python
{
    "adl_probability": ...,
    "fall_probability": ...,
    "label": "ADL" or "FALL"
}
```

---

# 7. 必須從舊電腦確認的值

請從原始 UP-Fall 程式確認以下內容：

```text
[ ] window size
[ ] stride
[ ] FPS / temporal sampling
[ ] joint count
[ ] joint order
[ ] x/y/confidence 定義
[ ] 是否 center normalization
[ ] 是否 scale normalization
[ ] 是否使用 bone stream
[ ] 是否使用 motion stream
[ ] 是否 zero-pad
[ ] 是否 interpolation
[ ] ADL label index
[ ] FALL label index
[ ] sigmoid or softmax
[ ] decision threshold
[ ] checkpoint path
[ ] 是否 scaler
[ ] 是否 XGBoost / meta classifier
[ ] 是否 subject/fold-specific checkpoint
```

不要用猜的。

---

# 8. 環境也要記錄

舊電腦建議執行：

```bash
python --version
pip freeze > requirements_old_pc.txt
```

如果使用 Conda：

```bash
conda env export > environment_old_pc.yml
```

把其中至少：

```text
torch
torchvision
numpy
opencv
scikit-learn
xgboost
```

版本留下。

新電腦不一定要全部完全相同，
但模型 runtime 若有版本相容問題時，這份紀錄非常重要。
