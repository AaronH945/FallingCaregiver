# Le2i UAGF Motion-SE 推論套件

由 UP-Fall 版本轉為 Le2i 的獨立完整套件。原 UP-Fall 資料夾未修改。逐檔說明見 `DIFF.md`，文字差異見 `upfall_to_le2i.patch`，包含二進位權重的完整替換清單見 `changes.json`。

## 使用

```bash
cd uagf_forward_le2i
python -m pip install -r requirements.txt
python verify_runtime.py
python inference.py external_uagf/verification/sample.npz --seed 42 --fold 1
```

亦可使用：

```python
from external_uagf.my_uagf_adapter import predict_window
result = predict_window(raw_window)  # numpy (T,17,3): x/width, y/height, confidence
```

預設 seed 42 / fold 1，驗證樣本 P(FALL)=`0.3296392858028412`、閾值=`0.7`、預測 ADL。15 組權重皆 strict 載入成功，預設模型的原 notebook／runtime 前處理完全一致，機率在 atol=1e-7、rtol=1e-6 內一致。`original_pc_output.json` 保留此次測量結果。

## 檔案

- `external_uagf/checkpoints/`：Le2i 的 3 seeds × 5 folds 權重及結果；各折閾值見 `configs/runtime.json`。
- `external_uagf/model/uagf.py`：完整 Motion-SE 三專家模型，與 UP-Fall 版相同。
- `external_uagf/preprocessing/le2i.py`：原 notebook 前處理；只更名模組，計算內容不變。
- `external_uagf/configs/`：Le2i 設定、真實標籤 ADL=0/FALL=1、共同 COCO-17 圖拓樸。
- `external_uagf/verification/`：Le2i fold 1 測試骨架與核對結果。
- `external_uagf/reference/`：原始多資料集 notebooks、原推論函式及 Le2i 實驗紀錄。
- `external_uagf/pose_assets/`：原套件的 MMPose HRNet config／權重，保留不變。
- `requirements_old_pc.txt`、`environment_old_pc.json`：原電腦環境紀錄，不應把含本機路徑的 pip freeze 直接當成可攜式安裝清單。
- `manifest.json`：此套件檔案 SHA256。

## 資料與部署約定

Le2i 目前使用整段 clip、來源影片分組的五折實驗，不是已驗證的受試者獨立測試。預設 fold 是固定重現選擇，沒有以外部測試分數挑選最佳模型，也不是全資料重新訓練的部署模型。

COCO-17 X/Y/confidence、M=1、T=300、Joint/Bone/Motion、髖部中心化和95百分位尺度正規化均與 UP-Fall 版本相同。短序列尾端補零，長序列均勻抽 300 幀；沒有固定 FPS 重取樣或插值。原訓練未定義 sliding stride，因此保留 null，Web 的視窗排程需另行制定及驗證。未使用 XGBoost 或外部 scaler。

Web 整合時替換 `external_uagf/`，adapter module 仍為 `external_uagf.my_uagf_adapter`。`UAGF_SEED`、`UAGF_FOLD`、`UAGF_DEVICE` 可選模型。Web 的 FALL_THRESHOLD 應保持 unset，或設為對應模型的閾值；不可沿用 UP-Fall 的 0.805。Web 原有 YOLO pose extractor 仍與原 MMPose 不同，此套件沒有更動 Web 專案，也未驗證從攝影機到預測的等價性。

文字 patch 不包含二進位權重。最簡單的移轉方式是複製整個新資料夾，不要只套用 patch。
