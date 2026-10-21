# UP-Fall → Le2i：哪些檔案要換？

此資料夾是完整 Le2i 套件，可以獨立搬移。來源 UP-Fall 套件目前位於 `uagf_upfall_web_agent/uagf_forward/`，沒有修改。

| 路徑 | 動作 | 原因 |
|---|---|---|
| `external_uagf/checkpoints/seed_*/fold*_best.pt` | 替換全部 15 份 | 使用在 Le2i 訓練的權重，不能只改資料集名稱 |
| `external_uagf/checkpoints/seed_*/fold*_result.json` | 替換全部 15 份 | 對應 Le2i 的閾值、指標及來源紀錄 |
| `external_uagf/configs/runtime.json` | 更新 | dataset、15 組權重來源、各折 threshold、影片分組協定 |
| `external_uagf/my_uagf_adapter.py` | 更新 | import 改為 preprocessing.le2i，函式改名，來源改為 LE2I_UAGF_MOTION_SE |
| `external_uagf/preprocessing/upfall.py` | 更名為 `le2i.py` | 內容原樣保留，兩資料集原程式使用相同數學前處理 |
| `external_uagf/verification/*` | 替換 | 換成 Le2i 測試骨架、來源及原電腦預測結果 |
| `verify_runtime.py` | 更新 | 呼叫 Le2i adapter；Web 介面測試先把原 NPZ canonicalize 為 COCO-17 |
| `external_uagf/reference/*_upfall_*.json` | 移除並新增 Le2i 對應紀錄 | 避免把 UP-Fall 結果當成 Le2i 結果 |
| `README.md`、`manifest.json` | 更新 | 用法、驗證數值、檔案雜湊 |

以下保持相同：`model/uagf.py`、`configs/constants.py`、`configs/labels.json`（ADL=0、FALL=1）、`inference.py`、環境需求、MMPose 資產、原多資料集 notebooks。

預設 seed 42 / fold 1：threshold **0.805 → 0.7**。這不是所有 fold 共用的閾值，每個 fold 都有自己原驗證集選出的值。

`upfall_to_le2i.patch` 提供 UTF-8 文字檔的 unified diff（包含模組更名的刪除／新增）。`changes.json` 列出所有不同檔案，包含不能放進文字 patch 的權重與 NPZ。複製完整套件即可，不需要先套 patch。

如果更新現有 Web 專案：使用新的 external_uagf 套件，保留相同 adapter module 設定；FALL_THRESHOLD 改用 Le2i 對應 fold 的值或保持 unset。不要同時在 Python path 放入兩份同名 external_uagf 套件。
