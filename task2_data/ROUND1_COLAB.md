# Task 2 第一輪 Colab

共 16 組。固定訓練 **99,994 局**，按段位各取約 10,000 局。另從原 train split 劃出互斥棋手作為 inner tuning，固定 800 位 validation 棋手僅用於最後一輪比較。Launcher 以官方 v1.1 CSV 重建切分和選樣，並比對選樣清單的 SHA-256。

## 模型清單

| 輸入 | 模型 1 | 模型 2 |
|---|---|---|
| 純 SGF 摘要 | LightGBM | 累積有序 logistic |
| SGF 落子 token | 1D CNN | Transformer |
| SGF 逐手棋規特徵 | 1D CNN | Shapelet 距離 + 累積有序 logistic |
| SGF 棋盤 | 2D CNN + 時間平均 | 2D CNN + 時間卷積 |
| 432 維 HumanSL 棋局摘要 | LightGBM | 累積有序 logistic |
| SGF 摘要 + 432 維 HumanSL | LightGBM | 累積有序 logistic |
| 多局 432 維 HumanSL 向量 | 逐局 MLP + 棋袋平均 | 同一逐局 MLP + 棋袋 attention |
| SGF 棋盤 + 432 維 HumanSL | 棋盤時間平均 + 逐局向量融合 | 棋盤時間卷積 + 逐局向量融合 |

每局最多重播前 160 手。token 和規則序列使用這段前綴，棋盤模型在這段前綴最多均勻抽 16 個盤面。棋盤的時間卷積沿抽樣盤面運作。快取 HumanSL 的時間範圍和最多 48 個位置的採樣維持原來設定。這輪沒有八 profile 的逐手 HumanSL、前作 HumanSL GRU、空間 policy maps，或可依手數重切的 HumanSL cache。

所有模型使用同一個 expected-score decoder。神經模型用 SORD；表格模型依各自的原生目標訓練。輸出各模型的可訓練參數與訓練時間。前綴的棋子重播用現有棋盤引擎做基本合法性檢查；若出錯則截於失敗手前，並在資料報表記錄數量。

## 用 Colab CLI 啟動

先在現有 GPU session 掛載 Drive，準備原始十份 `train_*.csv` 和原有的 `humansl48-task1-drive.zip`。上一個 Task 1 session 曾使用 `/content/drive/MyDrive/GoTask1/full/humansl48-task1-drive.zip`；用下列 `test` 核對這個 session 的實際位置。程式會直接讀 ZIP 內的 raw NPZ。保留原 ZIP 可供其他實驗重用。

以下在有 `colab` 的本機 WSL／Linux shell 執行。已有 CUDA session 時，設定它的名稱並跳過 `colab new`。Drive 掛載可能需要在互動終端完成 Google 授權。

```bash
uv tool install google-colab-cli
SESSION=task2
colab new -s "$SESSION" --gpu L4
colab drivemount -s "$SESSION"
colab ssh -s "$SESSION" -- git clone --branch dev-wang --single-branch https://github.com/goog-msft-fb-nvda-aapl/aicup2026-go-task1.git /content/aicup2026-go-task1
colab ssh -s "$SESSION"
```

如果 VM 已經有 `dev-wang` checkout，在 VM 執行 `git -C /content/aicup2026-go-task1 pull --ff-only origin dev-wang`。

以下在上述 **VM shell** 執行。第一個路徑填 VM 或 Drive 上放十份 CSV 的目錄。

```bash
export TASK2_SGF_DIR=/content/drive/MyDrive/GoTask1/full/training
export TASK2_HSL_CACHE=/content/drive/MyDrive/GoTask1/full/humansl48-task1-drive.zip
export TASK2_OUTPUT=/content/drive/MyDrive/GoTask2/round1
export TASK2_WORK=/content/task2-round1-prepared
test -f "$TASK2_SGF_DIR/train_D.csv" && test -f "$TASK2_HSL_CACHE" &&
  mkdir -p "$TASK2_OUTPUT" &&
  nohup bash /content/aicup2026-go-task1/task2_data/run_colab.sh >>"$TASK2_OUTPUT/run.log" 2>&1 </dev/null &
```

```bash
tail -f "$TASK2_OUTPUT/run.log"
```

預設跑完 16 組，每組神經模型 5 epoch。若要指定部分模型，在 launcher 後加 `--models sgf_tab_lgbm hsl_tab_lgbm sgf_hsl_tab_lgbm`。同一資料與設定用相同輸出路徑可續跑。神經模型每 epoch 保存 checkpoint，已完成的模型會跳過。同一 VM 的重複啟動會被本機鎖擋住。不同 VM 各自使用不同的輸出目錄；續跑前先確認舊 VM 已停止。VM 回收後，留在 Drive 的 checkpoint 仍可用；VM 本機的 SGF 張量會重建，仍不會重新執行 HumanSL。重啟前先看 `run.log` 確認目前狀態。

首次啟動會在 `TASK2_WORK` 建立 `split_v1`、`selection.json` 和輸入張量。若已有本專案所產生的固定 split，可用 `TASK2_SPLIT` 指定目錄。訓練前會核對選樣雜湊。

## 結果

- `data_summary.json` 記錄訓練、inner tune 與驗證筆數，及重播截斷數。
- `summary.csv`、`paired_deltas.csv` 報分數、MAE，以及以棋手配對 bootstrap 的分數差。
- 每個模型有 `history.csv` 或 `inner_metrics.json`，及 `groups.csv`、混淆矩陣、逐題機率與預測。所有局數都有獨立結果，另有能組成 20 局的共同棋手比較。
- `leave_one_game.csv` 以相同棋袋逐局移除，並指定固定的隨機控制局。相鄰段位的期望得分差採一致定義。
- LightGBM 匯出 TreeSHAP 的 raw-logit 差與成組 permutation；ordinal 匯出係數與同樣的 feature-group permutation。Shapelets 匯出模板來源與棋譜上最近匹配的手數。
- token、規則時間序列及棋盤模型匯出固定窗口遮蔽效果。最高影響窗口由同一次掃描找出，屬探索性結果。棋盤模型另外畫固定個案的帶正負號 Grad-CAM。
- 快取 HumanSL 只有逐局平均，因此它的歸因可到棋局或殘差特徵群。棋盤融合的空間圖描述 SGF 棋盤分支。

正式報分採同一份封存 validation。若往後以這份分數調整模型、特徵或融合，另留獨立測試集確認。
