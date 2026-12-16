# HumanSL 容量與資料量比較

同一個逐局 MLP 加棋袋 attention，hidden width 64 和 512 各為 **33,835** 和 **493,931** 個可訓練參數。預設分別跑 10／30／70 萬局，共六組。10 萬組沿用第一輪雜湊鎖定的 **99,994 局**；兩個較大子集在同一批棋手切分內巢狀擴大，每段位約取等量棋局。第一輪每個棋手／段位／執色群最多 40 局，擴充時先讓更多群進入，再逐級放寬上限。保留第一輪 200 位 inner-tuning 棋手與 800 位 validation 棋手。

兩個容量使用相同的 batch、學習率、SORD、seed 與 epoch 政策，從頭訓練。每組最多 **15 epochs**，inner 競賽分數連續 **5 epochs** 無改善便停，最後用各自的最佳 epoch 報外層驗證結果。不同資料量每 epoch 所含的更新數不同，`history.csv` 保留每個 epoch 的棋袋數和時間。這組比較衡量相同訓練政策下的效果，可以從訓練曲線再檢查較大容量是否需要不同的學習率或更多更新。

程式只讀現有 432 維 HumanSL 的 NPZ 或 ZIP，從已固定的 manifest 取棋局長度、執色和讓子。全程無需執行 HumanSL，也不會重播棋盤。

## Colab CLI

沿用 [第一輪手冊](ROUND1_COLAB.md) 的建立 session、掛載 Drive 與 clone 步驟。已經有 checkout 時，先在 Colab VM 的 shell 更新分支。

```bash
git -C /content/aicup2026-go-task1 pull --ff-only origin dev-wang
export TASK2_HSL_CACHE=/content/drive/MyDrive/GoTask1/full/humansl48-task1-drive.zip
export TASK2_SGF_DIR=/content/drive/MyDrive/AICUP2026_GoRank_Input/training
export TASK2_SCALE_OUTPUT=/content/drive/MyDrive/GoTask2/humansl_scaling
export TASK2_SCALE_WORK=/content/task2-humansl-scaling
mkdir -p "$TASK2_SCALE_OUTPUT"
nohup bash /content/aicup2026-go-task1/task2_data/run_humansl_scaling.sh >>"$TASK2_SCALE_OUTPUT/run.log" 2>&1 </dev/null &
tail -f "$TASK2_SCALE_OUTPUT/run.log"
```

若 VM 已有固定 split，可另外設定 `TASK2_SPLIT` 指向該目錄。只想先訓練 10 萬組時，在 launcher 後、重新導向前加 `--run-sizes 100000`。這仍會先整理預設三個子集共用的最大快取。若也想先只準備 10 萬局，改成 `--sizes 100000`，並使用獨立的工作與結果目錄。

相同設定重啟會續訓並略過已完成的組合。每組有 `best.pt`、`resume.pt`、`history.csv`、分組分數、混淆矩陣和逐局移除解釋。總表 `summary.csv` 記錄容量、資料量、最佳 epoch、競賽分數和耗時。`paired_deltas.csv` 以棋手抽樣計算同資料量的容量差，以及同容量的相鄰資料量差。
