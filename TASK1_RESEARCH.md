# Task 1 棋手辨識訓練

在同一份棋手互斥的資料切分上訓練 M1 Coordinate Transformer、M2 HumanSL residual MLP 和 M3 融合模型。三個模型都用 ArcFace。M1 與 M3 使用相同規格的座標 encoder，各自隨機初始化。M2 與 M3 共用凍結的 HumanSL 特徵，每盤最多取 40 個狀態，從前 200 手抽取。

| 資料 | 正式設定 |
| --- | --- |
| Train | 600 位棋手各 50 盤，共 30,000 盤 |
| Validation | 200 位棋手各 10 盤參考及 10 盤待辨識棋譜。每人分成 5、3、2 盤三題 |
| Test 原始池 | Public 和 Private 各 400 名候選人、400 題，每名候選人提供 100 盤參考，每題 5 至 20 盤 |
| Test 新增池 | Public 和 Private 各 400 名候選人、400 題，每名候選人提供 10 盤參考，每題 1、2、3 或 5 盤 |

測試題使用 training data 的保留棋手，四個池共 1,600 題。新增池的候選人數採 400 作為模擬設定。各池的題目盤數採均衡配置。所有切分及題目共用 seed 42，依正規化的完整走法雜湊去重。只取 19 路、HD 0–1、至少 40 手且符合現行 HumanSL 重播輸入的棋譜。遇到重播錯誤會回報原始 CSV 與列號。

## Colab CLI

在 WSL 或 Linux 安裝 [Google Colab CLI](https://github.com/googlecolab/google-colab-cli)。在已包含本次變更的 checkout 中使用以下流程。

```bash
uv tool install google-colab-cli
colab new -s go-task1 --gpu L4
colab drivemount -s go-task1
colab ssh -s go-task1 -- git clone --branch dev-wang --single-branch https://github.com/goog-msft-fb-nflx-nvda-aapl/aicup2026-go-task1.git /content/aicup2026-go-task1
colab ssh -s go-task1 -- bash /content/aicup2026-go-task1/code/scripts/30_task1_research.sh smoke
colab ssh -s go-task1 -- bash /content/aicup2026-go-task1/code/scripts/30_task1_research.sh full
```

若 VM 已經 clone 了 `main`，在現有目錄抓取並切換到 `dev-wang`，再執行上面的 smoke 指令。

```bash
colab ssh -s go-task1 -- git -C /content/aicup2026-go-task1 fetch origin refs/heads/dev-wang:refs/remotes/origin/dev-wang
colab ssh -s go-task1 -- git -C /content/aicup2026-go-task1 switch --track origin/dev-wang
```

若變更尚在本機，可用 `colab upload` 把新增的 `tools/task1_*.py` 與 `code/scripts/30_task1_research.sh` 傳到同名 repo 目錄。Launcher 使用 Colab runtime 的 CUDA PyTorch 與 NumPy，並自動從 [資料 release](https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/tag/v1.1) 和模型 release 下載並核對 SHA256。也可用 `TASK1_TRAINING_DIR` 指定 VM 上已有的 CSV 目錄。資料集 README 說明競賽使用範圍。 [資料集說明](https://github.com/AILAB-NDHU/aicup2026-go-dataset)

`smoke` 使用縮減資料、兩個 epoch、每盤一個 HumanSL 狀態。正式流程預設 20 個 epoch。也可傳入第二個參數 `prepare`、`human`、`m1`、`m2` 或 `m3` 執行單一階段。需要調整記憶體時可設定 `TASK1_BATCH`、`TASK1_HUMAN_BATCH` 和 `TASK1_WORKERS`，訓練 batch size 在同一次續訓期間須一致。

## 續跑與結果

VM 的工作目錄默認為 `/content/task1-smoke` 或 `/content/task1-full`。Drive 使用 `MyDrive/GoTask1/smoke` 或 `MyDrive/GoTask1/full`。重連後掛載同一個 Drive，再執行相同命令，即可取回 split、HumanSL shards 與最新 epoch 的訓練狀態。每個模式同時只運行一個寫入流程。

- `split.json` 記錄玩家、題目、棋局來源與走法雜湊，`moves.npz` 保存模型輸入。
- `human/*.npy` 保存可續跑的 residual 分片。
- 各模型的 `latest.pt` 可續訓，`best.pt` 以 validation 的官方加權分數選出。
- 各模型的 `metrics.json` 提供每池、public、private 與整體的官方加權分數、Top-1、Top-5 和 MRR。`predictions.csv` 使用 `question_id,top_1,...,top_5` 欄位。

[官方格式及計分](https://github.com/AILAB-NDHU/AICup-2026-Tutorial/blob/main/README.md)
