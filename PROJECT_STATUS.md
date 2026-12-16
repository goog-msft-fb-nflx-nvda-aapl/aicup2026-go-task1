# Project status

## Task 2 段位預測

第一輪已備妥 16 組模型的訓練、分析與可解釋性流程。官方 v1.1 訓練棋譜限 19 路、`HD[0]` 或 `HD[1]`，按棋手分成 858,148 局 train 和 105,431 局 validation。第一輪固定從 train 選出 99,994 局，另用 3,325 局、棋手互斥的 inner tuning。封存 validation 有 800 位棋手、2,636 個 5／10／15／20 局棋袋。這份 validation 若用於決定後續模型或融合，需要額外的獨立測試確認。

重用先前完成的 432 維逐局 HumanSL 殘差快取。既有快取覆蓋全部 963,579 局合格棋譜。逐手與棋盤表示由 SGF 重播取得。第一輪 16 組採純 SGF、現成逐局 HumanSL、或兩者融合。

本機以 80 局訓練樣本驗證 16 組皆能完成訓練、評估與各自的解釋輸出，並驗證重跑可跳過 16 組完成項目。該測試用 CPU 和 Python 重播。約 10 萬局正式實驗、Colab CUDA 與 Linux C++ 快速重播待在 VM 驗證。目前沒有第一輪的正式分數。

[資料切分規格](task2_data/README.md) · [Colab CLI 與續跑](task2_data/ROUND1_COLAB.md) · [固定選樣 SHA-256](task2_data/round1_selection.sha256)

## Task 1 棋手辨識

M1、M2、M3 的訓練、Colab 與續跑手冊在 [Task 1 research training](TASK1_RESEARCH.md)。競賽已接受的結果、發布權重和重現範圍見 [競賽 README](README.md)。
