# Project status

## Task 2 段位預測

第一輪已備妥 16 組模型的訓練、分析與可解釋性流程。官方 v1.1 訓練棋譜限 19 路、`HD[0]` 或 `HD[1]`，按棋手分成 858,148 局 train 和 105,431 局 validation。第一輪固定從 train 選出 99,994 局，另用 3,325 局、棋手互斥的 inner tuning。封存 validation 有 800 位棋手、2,636 個 5／10／15／20 局棋袋。這份 validation 若用於決定後續模型或融合，需要額外的獨立測試確認。

重用先前完成的 432 維逐局 HumanSL 殘差快取。既有快取覆蓋全部 963,579 局合格棋譜。逐手與棋盤表示由 SGF 重播取得。第一輪 16 組採純 SGF、現成逐局 HumanSL、或兩者融合。

第一輪已在 Colab Tesla T4 跑完，16 組共用 2,636 個驗證棋袋，端到端 23 分 21 秒。HumanSL 逐局 attention 得 0.5866，逐局平均得 0.5817；差值 0.0049 的棋手配對 95% 區間為 [−0.0052, 0.0150]。完整分析保留於第一輪的 Colab 輸出。

[資料切分規格](task2_data/README.md) · [Colab CLI 與續跑](task2_data/ROUND1_COLAB.md) · [固定選樣 SHA-256](task2_data/round1_selection.sha256)

第一輪後續的 [HumanSL 容量／資料量比較](task2_data/HUMANSL_SCALING.md) 使用同一份逐局快取，對照 3.4 萬與 49.4 萬參數，及 10／30／70 萬局。兩個容量共用最多 15 epochs 和 patience 5。正式 Colab 訓練由操作者啟動。

## Task 1 棋手辨識

M1、M2、M3 的訓練、Colab 與續跑手冊在 [Task 1 research training](TASK1_RESEARCH.md)。競賽已接受的結果、發布權重和重現範圍見 [競賽 README](README.md)。
