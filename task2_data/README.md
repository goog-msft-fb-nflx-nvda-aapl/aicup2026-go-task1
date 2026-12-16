# Task 2 資料切分

`split_v1` 以官方 v1.1 訓練 CSV 建立本地 train／validation。Colab launcher 會用操作者提供的原始 CSV 重建切分，本 repo 保存程式與訓練選樣雜湊。

- 納入 19×19 且 SGF 讓子標籤為 `HD[0]` 或 `HD[1]` 的棋局。規則與貼目缺失時仍視為未知。
- 依棋手切分，每段位鎖定 80 位驗證棋手。每位棋手以合格棋局最多的「段位 × 執色」作為驗證分層，至少需要 5 局。被選中的棋手所有合格棋局都放入 validation，包含其其他段位或執色的棋局。
- 其餘棋手的合格棋局進 train。若原始落子字串和任何驗證棋局完全相同，從 train 排除。此檢查使用同一資料格式中第一手之後的原始字串，範圍限於字串比對。
- 官方資料按段位重用 `game_id`。以 `game_key = rank:game_id` 搜尋對應棋譜或儲存特徵，跨來源合併時再加來源識別碼。`game_key`、`game_id` 與 `player_id` 只用於資料連接和切分，`rank` 只用於分層、標註和評分。
- 每位驗證棋手固定同一段位與同一執色，以同一順序取前 5／10／15／20 局。短棋袋是長棋袋的子集。比較局數的主圖可用能組成 20 局的共同棋手，另報每種局數的全部可用棋手。

| 檔案 | 用途 |
|---|---|
| `split_v1/players.csv` | 鎖定棋手歸屬及驗證分層 |
| `split_v1/train_games.csv.gz` | 完整 train manifest |
| `split_v1/validation_games.csv.gz` | 所有保留棋局 |
| `split_v1/validation_bags.jsonl` | 各模型共用的評估題目 |
| `split_v1/summary.json` | 規則、貼目、讓子與各分層的實測計數 |

需要重建時指定新目錄，腳本會拒絕覆蓋現有清單。

```powershell
python task2_data/prepare_split.py --output task2_data/split_rebuild
```

原始 CSV 在別處時加上 `--source PATH`。Colab 的完整操作見 [ROUND1_COLAB.md](ROUND1_COLAB.md)。

## 後續比較

固定驗證題目，按棋手在 train 內建立巢狀 25%／50%／100% 子集。新增來源先檢查是否和驗證棋手或棋局重疊。比較資料來源時先用相同的訓練量；比較訓練量時固定來源。比較前 100／250 手時固定棋局、棋袋、切分和規則設定。每組報實際訓練棋手數、棋局數、用到的逐手位置數，以及擷取和訓練耗時。

規則未知的棋譜需要為重播及 HumanSL 明訂同一套假設。中國規則可以沿用現有本機擷取器的設定作起點。日本規則敏感度可在相同、可重播的棋局上重新擷取，量測 policy、目數與段位預測差異。記錄貼目設定及兩套規則下的重播失敗數。

| 模型 | 主要解釋 |
|---|---|
| 有序 logistic | 標準化係數及相鄰段位門檻，確認哪些統計使模型傾向較高段 |
| LightGBM | TreeSHAP 搭配成組移除重訓，觀察讓子、局長及相關的 HumanSL profile 群 |
| Shapelets | 模板、最相似的實際棋譜片段與有序 head 的影響方向 |
| 1D CNN | 時間 CAM 或 Integrated Gradients，找出影響預測的手數與特徵 |
| GRU／Transformer | Integrated Gradients 及配對視窗干預，和 1D CNN 使用同一個輸出目標 |
| 2D CNN 與時間卷積 | 先估逐手重要性，再畫該手的棋盤 Grad-CAM，查看空間證據 |

各路線先共用逐局移除與隨機局對照。同樣能從原始逐手資料重算的模型，可共用相同的手數窗口干預。比較固定相鄰段位的期望得分差，並以棋手為配對分析單位。驗證集若已用於挑選模型或反覆修改實驗，最終需要另行保留獨立測試資料。
