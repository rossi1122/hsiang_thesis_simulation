# 模擬改成接近實飛的規模（2026-12-21 起）

> 依據：老師 12/17 第 5、9 點（模擬要接近實飛；R_M 300 → 100 m，整體規模縮小）；使用者 12/21 決定 **H = 120 m**、題審前做出結果。
> 對照：目前的結果是尺度版 `scaled`（V = 30 m/s、H = 300 m、R_M = 300 m、車 20 m/s）。

## 1. 新設定 `--profile realflight`（已加入，舊的 `scaled` 不變）

| 項目 | scaled（目前） | realflight（新） | 怎麼來的 |
|---|---|---|---|
| 空速 V | 30 m/s | **20 m/s** | 使用者：照學長實飛 |
| 高度 H | 300 m | **120 m** | 使用者 12/21 決定 |
| 感知範圍 R_M／ΔR | 300／30 m | **100／10 m** | 老師 12/17 指定（不跟高度等比例，用 `param_overrides`） |
| 盤旋半徑 R_d | 150 m | 60 m | 等比例縮放（α = atan(H/R_d) 與論文相同 63.4°） |
| u_max | 0.3125 rad/s | **0.49 rad/s** | = g·tan45°/V（自駕儀坡度上限 45°；等比例縮放值 0.52 會超過） |
| a_max（每步） | 0.0125 | 0.0208 | 等比例縮放 |
| MPC Δt／預測時域 | 0.08 s／1.2 s | 0.048 s／0.72 s | 等比例縮放（N_p = 15 不變） |
| 車速 | 20 m/s | **10 m/s**（速度比 0.5） | 使用者：照學長實飛 |
| 提前參考權重 w | 1e6 | 3.6e5 | 讓 w·u_ψ² 在成本中的比重不變（K = 3 不變） |
| 起始距離 | 800 m | 待定（見第 3 節） | 依數值模擬決定 |

改了哪些檔案：
- `yang2024/xplane/xp_params.yaml`：新增 `realflight` profile（上表）。
- `yang2024/xplane/config.py`：`PROFILES` 加入 `realflight`；縮放後套用 `param_overrides`（只有 realflight 用到）。
- **控制與估測的程式邏輯沒有改**；`scaled`、`original` 的數值不變（既有 92 個測試通過）。

## 2. 卡住的地方：飛機機型（只能在飛機 PC 上做）

- SP80 平飛失速約 18 m/s（2026-11-17 實測，18.6 m/s、坡度 20° 就失速翻滾），**飛不了 20 m/s**。
- 需求：20 m/s 時坡度 45° 仍有餘裕 → 失速速度要 **≤ 約 14 m/s**（坡度 45° 失速速度 ×1.19，再留 20% 餘裕）。
- 量測工具（2026-12-21 新增）：`python -m yang2024.xplane.stall_check --profile realflight`
  自駕儀定高、坡度 0／30／45°，空速每秒降 0.5 m/s，記下守不住高度時的空速；判斷標準：**坡度 45° 時 ≤ 17 m/s**。
  `--fuel <kg>` 改每邊油量（程式擺放飛機時原本固定每邊 232 kg，X-Plane 選單改的油量會被蓋掉）、`--flaps 0–1` 放襟翼。
- 做法（由簡到繁）：
  1. 先量 SP80 原樣：`stall_check --profile realflight`。
  2. 減油：`--fuel 60`（或更少）；放襟翼：`--flaps 0.5`、`--flaps 1`。有效的話寫進 `realflight` 的 `aircraft:`。
  3. 還不夠 → **Plane Maker 修改 SP80**：另存新機型，減輕重量、加大翼面積（失速速度 ∝ √(重量／翼面積)，
     18 → 14 m/s 需要「重量／翼面積」約 ×0.6，例如重量 ×0.8、翼面積 ×1.25）。
  4. 或換一架慢速機型。
- 換好之後內迴路要重調：舵面效率約 ∝ V²，20 m/s 約只有 30 m/s 的 0.44 倍。

## 3. 情境（數值模擬先篩，`python -m yang2024.realflight_sim`，結果見 `results/20261221_realflight_sim/`）

數值模擬先用目前規模校正：原版／本研究轉彎後進入 300 m 為 21.6／17.6 s（早 4.0 s），X-Plane 為 19.9／16.5 s（早 3.4 s）；
坡度、u_ψ 也接近 → 可以拿來篩情境（影像誤差除外，數值模擬的雲台是理想的）。

實機規模，轉彎後進入 R_M = 100 m「早幾秒」（3 個種子平均）：

| 車速（速度比） | 轉彎時 214 m（2.1 R_M） | 300 m（3 R_M） | 400 m（4 R_M） |
|---|---|---|---|
| 10 m/s（0.5） | 0.8 s（10%） | 1.9 s（13%） | **3.3 s（15%）** |
| 12 m/s（0.6） | 1.3 s（13%） | 3.3 s（18%） | 5.6 s（20%） |
| 14 m/s（0.7） | 2.5 s（19%） | 6.2 s（26%） | 10.1 s（28%） |

- 和之前的結論一致：**車轉彎時飛機離得越遠、車越快，提前參考越有用**；車在近處轉彎時幾乎沒差。
- 只照比例縮小舊情境（轉彎時 2.1 R_M、車 10 m/s）效果只剩 0.8 s，因為速度比 0.5 時原版本來就追得快。
- 主情境（車 10 m/s、轉彎時 400 m）：吉普車轉彎半徑 30 或 94 m、偏航延遲 τ 0.52 或 0.8 s，都是早約 3.3 s → 結論穩定。

**X-Plane 主情境（照老師標準）**：車 10 m/s、飛機從車後方 **500 m** 起始、車在飛機距離約 **400 m** 時開始右轉（不減速、半徑約 30 m）。
**加做（有時間再做）**：車 14 m/s、轉彎時約 300 m（較難，預期早約 6 s）。
前提：YOLO 在 H = 120 m、斜距約 515 m 時要穩定偵測（車約 13 px；之前 800 m 起始時約 8 px、偵測率 93%）。偵測不穩就改成起始 400 m、轉彎時 300 m（預期早約 1.9 s）。

## 4. 飛機 PC 上的順序

1. **機型**：改好後手飛確認 20 m/s、坡度 30–45° 不失速。
2. **step_test**：`python -m yang2024.xplane.step_test --profile realflight`
   → 量偏航時間常數 τ、檢查滾轉有沒有振盪；需要調的增益寫進 `xp_params.yaml` 的 `realflight.autopilot`（log 傳給我，我幫你調）。
3. **camera_check**：`python -m yang2024.xplane.camera_check --profile realflight`（相機角度與影像對齊）。
4. **實驗**（原版、本研究交錯，各 3 次）：沿用之前 800 m 實驗的指令，改成
   ```
   python -m yang2024.xplane.run_yang --profile realflight --measure yolo --start-dist 500 --jeep-speed 10 --wait-jeep
   python -m yang2024.xplane.run_yang --profile realflight --measure yolo --start-dist 500 --jeep-speed 10 --wait-jeep --png
   ```
   吉普車（jeep 筆電）：
   ```
   python yang2024/jeep/jeep_turn.py --start south --mode curve --speed 10 --radius 30 --turn-dist <X> --duration 90
   ```
   `<X>` = 飛機擺好時吉普車已經開的距離 + 100 m（飛機擺好後約 10 s 轉彎，那時距離約 400 m）。
   第一次先用估計值（例如 220），跑完看 `analyze_turn` 的「轉彎時距離」，再調整讓它落在 400 ± 30 m。
5. **分析**：log 傳回後
   ```
   python -m yang2024.xplane.analyze_turn <6 個資料夾> --band 60 100
   python -m yang2024.xplane.analyze_tradeoff --H 120 --V 20 --band 60 100 --stop-at-R 100 --orig ... --prop ...
   ```
6. **簡報**：替換初步結果頁（情境頁、軌跡與數據圖、比較表、第 37 頁代價）。
