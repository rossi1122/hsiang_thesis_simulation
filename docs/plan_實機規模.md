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
| u_max | 0.3125 rad/s | **0.283 rad/s** | = g·tan30°/V（坡度上限 30°，2026-12-21 改；原本 0.49 = 45°） |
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
  2. 減油：`--fuel 1`（SP80 總重 35.7 kg、其中油約 10 kg；每邊油箱只裝得下約 5 kg，給 60 會被截掉、等於沒減）；
     放襟翼：`--flaps 0.5`、`--flaps 1`。有效的話寫進 `realflight` 的 `aircraft:`。
  3. 還不夠 → **Plane Maker 修改 SP80**：另存新機型，減輕重量、加大翼面積（失速速度 ∝ √(重量／翼面積)，
     18 → 14 m/s 需要「重量／翼面積」約 ×0.6，例如重量 ×0.8、翼面積 ×1.25）。
  4. 或換一架慢速機型。
- 換好之後內迴路要重調：舵面效率約 ∝ V²，20 m/s 約只有 30 m/s 的 0.44 倍。

### 2.1 第一次實測（2026-12-21，SP80 滿油 35.7 kg）
| 坡度 | 停止空速 | 攻角 | 失速警告 | 判讀 |
|---|---|---|---|---|
| 0° | 22.5 m/s | 7° | 無 | 不是失速：速度命令降太快（0.5 m/s²）把油門收到 0，滑翔掉高度 |
| 30° | 22.0 m/s | 9.6° | 無 | 同上，不是失速 |
| 45° | 21.5 m/s | 16° | 23.7 m/s 響 | **真的失速**（坡度失控到 71°）→ 平飛失速約 18–20 m/s，和 11-17 實測一致 |
→ SP80 滿油不能用 20 m/s。stall_check 已改成每秒降 0.2 m/s，且要攻角大／警告響／坡度失控才算失速。

### 2.2 第二次實測（2026-12-21，`--fuel 1` → 總重 26.7 kg，坡度 0°、30°）
| 坡度 | 20.5 m/s 時攻角 | 停止原因 |
|---|---|---|
| 0° | 5.9° | 自駕儀守不住高度（俯仰命令只到 3.4°、油門 0.15），不是失速 |
| 30° | 7.4° | 同上 |
- 失速攻角約 16° → 20 m/s 有足夠餘裕；用 α = α₀ + c/V² 粗估平飛失速約 15–17 m/s。**不用改機型、不用襟翼。**
- 掉高度是定高迴路（照 30 m/s、滿油調的）跟不上 → 下一步 `step_test --profile realflight` 重調。
- 決定：`realflight` 改成**每邊油量 1 kg、坡度上限 30°（u_max 0.283）**；數值模擬確認主情境結果和 45° 完全相同（早 3.31 s）。

### 2.3 第一次 step_test（2026-12-21，`--profile realflight`，每邊油 1 kg）
- 橫向：τ = 0.61 s、延遲 0.1 s、偏航率增益 1.06–1.12；30° 坡度命令時超調到約 34° 後回到 31°；空速 ±0.3 m/s。
- 縱向：**高度一直低 18–27 m**。20 m/s 平飛實測需要俯仰 6.0°、升降舵 0.305、油門 0.317，舊配平（2°、0.15、0.45）是 30 m/s 的值，
  定高迴路的修正量剛好只夠平飛 → `realflight.autopilot` 改成 theta_trim 6°、elev_trim 0.30、thr_trim 0.32、k_h 0.12、k_h_i 0.006，再測一次。
- 數值模擬用 τ 0.52／0.8 s 都是早約 3.3 s，τ = 0.61 s 不影響情境設計。

### 2.4 第二次 step_test（2026-12-21，新配平）✅ 合格
- 高度誤差 RMS 3.5 m、最大 6.8 m（平飛 3.3 m；坡度 20–30° 時最大 6.8 m）；週期約 200 s 的慢漂，沒有震盪（升降舵標準差 0.047）。
  和舊規模 X-Plane 實驗（H 300 m：RMS 約 4 m、最大 6.9 m）同等級。
- 空速誤差最大 0.41 m/s；橫向不變：τ = 0.61 s、延遲 0.1 s、偏航率增益 1.06–1.13。
- 數值模擬改用實測 τ 0.61 s、增益 1.09：主情境早 3.26 s（14.4%），和原本 3.31 s 相同。
- 下一步：`camera_check --profile realflight`（相機在 H = 120 m 是否對準），再試跑一次。

### 2.5 camera_check（2026-12-21，YOLO `yolo_jeep12/best.pt`）✅ 合格
- 第一次 X-Plane 不是全螢幕（約 1280×720 視窗）→ YOLO 框到桌布（信心 0.80）、誤差約 600 px。
  依視窗大小換算後，pan／tilt ±5° 的位移與預測只差 1–3 px，所以模型本身沒錯。**X-Plane 一定要主螢幕全螢幕 1920×1080。**
- 全螢幕後（每次 5 組雲台角度，誤差 = YOLO 框中心 − 投影預測）：

| 距離 | 斜距 | 俯角 | 誤差 | 平均差（水平／垂直） | YOLO 信心 |
|---|---|---|---|---|---|
| 近（paper 起始） | 157 m | 約 50° | 0.7–2.6 px | +0.7／−0.3 px | 0.74–0.78 |
| 正式起始 `--start-dist 500` | 494 m | 約 14° | 0.7–3.5 px | −0.2／−2.6 px（−0.09°） | 0.32–0.73 |

- pan +5° → 車往右 141 px（預測）／143 px（YOLO）；tilt −5° → 往上 146 px：方向、焦距、俯仰校正 7° 在 H = 120 m 都不用改。
- 500 m 時信心較低（tilt ±5° 時 0.32、0.43），但學長的門檻在 120 m 高度是 0.08，仍然偵測得到。
  試跑時要看 `yolo_detect_ratio`（之前 800 m 實驗 94–97%）。
- 擺放時飛機放開 1 s 會往前飛約 20 m，所以斜距 494 m 而不是 514 m；run_yang 有補償吉普車移動，不影響實驗。
- ⚠️ 飛機 PC 目前 `torch.cuda.is_available()` = False。學長的 `vision_driver` 固定 `device="0"`，舊實驗都是 GPU →
  `run_yang --measure yolo` 現在開頭會先檢查並停下（`require_cuda`）。要先換回有 GPU 的環境或裝 CUDA 版 torch。

### 2.6 試跑原版（2026-12-21，`results/20261221_realflight_trial/`）✅
- 轉彎時距離 372 m（`--turn-dist 220`）→ 正式實驗改 **`--turn-dist 190`**（飛機 t = 0 時車已開約 94 m，距離每秒縮短約 10.3 m）。
- 轉彎後 20.5 s 進入 R_M；數值模擬原版在 372 m 轉彎內插約 20.6 s。坡度最大 9.7°、u_ψ 0.080 也和數值模擬一致。
- YOLO（dive_sim、GPU）20.1 fps、偵測率 100%；高度 RMS 2.6 m；求解最大 5.7 ms。
- 只跑了 35.8 s（應 60 s）：使用者按了 Ctrl+C，不是程式問題；正式實驗讓它跑滿 60 s。
- 試跑吉普車沒加 `--max-steer 0.4`（實際半徑約 41 m）；正式實驗照 §4 加上（約 30 m）。
- run_yang 結束時會印「吉普車在 t = … s 開始轉彎，當時水平距離 … m；轉彎後 … s 進入 R_M」，每次跑完自己檢查轉彎距離是否在 370–430 m。

### 2.7 正式實驗第 1 次（原版，2026-12-22，`results/20261222_realflight_formal/`）
- 轉彎時 422 m（`--turn-dist 190`，在 370–430 內；試跑 220 → 372 m，表示每次擺放時間差約 ±2 s，不再追著調）。
- 追近階段：轉彎後 22.3 s 進入 R_M，偵測 100%、坡度最大 9.3°、u_ψ 不飽和。
- ⚠️ 進入 R_M 之後（J2 → J1）坡度 ±30° 擺盪、u_ψ 飽和 26%、偵測率掉到 40%：**R_d = 60 m 小於 30° 坡度的最小轉彎半徑 70.6 m**，
  J1 的盤旋圈飛不出來。兩種方法相同、不在比較視窗內 → 6 次照原設定跑完；追到後的模式（R_d／跟隨）題審後再設計。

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
   X-Plane 要**主螢幕全螢幕 1920×1080**；加 `--yolo-model <best.pt>`，再加 `--start-dist 500` 在正式起始距離檢查。
3b. **YOLO 要用 GPU**：`python -c "import torch; print(torch.cuda.is_available())"` 要印 `True`。
   之前的實驗都在 conda 環境 **dive_sim**（`conda activate dive_sim`）。
   `False` 時先用 `conda env list`／`where.exe python` 找回之前跑實驗的環境；找不到才重裝 CUDA 版 torch
   （`nvidia-smi` 右上角 CUDA Version ≥ 12.6 時：先 `python -m pip uninstall -y torch torchvision`，
   再 `python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`）。
4. **實驗**（原版、本研究交錯，各 3 次）：沿用之前 800 m 實驗的指令，改成
   飛機 PC 一定要先 `conda activate dive_sim`（之前所有實驗的環境，torch 有 GPU）。
   ```
   python -m yang2024.xplane.run_yang --profile realflight --measure yolo --yolo-model <best.pt> --start-dist 500 --jeep-speed 10 --wait-jeep --time 60 --show
   python -m yang2024.xplane.run_yang --profile realflight --measure yolo --yolo-model <best.pt> --start-dist 500 --jeep-speed 10 --wait-jeep --time 60 --show --png
   ```
   吉普車（jeep 筆電，在 `Desktop\xplane_sim_jeep` 執行；`--max-steer 0.4` 才轉得出約 30 m 半徑，預設 0.15 在 20 m/s 時約 94 m）：
   ```
   python jeep_turn.py --start south --mode curve --speed 10 --radius 30 --turn-dist 190 --max-steer 0.4 --duration 90
   ```
   `--turn-dist 190`：試跑用 220 時轉彎距離 372 m（§2.6），改 190 → 約 400 m。每次跑完看 run_yang 最後印的
   「開始轉彎，當時水平距離 … m」，要在 370–430 m；連續偏掉就每 10 m 距離改 10 m `--turn-dist`。
   試跑沒有加 `--max-steer 0.4`（預設 0.15，10 m/s 時實際半徑約 41 m）；正式實驗 6 次都加，半徑約 30 m（數值模擬 30／94 m 結果相同）。
5. **分析**：log 傳回後
   ```
   python -m yang2024.xplane.analyze_turn <6 個資料夾> --band 60 100
   python -m yang2024.xplane.analyze_tradeoff --H 120 --V 20 --band 60 100 --stop-at-R 100 --orig ... --prop ...
   ```
6. **簡報**：替換初步結果頁（情境頁、軌跡與數據圖、比較表、第 37 頁代價）。
   ✅ 2026-12-22 題審簡報 V8（`docs/presentations/20261222_題審簡報V8.pptx`＋講稿）。圖與產生程式在 `results/20261222_realflight_formal/figs/`（figs.py、metrics.py），數據見 `results/20261222_realflight_formal/`。
