# 實機規模試跑（2026-12-21，原版，X-Plane＋YOLO）

指令（飛機 PC，conda `dive_sim`，GPU）：
`run_yang --profile realflight --measure yolo --yolo-model yolo_jeep12/best.pt --start-dist 500 --jeep-speed 10 --wait-jeep --time 60 --show`
吉普車：`jeep_turn.py --start south --mode curve --speed 10 --radius 30 --turn-dist 220 --duration 90`

| 項目 | 結果 | 判斷 |
|---|---|---|
| 起始水平距離 | 502 m（目標 500） | ✅ |
| 吉普車速度（沿路） | 10.1 m/s | ✅ summary 的 `jeep_speed_run` 7.6 是用起終點直線距離算的（轉 90° 後變短），已改成沿路計算 |
| 開始轉彎 | t = 12.5 s，距離 **372 m** | 目標 400 ± 30 m → `--turn-dist` 改 **190** |
| 轉 90° 所需時間 | 約 6.5 s（實際半徑約 41 m） | — |
| 轉彎後進入 R_M = 100 m | **20.5 s**（t = 33.0 s） | 數值模擬（原版）在 372 m 轉彎內插約 20.6 s → 一致 |
| 進入 R_M 前最大坡度／u_ψ | 9.7° ／ 0.080 rad/s | 數值模擬約 9.5° ／ 0.08 → 一致；u_ψ 沒有飽和 |
| 進入 R_M 交接 J2 | u_ψ −0.08 → +0.10、坡度 +9.6° → −11.5° | 反向轉彎（舊規模 33°），在 30° 上限內；簡報不提 |
| YOLO | GPU、20.1 fps、偵測率 100%、誤差 RMS 4.4 px（最大 22 px）、最長跟丟 0.09 s | ✅ MPC 20.8 Hz，12% 的 MPC 週期沒有新影像（用預測） |
| 高度／空速 | 高度誤差 RMS 2.6 m、最大 5.1 m（起始高 5 m）；空速 RMS 0.08 m/s | ✅ |
| MPC 求解 | 平均 2.9 ms、最大 5.7 ms | ✅ |
| 紀錄長度 | 35.8 s（`--time 60` 應為 60 s） | 使用者按 Ctrl+C 結束（不是程式問題）；正式實驗讓它跑滿 60 s |

結論：實機規模環境可以開始正式實驗（原版／本研究交錯各 3 次），吉普車 `--turn-dist 190 --max-steer 0.4`（試跑沒加 max-steer，實際半徑約 41 m；加了約 30 m），每次跑滿 60 s。
這次轉彎距離 372 m 與正式實驗不同，不併入正式結果。
