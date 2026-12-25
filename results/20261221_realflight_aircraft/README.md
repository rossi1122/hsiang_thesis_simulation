# 實機規模的機型測試紀錄（2026-12-21，X-Plane SP80，`--profile realflight`）

| 檔案 | 內容 |
|---|---|
| `stall_check_fullfuel_log.csv` | stall_check 第一次：滿油 35.7 kg，坡度 0／30／45°，空速命令每秒降 0.5 m/s（坡度 45° 在 21.5 m/s 失速、攻角 16.3°、23.7 m/s 失速警告） |
| `stall_check_fuel1kg_log.csv`、`..._summary.json` | stall_check 第二次：每邊油 1 kg（26.7 kg），坡度 0／30°，每秒降 0.2 m/s（20.5 m/s 攻角 5.9°／7.4°；之後是自駕儀守不住高度，不是失速） |
| `step_test_run1_log.csv` | step_test 第一次（舊配平，高度低 18–27 m） |
| `step_test_run2_log.csv`、`..._summary.json` | step_test 第二次（新配平）：τ 0.61 s、延遲 0.1 s、平飛高度誤差 RMS 1.3 m（整段 3.5 m）、平飛俯仰 5.7° |

說明見 `docs/plan_實機規模.md` §2.1–2.4。攻角問題回覆（老師 12/23）的圖由 `docs/figures/fig_aoa.py` 從這些紀錄和
`results/20261222_realflight_formal/logs/` 產生，簡報在 `docs/presentations/20261225_攻角問題回覆.pptx`。
