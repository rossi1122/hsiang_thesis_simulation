"""改進 2（PNG 提前參考）的代價分析：影像誤差有沒有變大、犧牲了什麼（2026-12-17 老師第 8 點）。

用 run_yang 的 log.csv 離線計算，不需要 X-Plane。時間窗：
吉普車開始轉彎 → 之後 post_max（18）秒（之後吉普車開到路的盡頭減速停車，屬於場地限制）；
加 --stop-at-R 300 則在飛機進入 300 m（真值距離，判定「追到」）時提早結束 = 只看追近階段
（2026-12-21 使用者：是否追到以進入感知範圍判斷，之後的交接先不討論）。

指標（每次實驗一個值，再算 3 次的平均 ± 標準差）
- 影像誤差：
  * 目標偏離畫面中心（真值投影 u1_truth, v1_truth）的 RMS／最大值（px，也換成角度）
  * 追近模式 J_g 的影像特徵 ‖s3‖（目標拉到正下方）：RMS 與時間窗結束時的值
  * 盤旋特徵 ‖s2‖（J1 的目標；追近時不在成本函數中）：RMS
  * YOLO 量測誤差（量測 u1, v1 對真值）：RMS
- 代價：偏航率命令 |u_ψ|（平均、最大）、命令變化 Δu_ψ（RMS）、坡度（最大、RMS）、
  偏航率追蹤誤差（ψ̇ − u_ψ 的 RMS）、高度誤差、空速誤差、副翼／升降舵活動量、
  雲台：相機在世界座標的水平轉速（pan_rate_act）與雲台關節相對機身的轉速（joint_yaw 微分）、
  MPC 求解時間
- 好處（對照）：偵測率、最長跟丟、20 s 內拉近的距離

用法（realflight 規模加 --H 120 --V 20 --band 60 100 --stop-at-R 100）：
    python -m yang2024.xplane.analyze_tradeoff \
        --orig yang1.csv yang2.csv yang3.csv --prop png1.csv png2.csv png3.csv \
        --out results/20261221_png_tradeoff
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .analyze_turn import load_log, longest_run, turn_metrics

F_PX_DEFAULT = 1662.7687752661222      # 1920 px、HFOV 60°


def load_modes(path):
    path = Path(path)
    if path.is_dir():
        path = path / "log.csv"
    with open(path, newline="", encoding="utf-8") as f:
        return [r["mode"] for r in csv.DictReader(f)]


def run_metrics(log, modes=None, post_max=18.0, H=300.0, V=30.0, f_px=F_PX_DEFAULT, after_j2=4.0,
                stop_at_R=None, t_fixed=15.0, band=(150.0, 300.0)):
    m, _ = turn_metrics(log, band=band, post_max=post_max)
    t = log["t"] - log["t"][0]
    tb = m["t_brake"]
    t_end = tb + post_max
    if stop_at_R is not None:
        k = np.where((t >= tb) & (log["R_truth"] <= stop_at_R))[0]
        if len(k):
            t_end = min(t_end, float(t[k[0]]))
    w = (t >= tb) & (t <= t_end)
    i_fix = min(int(np.searchsorted(t, tb + t_fixed)), len(t) - 1)
    mt = (log["mpc_tick"] > 0.5) & w
    e1 = np.hypot(log["u1_truth"], log["v1_truth"])
    s3 = np.hypot(log["u3"], log["v3"])
    s2 = np.hypot(log["u2"], log["v2"])
    valid = log["meas_valid"] > 0.5
    yerr = np.hypot(log["u1"] - log["u1_truth"], log["v1"] - log["v1_truth"])
    u = log["u_cmd"][mt]
    joint_rate = np.degrees(np.gradient(np.unwrap(log["joint_yaw"]), t))
    rms = lambda a: float(np.sqrt(np.nanmean(np.asarray(a) ** 2)))
    out = dict(
        t_turn=tb, window_s=float(t_end - tb),
        img_err_rms_px=rms(e1[w]), img_err_max_px=float(np.nanmax(e1[w])),
        img_err_rms_deg=math.degrees(math.atan(rms(e1[w]) / f_px)),
        s3_rms_px=rms(s3[w]), s3_end_px=float(s3[w][-1]), s3_fixed_px=float(s3[i_fix]), R_fixed_m=float(log["R_truth"][i_fix]),
        s2_rms_px=rms(s2[w]),
        meas_err_rms_px=rms(yerr[w & valid]),
        u_abs_mean=float(np.mean(np.abs(u))), u_abs_max=float(np.max(np.abs(u))),
        du_rms=rms(np.diff(u)), du_abs_max=float(np.max(np.abs(np.diff(u)))),
        roll_max_deg=float(np.nanmax(np.abs(log["roll"][w]))), roll_rms_deg=rms(log["roll"][w]),
        yaw_track_rms=rms(log["psi_rate"][w] - log["u_cmd"][w]),
        agl_err_rms_m=rms(log["agl"][w] - H), agl_err_max_m=float(np.nanmax(np.abs(log["agl"][w] - H))),
        airspeed_err_rms=rms(log["airspeed"][w] - V),
        aileron_std=float(np.nanstd(log["aileron"][w])), elevator_std=float(np.nanstd(log["elevator"][w])),
        cam_pan_rate_mean_dps=float(np.nanmean(np.abs(np.degrees(log["pan_rate_act"][w])))),
        cam_pan_rate_mean_run_dps=float(np.nanmean(np.abs(np.degrees(log["pan_rate_act"])))),
        joint_rate_mean_dps=float(np.nanmean(np.abs(joint_rate[w]))),
        joint_rate_max_dps=float(np.nanmax(np.abs(joint_rate[w]))),
        solve_ms_mean=float(np.nanmean(log["solve_ms"][mt])), solve_ms_max=float(np.nanmax(log["solve_ms"][mt])),
        detection=float(np.mean(valid[w])), longest_loss_s=longest_run(t[w], ~valid[w]),
        closed_20s_m=m["closed_20s"],
        # 時間窗之外（只做說明用）：整段最大坡度與發生時間
        roll_max_run_deg=float(np.nanmax(np.abs(log["roll"]))),
        roll_max_run_after_turn_s=float(t[np.nanargmax(np.abs(log["roll"]))] - tb),
        R_at_roll_max_run_m=float(log["R_truth"][np.nanargmax(np.abs(log["roll"]))]),
    )
    # 進入 R_M、由 J_g 切到 J2（提前參考項關掉）之後 after_j2 秒內的反應
    out.update(t_J2_after_turn_s=math.nan, u_max_after_J2=math.nan, roll_max_after_J2_deg=math.nan, data_after_J2_s=math.nan)
    if modes is not None:
        k = next((j for j in range(1, len(modes)) if modes[j] == "J2" and modes[j - 1] == "Jg" and t[j] >= tb), None)
        if k is not None:
            a = (t >= t[k]) & (t <= t[k] + after_j2)
            out.update(t_J2_after_turn_s=float(t[k] - tb), u_max_after_J2=float(np.nanmax(np.abs(log["u_cmd"][a]))),
                       roll_max_after_J2_deg=float(np.nanmax(np.abs(log["roll"][a]))), data_after_J2_s=float(t[-1] - t[k]))
    series = dict(tau=t - tb, e1=e1, roll=np.abs(log["roll"]), u=log["u_cmd"], t_j2=out["t_J2_after_turn_s"])
    return out, series


ROWS = [  # (key, 中文說明, 小數位數)
    ("window_s", "時間窗長度 (s)", 1),
    ("img_err_rms_px", "目標偏離畫面中心 RMS (px)", 1), ("img_err_rms_deg", "　同上換成角度 (°)", 2),
    ("img_err_max_px", "目標偏離畫面中心 最大 (px)", 1),
    ("s3_rms_px", "追近特徵 ‖s3‖ RMS (px)", 0), ("s3_end_px", "追近特徵 ‖s3‖ 時間窗結束時 (px)", 0),
    ("s3_fixed_px", "追近特徵 ‖s3‖ 轉彎後 15 s (px)", 0), ("R_fixed_m", "距離 轉彎後 15 s (m)", 0),
    ("s2_rms_px", "盤旋特徵 ‖s2‖ RMS (px)（J1 的目標，追近時不用）", 0),
    ("meas_err_rms_px", "YOLO 量測誤差 RMS (px)", 2),
    ("u_abs_mean", "|u_ψ| 平均 (rad/s)", 3), ("u_abs_max", "|u_ψ| 最大 (rad/s)（上限：scaled 0.3125、realflight 0.283）", 3),
    ("du_rms", "Δu_ψ RMS (rad/s，每步)", 4), ("du_abs_max", "Δu_ψ 最大 (rad/s，上限 a_max：scaled 0.0125、realflight 0.0208)", 4),
    ("roll_max_deg", "最大坡度 (°)", 1), ("roll_rms_deg", "坡度 RMS (°)", 1),
    ("yaw_track_rms", "偏航率追蹤誤差 RMS (rad/s)", 4),
    ("agl_err_rms_m", "高度誤差 RMS (m)", 2), ("agl_err_max_m", "高度誤差 最大 (m)", 2),
    ("airspeed_err_rms", "空速誤差 RMS (m/s)", 3),
    ("aileron_std", "副翼命令標準差", 4), ("elevator_std", "升降舵命令標準差", 4),
    ("cam_pan_rate_mean_dps", "相機水平轉速（世界座標）平均 (°/s)", 2),
    ("cam_pan_rate_mean_run_dps", "　同上，整段飛行平均 (°/s)", 2),
    ("joint_rate_mean_dps", "雲台關節相對機身轉速 平均 (°/s)", 2), ("joint_rate_max_dps", "雲台關節相對機身轉速 最大 (°/s)", 2),
    ("solve_ms_mean", "MPC 求解時間 平均 (ms)", 2), ("solve_ms_max", "MPC 求解時間 最大 (ms)", 2),
    ("detection", "偵測率", 3), ("longest_loss_s", "最長跟丟 (s)", 2), ("closed_20s_m", "轉彎後 20 s 內拉近 (m)", 0),
    ("t_J2_after_turn_s", "進入 R_M（J_g → J2）的時間，轉彎後 (s)", 1),
    ("u_max_after_J2", "切到 J2 後 4 s 內 |u_ψ| 最大 (rad/s)", 3), ("roll_max_after_J2_deg", "切到 J2 後 4 s 內最大坡度 (°)", 1),
    ("data_after_J2_s", "切到 J2 後還有幾秒紀錄 (s)", 1),
    ("roll_max_run_deg", "（窗外）整段最大坡度 (°)", 1), ("roll_max_run_after_turn_s", "（窗外）發生在轉彎後 (s)", 1),
    ("R_at_roll_max_run_m", "（窗外）當時距離 (m)", 0),
]


def ms(vals):
    a = np.asarray(vals, float)
    return float(np.mean(a)), float(np.std(a, ddof=1)) if len(a) > 1 else 0.0


def table_md(res_o, res_p):
    lines = ["| 指標（時間窗內） | 原版 | 本研究 | 每次（原版 / 本研究） |", "|---|---|---|---|"]
    for k, label, nd in ROWS:
        o, p = [r[k] for r in res_o], [r[k] for r in res_p]
        (mo, so), (mp, sp) = ms(o), ms(p)
        each = ", ".join(f"{x:.{nd}f}" for x in o) + " / " + ", ".join(f"{x:.{nd}f}" for x in p)
        lines.append(f"| {label} | {mo:.{nd}f} ± {so:.{nd}f} | {mp:.{nd}f} ± {sp:.{nd}f} | {each} |")
    return "\n".join(lines)


def plot(ser_o, ser_p, out_png, t0=-5.0, t1=18.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = np.arange(t0, t1 + 1e-9, 0.1)
    C = {"Original": "#1f77b4", "Proposed": "#d62728"}
    panels = [("e1", "Target offset from\nimage center (px)"), ("roll", "Bank angle |φ| (°)"), ("u", "Yaw-rate command\nu_ψ (rad/s)")]
    fig, axes = plt.subplots(3, 1, figsize=(4.6, 4.4), sharex=True, dpi=200)
    for ax, (key, ylab) in zip(axes, panels):
        for name, sers in (("Original", ser_o), ("Proposed", ser_p)):
            Y = np.array([np.interp(grid, s["tau"], s[key]) for s in sers])
            ax.fill_between(grid, Y.min(0), Y.max(0), color=C[name], alpha=0.15, lw=0)
            ax.plot(grid, Y.mean(0), color=C[name], lw=1.6, label=name)
        ax.axvline(0, color="#999999", lw=0.8, ls="--")
        ax.set_ylabel(ylab, fontsize=7.5)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    tj = [s["t_j2"] for s in ser_p if math.isfinite(s["t_j2"])]
    if tj:
        for ax in axes:
            ax.axvline(float(np.mean(tj)), color="#d62728", lw=0.8, ls=":")
        axes[-1].text(float(np.mean(tj)) - 0.3, axes[-1].get_ylim()[1] * 0.95, "Proposed enters R_M\n(J_g → J2, lead off)",
                      fontsize=6.3, color="#555555", ha="right", va="top")
    axes[0].legend(fontsize=7, frameon=False, loc="lower right", ncol=2)
    axes[-1].set_xlabel("Time after the jeep starts turning (s)", fontsize=7.5)
    axes[0].text(0.2, axes[0].get_ylim()[1] * 0.97, "turn", fontsize=6.5, color="#666666", va="top")
    fig.tight_layout(h_pad=0.4)
    fig.savefig(out_png)
    plt.close(fig)


def plot_simple(ser_o, ser_p, out_png, t0=-3.0, t1=18.0, mark_handover=True):
    """簡報用：只畫「目標偏離畫面中心」和「坡度」兩格，畫到 18 s（之後吉普車開到路的盡頭減速，兩者影像誤差都會跳高）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t1 = min(t1, min(float(s["tau"][-1]) for s in ser_o + ser_p))
    grid = np.arange(t0, t1 + 1e-9, 0.1)
    C = {"Original": "#1f77b4", "Proposed": "#d62728"}
    panels = [("e1", "Target offset from\nimage center (px)"), ("roll", "Bank angle (°)")]
    fig, axes = plt.subplots(2, 1, figsize=(4.6, 3.6), sharex=True, dpi=200)
    tj = [s["t_j2"] for s in ser_p if math.isfinite(s["t_j2"])] if mark_handover else []
    for ax, (key, ylab) in zip(axes, panels):
        for name, sers in (("Original", ser_o), ("Proposed", ser_p)):
            Y = np.array([np.interp(grid, s["tau"], s[key]) for s in sers])
            ax.plot(grid, Y.mean(0), color=C[name], lw=2.0, label=name)
        ax.axvline(0, color="#999999", lw=0.8, ls="--")
        if tj:
            ax.axvspan(float(np.mean(tj)), grid[-1], color="#d62728", alpha=0.07, lw=0)
        ax.set_ylabel(ylab, fontsize=9)
        ax.tick_params(labelsize=8.5)
        ax.grid(alpha=0.25, lw=0.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(fontsize=8.5, frameon=False, loc="lower right", ncol=2)
    axes[0].text(0.3, axes[0].get_ylim()[1], "jeep turns", fontsize=8, color="#666666", va="top")
    if tj:
        axes[1].text(float(np.mean(tj)) - 0.3, axes[1].get_ylim()[1] * 0.97, "hand-over\nto J2", fontsize=8,
                     color="#b22222", ha="right", va="top")
    axes[-1].set_xticks(np.arange(0.0, grid[-1] + 1e-9, 5.0))
    axes[-1].set_xlabel("Time after the jeep starts turning (s)", fontsize=9)
    fig.tight_layout(h_pad=0.5)
    fig.savefig(out_png)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orig", nargs="+", required=True, help="原版的 log.csv（或實驗資料夾）")
    ap.add_argument("--prop", nargs="+", required=True, help="本研究的 log.csv（或實驗資料夾）")
    ap.add_argument("--post-max", type=float, default=18.0)
    ap.add_argument("--stop-at-R", type=float, default=None, help="飛機進入這個距離（m）就結束時間窗（只看追近階段）")
    ap.add_argument("--H", type=float, default=300.0, help="定高高度（算高度誤差用；realflight = 120）")
    ap.add_argument("--V", type=float, default=30.0, help="定空速（算空速誤差用；realflight = 20）")
    ap.add_argument("--band", type=float, nargs=2, default=[150.0, 300.0], metavar=("R_D", "R_M"),
                    help="追蹤範圍 [R_d, R_M]（realflight = 60 100）")
    ap.add_argument("--out", default="tradeoff")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_o, ser_o, res_p, ser_p = [], [], [], []
    for paths, res, ser in ((a.orig, res_o, ser_o), (a.prop, res_p, ser_p)):
        for p in paths:
            r, s = run_metrics(load_log(p), modes=load_modes(p), post_max=a.post_max, stop_at_R=a.stop_at_R,
                               H=a.H, V=a.V, band=tuple(a.band))
            r["source"] = str(p)
            res.append(r)
            ser.append(s)
    json.dump(dict(original=res_o, proposed=res_p), open(out / "tradeoff.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    md = table_md(res_o, res_p)
    (out / "tradeoff_table.md").write_text(md + "\n", encoding="utf-8")
    plot(ser_o, ser_p, out / "tradeoff_timeseries.png")
    t_cut = min([r["window_s"] for r in res_o + res_p]) if a.stop_at_R is not None else a.post_max
    plot_simple(ser_o, ser_p, out / "tradeoff_simple.png", t1=t_cut, mark_handover=a.stop_at_R is None)
    print(md)


if __name__ == "__main__":
    main()
