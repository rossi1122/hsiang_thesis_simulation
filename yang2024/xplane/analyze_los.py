"""改進 1 的離線驗證：影像視線角 + DKF 估出的視線角速率 q̇_z，和吉普車真值比較（不需要 X-Plane）。

- 舊 log（沒有 los_est 欄）：用 log 的 Ideal State (u2, v2) + 拍攝時刻的航向重建視線角，再跑 DKF。
- 新 log（run_yang 已記錄 los_est、losrate_est）：直接用飛行中即時算的估測值。
真值視線角 = atan2(吉普車 − 飛機)（只拿來評分，控制和估測都不用）。

輸出：
- 視線角誤差、q̇ 誤差（減速 → 最近點）、偵測延遲（|q̇| > 1 °/s 的時間差）、預警時間（偵測到 → 最近點）
- PNG 建議命令 K·q̇ 與 Yang 實際命令開始右轉的時間比較（改進 2 能提早多少）
- 圖：los_compare.png

用法：
    python -m yang2024.xplane.analyze_los <實驗資料夾...> --out results\\xplane\\baseline_los
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .. import geometry as geo
from ..los_estimator import LOSRateDKF, los_azimuth_from_ideal
from .analyze_turn import find_turn_by_heading, find_turn_window, jeep_speed, load_log  # noqa: F401
from .config import build, camera_f


def _smooth(t, x, w):
    k = max(1, int(round(w / max(np.median(np.diff(t)), 1e-3))))
    return np.convolve(x, np.ones(k) / k, mode="same")


def truth_rate(t, L, smooth_s=0.5):
    q = np.unwrap(np.arctan2(L["jy"] - L["y"], L["jx"] - L["x"]))
    return q, np.gradient(_smooth(t, q, smooth_s), t)


def offline_estimate(t, L, f, alpha, dkf_cfg):
    """舊 log：每次「新的」YOLO 量測（meas_valid、MPC 週期、時間戳不同）→ 重建視線角 → DKF。回傳拍攝時間、量測、估計。"""
    T0 = L["t"][0]
    m = (L.get("mpc_tick", np.ones_like(t)) == 1) & (L["meas_valid"] == 1) & np.isfinite(L["u2"])
    ts = L["yolo_ts"] - T0 if "yolo_ts" in L and np.isfinite(L["yolo_ts"]).any() else t
    m &= np.isfinite(ts)
    tc, idx = np.unique(ts[m], return_index=True)
    rows = np.where(m)[0][idx]
    psi_c = np.interp(tc, t, np.unwrap(L["psi"]))
    qm = np.array([los_azimuth_from_ideal(L["u2"][i], L["v2"][i], p, f, alpha)[0] for p, i in zip(psi_c, rows)])
    dkf = LOSRateDKF.from_config(dkf_cfg)
    est = np.full((len(tc), 2), np.nan)
    for k in range(len(tc)):
        dkf.update(qm[k], tc[k])
        est[k] = dkf.predict(tc[k])
    return tc, qm, est


def first_cross(tt, x, t0, thr):
    k = np.where((tt >= t0) & np.isfinite(x) & (np.abs(x) > thr))[0]
    return float(tt[k[0]] - t0) if len(k) else math.nan


def los_metrics(L, f, alpha, dkf_cfg, K=3.0, thr_dps=1.0, png_thr=0.05, name=""):
    t = L["t"] - L["t"][0]
    v = jeep_speed(t, L["jx"], L["jy"])
    tb, tr, te, ts = find_turn_window(t, v)
    if not math.isfinite(tb):                       # 不減速的曲線：用航向變化找轉彎
        tb, tr, te = find_turn_by_heading(t, L["jx"], L["jy"], t_stop=ts)
    use = t <= min(ts, t[-1])
    qT, qdT = truth_rate(t, L)
    online = "losrate_est" in L and np.isfinite(L["losrate_est"]).any()
    if online:
        tc = t
        qm = L["los_meas"] if "los_meas" in L else np.full_like(t, np.nan)
        est = np.column_stack([L["los_est"], L["losrate_est"]])
    else:
        tc, qm, est = offline_estimate(t, L, f, alpha, dkf_cfg)
    qT_c = np.interp(tc, t, qT)
    err_q = np.degrees((qm - qT_c + np.pi) % (2 * np.pi) - np.pi)
    qdT_c = np.interp(tc, t, qdT)
    out = dict(name=name, source_mode="online" if online else "offline", t_brake=tb)
    pre = (tc > 5) & (tc < tb - 2) if math.isfinite(tb) else (tc > 5)
    out["los_err_std_pre_deg"] = float(np.nanstd(err_q[pre]))
    out["los_err_mean_pre_deg"] = float(np.nanmean(err_q[pre]))
    out["rate_noise_pre_dps"] = float(np.degrees(np.sqrt(np.nanmean((est[pre, 1] - qdT_c[pre]) ** 2))))
    if math.isfinite(tb):
        R = L["R_truth"]
        w_turn = use & (t >= tb) & (t <= te)
        i_min = np.where(w_turn)[0][np.nanargmin(R[w_turn])]
        t_rmin = float(t[i_min])
        out["t_Rmin_after_brake"] = t_rmin - tb
        w = (tc >= tb) & (tc <= t_rmin)
        out["rate_err_turn_dps"] = float(np.degrees(np.sqrt(np.nanmean((est[w, 1] - qdT_c[w]) ** 2))))
        thr = math.radians(thr_dps)
        out["detect_truth_s"] = first_cross(t, qdT, tb, thr)
        out["detect_est_s"] = first_cross(tc, est[:, 1], tb, thr)
        out["detect_delay_s"] = out["detect_est_s"] - out["detect_truth_s"]
        out["warning_time_s"] = out["t_Rmin_after_brake"] - out["detect_est_s"]
        # 改進 2 的潛力：PNG 建議 K·q̇ 與 Yang 實際命令「往車轉彎方向」開始轉的時間
        qd_on_t = np.interp(t, tc[np.isfinite(est[:, 1])], est[np.isfinite(est[:, 1]), 1])
        u_ref = K * qd_on_t
        a = use & (t >= tb)
        sgn = np.sign(np.nanmean(qd_on_t[a & (t <= t_rmin)])) or -1.0    # 車轉彎造成的 q̇ 方向
        out["turn_sign"] = int(sgn)
        out["png_starts_s"] = first_cross(t, np.where(np.sign(u_ref) == sgn, u_ref, 0.0), tb, png_thr)
        out["yang_starts_s"] = first_cross(t, np.where(np.sign(L["u_cmd"]) == sgn, L["u_cmd"], 0.0), tb, png_thr)
        out["png_lead_s"] = out["yang_starts_s"] - out["png_starts_s"]
        hd = np.degrees(np.unwrap(L["psi"]))
        i0, i6 = np.searchsorted(t, tb), np.searchsorted(t, tb + 6.0)
        out["yang_heading_change_6s_deg"] = float((hd[min(i6, len(t) - 1)] - hd[i0]) * sgn)   # >0 = 往車轉的方向
        out["png_ref_max_radps"] = float(np.nanmax(np.abs(u_ref[a & (t <= t_rmin)])))
    series = dict(t=t, tc=tc, qdT=qdT, est=est, err_q=err_q, u=L["u_cmd"], tb=tb, K=K)
    return out, series


ROWS = [("source_mode", "估測來源（offline = 由 log 重建、online = 飛行中即時）", None),
        ("los_err_mean_pre_deg", "視線角誤差 平均（減速前, °）", 2), ("los_err_std_pre_deg", "視線角誤差 標準差（減速前, °）", 2),
        ("rate_noise_pre_dps", "q̇ 誤差 RMS（減速前, °/s）", 2), ("rate_err_turn_dps", "★ q̇ 誤差 RMS（減速 → 最近點, °/s）", 2),
        ("detect_truth_s", "真值 |q̇| > 1 °/s（減速後 s）", 1), ("detect_est_s", "估測 |q̇| > 1 °/s（減速後 s）", 1),
        ("detect_delay_s", "★ 偵測延遲（s）", 1), ("t_Rmin_after_brake", "最近點（減速後 s）", 1),
        ("warning_time_s", "★ 預警時間（偵測到 → 最近點, s）", 1),
        ("png_starts_s", "PNG 建議開始往車轉彎方向轉（減速後 s）", 1),
        ("yang_starts_s", "Yang 實際開始往車轉彎方向轉（減速後 s）", 1), ("png_lead_s", "★ PNG 可提早（s）", 1),
        ("yang_heading_change_6s_deg", "Yang 減速後 6 s 航向變化（+ = 往車轉彎方向, °）", 1),
        ("png_ref_max_radps", "PNG 建議最大值（減速 → 最近點, rad/s）", 2)]


def table(results):
    lines = ["| 項目 | " + " | ".join(r["name"] for r in results) + " | 平均 |", "|" + "---|" * (len(results) + 2)]
    for k, label, nd in ROWS:
        vals = [r.get(k, math.nan) for r in results]
        if nd is None:
            lines.append(f"| {label} | " + " | ".join(str(x) for x in vals) + " | |")
            continue
        cells = ["—" if not np.isfinite(x) else f"{x:.{nd}f}" for x in vals]
        fin = [x for x in vals if np.isfinite(x)]
        avg = f"{np.mean(fin):.{nd}f}" if fin else "—"
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {avg} |")
    return "\n".join(lines)


def plot(results, series, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(results)
    fig, ax = plt.subplots(3, n, figsize=(5 * n, 9), squeeze=False)
    for j, (r, s) in enumerate(zip(results, series)):
        tb = s["tb"] if math.isfinite(s["tb"]) else 0.0
        tt, tc = s["t"] - tb, s["tc"] - tb
        ax[0, j].plot(tc, s["err_q"], ".", ms=2)
        ax[0, j].set_title(f"{r['name']}: LOS azimuth error (deg)")
        ax[1, j].plot(tt, np.degrees(s["qdT"]), label="truth")
        ax[1, j].plot(tc, np.degrees(s["est"][:, 1]), label="DKF estimate")
        ax[1, j].set_ylim(-8, 8)
        ax[1, j].set_title("LOS rate q̇ (deg/s)")
        ax[1, j].legend(fontsize=8)
        ax[2, j].plot(tt, s["u"], label="Yang u_ψ command")
        qd = np.interp(s["t"], s["tc"][np.isfinite(s["est"][:, 1])], s["est"][np.isfinite(s["est"][:, 1]), 1])
        ax[2, j].plot(tt, s["K"] * qd, label=f"PNG K·q̇ (K = {s['K']:g})")
        ax[2, j].set_ylim(-1.0, 0.4)
        ax[2, j].set_title("yaw-rate command (rad/s)")
        ax[2, j].legend(fontsize=8)
        for a in ax[:, j]:
            a.axvline(0, color="k", ls="--", lw=0.8)
            a.set_xlim(-40, 25)
            a.grid(alpha=0.3)
        ax[2, j].set_xlabel("time from jeep braking (s)")
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--names", nargs="*")
    ap.add_argument("--profile", default="scaled", help="參數版本（取 f、H、R_d；預設 scaled）")
    ap.add_argument("--K", type=float, default=3.0, help="PNG 導航常數（Yan 2025 用 3）")
    ap.add_argument("--sigma-meas", type=float, help="覆寫 DKF 量測雜訊 (deg)")
    ap.add_argument("--q-acc", type=float, help="覆寫 DKF 加速度雜訊 (rad/s²)")
    ap.add_argument("--out", default="los_metrics")
    a = ap.parse_args(argv)
    params, xp, _ = build(profile=a.profile)
    f = float(camera_f(xp["camera"]))
    alpha = geo.alpha_from(params["H"], params["R_d"])
    cfg = dict(xp.get("los_dkf", {}))
    if a.sigma_meas is not None:
        cfg["sigma_meas_deg"] = a.sigma_meas
    if a.q_acc is not None:
        cfg["q_acc"] = a.q_acc
    names = a.names or [f"Run {i + 1}" for i in range(len(a.runs))]
    results, series = [], []
    for p, n in zip(a.runs, names):
        r, s = los_metrics(load_log(p), f, alpha, cfg, K=a.K, name=n)
        r["source"] = str(p)
        results.append(r)
        series.append(s)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tab = table(results)
    print(f"f = {f:.1f} px, α = {math.degrees(alpha):.1f}°, DKF = {cfg}\n")
    print(tab)
    (out / "los_metrics.md").write_text(tab + "\n", encoding="utf-8")
    (out / "los_metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float),
                                         encoding="utf-8")
    png = out / "los_compare.png"
    try:
        plot(results, series, png)
    except OSError:
        import time
        png = out / f"los_compare_{time.strftime('%H%M%S')}.png"
        plot(results, series, png)
    print(f"\n已存：{out / 'los_metrics.md'}、{out / 'los_metrics.json'}、{png}")


if __name__ == "__main__":
    main()
