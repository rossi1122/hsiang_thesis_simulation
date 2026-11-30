"""改進 2 的數值模擬調參：吉普車路口減速右轉，Yang 原版 vs. 加 PNG 參考命令（不需要 X-Plane）。

設定對齊 X-Plane 基準（尺度版）：V = 30 m/s、H = 300 m、R_d = 150 m、R_M = 300 m、u_max = 0.3125；
飛機從吉普車正後方 700 m 起始；吉普車 20 m/s，減速時飛機約在 320 m（X-Plane 基準 281–363 m）；
飛機偏航率一階延遲 τ = 0.52 s、增益 1.05（X-Plane 實測）；視線角量測雜訊 0.2°（模擬 YOLO）。

指標和 X-Plane 一樣（yang2024/xplane/analyze_turn.py）：
  指標一：轉彎時（減速 → 回到原速 + 5 s）跑出 [150, 300] m 的時間（> 300 m 只算進入範圍之後）
  輔助：最近距離、減速後最大坡度、u_ψ 飽和比例

用法：
    python -m yang2024.png_sim                 # 基準 + 預設網格
    python -m yang2024.png_sim --K 3 --w 1e6   # 單一組
"""
import argparse
import itertools
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from .models import corner_profile
from .mpc import YangMPC
from .png import PNGReference
from .sim import simulate
from .xplane.config import build

ROOT = Path(__file__).resolve().parents[1]


def scenario_params(tau=0.52, gain=1.05):
    params, _, _ = build(profile="scaled")
    p = dict(params)
    p.update(yaw_tau=tau, yaw_gain=gain, uav_init=[0.0, -700.0], uav_heading_init=math.pi / 2,
             target_init=[0.0, 0.0], target_heading_init=math.pi / 2)
    return p


def run(p, png=None, t_brake=38.0, post=20.0, mpc=None, noise=0.2, seed=0):
    prof = corner_profile(t_brake)
    log = simulate(p, "switch", Vc=20.0, T=t_brake + post, target_profile=prof, mpc=mpc, png=png,
                   los_noise_deg=noise, seed=seed)
    return log, prof


def metrics(log, prof, p, band=(150.0, 300.0), after=5.0):
    t, R = log["t"], log["R"]
    tb, _, _, t3 = prof.times
    te = t3 + after
    win = (t >= tb) & (t <= te)
    inside = np.where(win & (R <= band[1]))[0]
    t_enter = t[inside[0]] if len(inside) else math.inf
    dt = p["dt"]
    below = float(np.sum(win & (R < band[0])) * dt)
    above = float(np.sum(win & (R > band[1]) & (t >= t_enter)) * dt)
    post = t >= tb
    bank = np.degrees(np.arctan(p["V_t"] * np.abs(log["psi_rate"]) / p.get("gravity", 9.81)))
    i_min = np.where(win)[0][np.argmin(R[win])]
    return dict(metric1_s=below + above, below_s=below, above_s=above, R_min=float(R[i_min]),
                t_Rmin_after_brake=float(t[i_min] - tb), R_at_brake=float(R[np.searchsorted(t, tb)]),
                max_bank_deg=float(np.max(bank[post])),
                u_sat_ratio=float(np.mean(np.abs(log["u_psi"][post]) >= 0.999 * p["u_max"])),
                solve_ms_mean=float(np.mean(log["solve_time"]) * 1e3))


def plot(runs, path, t_brake):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for name, (log, _) in runs.items():
        tt = log["t"] - t_brake
        ax[0, 0].plot(log["x"], log["y"], label=name)
        ax[0, 1].plot(tt, log["R"], label=name)
        ax[1, 0].plot(tt, log["u_psi"], label=name)
        ax[1, 1].plot(tt, np.degrees(np.arctan(30.0 * log["psi_rate"] / 9.81)), label=name)
    log0 = next(iter(runs.values()))[0]
    ax[0, 0].plot(log0["tx"], log0["ty"], "k", lw=2, label="jeep")
    ax[0, 0].set_aspect("equal")
    ax[0, 0].set_title("trajectory (m)")
    ax[0, 1].axhspan(150, 300, color="tab:green", alpha=0.1)
    ax[0, 1].set_title("horizontal distance R (m)")
    ax[1, 0].set_title("u_ψ command (rad/s)")
    ax[1, 1].set_title("bank angle (deg, + = left)")
    for a in ax.ravel()[1:]:
        a.axvline(0, color="k", ls="--", lw=0.8)
        a.set_xlim(-10, 20)
        a.set_xlabel("time from jeep braking (s)")
        a.grid(alpha=0.3)
    ax[0, 0].grid(alpha=0.3)
    ax[0, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--K", type=float, nargs="*", default=[2.0, 3.0, 4.0])
    ap.add_argument("--w", type=float, nargs="*", default=[1e5, 1e6, 1e7])
    ap.add_argument("--modes", nargs="*", default=["Jg,J2", "Jg,J2,J1"])
    ap.add_argument("--t-brake", type=float, default=38.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    p = scenario_params()
    mpc = YangMPC(p)
    out = Path(a.out) if a.out else ROOT / "results" / f"{datetime.now():%Y%m%d}_png_sim"
    out.mkdir(parents=True, exist_ok=True)
    rows, runs = [], {}
    log, prof = run(p, None, a.t_brake, mpc=mpc)
    m = metrics(log, prof, p)
    rows.append(dict(name="Yang (baseline)", K=None, w=0.0, modes="—", **m))
    runs["Yang"] = (log, prof)
    for K, w, modes in itertools.product(a.K, a.w, a.modes):
        png = PNGReference(K=K, weight=w, u_max=p["u_max"], modes=tuple(modes.split(",")))
        log, prof = run(p, png, a.t_brake, mpc=mpc)
        m = metrics(log, prof, p)
        name = f"PNG K={K:g} w={w:.0e} [{modes}]"
        rows.append(dict(name=name, K=K, w=w, modes=modes, **m))
        runs[name] = (log, prof)
    keys = [("metric1_s", "指標一 (s)", 1), ("below_s", "R<150 (s)", 1), ("above_s", "進入後 >300 (s)", 1),
            ("R_min", "最近距離 (m)", 0), ("max_bank_deg", "最大坡度 (°)", 0), ("u_sat_ratio", "u 飽和比例", 2),
            ("solve_ms_mean", "求解 (ms)", 1)]
    lines = ["| 設定 | " + " | ".join(k[1] for k in keys) + " |", "|" + "---|" * (len(keys) + 1)]
    for r in rows:
        lines.append(f"| {r['name']} | " + " | ".join(f"{r[k]:.{nd}f}" for k, _, nd in keys) + " |")
    table = "\n".join(lines)
    print(table)
    (out / "png_sim.md").write_text(table + "\n", encoding="utf-8")
    (out / "png_sim.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    # 圖：基準 + 指標一最好的 3 組
    best = sorted(rows[1:], key=lambda r: (r["metric1_s"], -r["R_min"]))[:3]
    sel = {"Yang": runs["Yang"]}
    sel.update({r["name"]: runs[r["name"]] for r in best})
    plot(sel, out / "png_sim.png", a.t_brake)
    print(f"\n已存：{out}")
    return out, rows


if __name__ == "__main__":
    main()
