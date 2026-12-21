"""實機規模（--profile realflight：V 20 m/s、H 120 m、R_M 100 m）的情境篩選：數值模擬，不需要 X-Plane。

問題：改成實機規模後，改進 2（PNG 提前參考，只在追近 J_g）的效果還在嗎？要用什麼情境在 X-Plane 驗證？

1. 校正：先用目前的尺度版（scaled：30 m/s、300 m、800 m 起始、吉普車 20 m/s 不減速大彎、半徑約 94 m）
   跑原版 vs 本研究，和 X-Plane 結果（results/20261130_png_curve800：轉彎後進入 300 m 早 3.4 s）比對。
2. 掃描：realflight，吉普車 10／12／14 m/s，轉彎時距離 214／300／400 m（2.1／3／4 R_M）。
3. 敏感度：主情境（10 m/s、轉彎時 400 m）改吉普車轉彎半徑（30／94 m）與偏航延遲 τ（0.52／0.8 s）。

主要指標：轉彎後進入 R_M 的時間（= 「追到」），以及追近階段的最大坡度、|u_ψ| 最大。
飛機偏航率一階延遲 τ = 0.52 s、增益 1.05（SP80 實測）；視線角量測雜訊 0.2°。
注意：數值模擬的雲台是理想的，影像誤差（目標偏離畫面中心）不代表 X-Plane，不拿來下結論。

用法：
    python -m yang2024.realflight_sim --out results/20261221_realflight_sim
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from .models import corner_profile
from .mpc import YangMPC
from .png import PNGReference
from .sim import simulate
from .xplane.config import build

T_TURN = 8.6       # 起始後幾秒吉普車開始轉彎（realflight 起始距離 = 轉彎時距離 + (20 − V_jeep)·T_TURN）


def scenario(profile, v_jeep, radius, start, t_turn, T, png_w=None, K=3.0, seed=0, tau=0.52, gain=1.05):
    params, xp, _ = build(profile=profile)
    p = dict(params)
    p.update(yaw_tau=tau, yaw_gain=gain, uav_init=[0.0, -start], uav_heading_init=math.pi / 2,
             target_init=[0.0, 0.0], target_heading_init=math.pi / 2)
    # 不減速大彎：corner_profile 的側向加速度上限給到 v²/r 以上，彎中就不會減速
    prof = corner_profile(t_turn, v0=v_jeep, a_lat=v_jeep ** 2 / radius + 0.01, radius=radius)
    png = PNGReference(K=K, weight=png_w, u_max=p["u_max"], modes=("Jg",)) if png_w else None
    log = simulate(p, "switch", Vc=v_jeep, T=T, target_profile=prof, mpc=YangMPC(p), png=png,
                   los_noise_deg=0.2, seed=seed)
    return {k: np.asarray(v) for k, v in log.items()}, p


def metrics(log, p, t_turn, R_M, post_max=18.0):
    t, R = log["t"], log["R"]
    a = np.where((t >= t_turn) & (R <= R_M))[0]
    t_in = float(t[a[0]] - t_turn) if len(a) else math.nan
    end = t_turn + min(t_in if math.isfinite(t_in) else post_max, post_max)
    w = (t >= t_turn) & (t <= end)          # 追近階段：轉彎 → 進入 R_M
    bank = np.degrees(np.arctan(p["V_t"] * np.abs(log["psi_rate"]) / 9.81))
    return dict(t_in=t_in, R_turn=float(R[np.searchsorted(t, t_turn)]),
                bank_max=float(np.nanmax(bank[w])), u_max=float(np.nanmax(np.abs(log["u_psi"][w]))))


def compare(profile, v_jeep, radius, start, t_turn, T, R_M, w, seeds=(0, 1, 2), tau=0.52):
    res = {}
    for name, pw in (("original", None), ("proposed", w)):
        ms = [metrics(*scenario(profile, v_jeep, radius, start, t_turn, T, png_w=pw, seed=s, tau=tau), t_turn, R_M)
              for s in seeds]
        res[name] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    res["earlier_s"] = res["original"]["t_in"] - res["proposed"]["t_in"]
    res["earlier_pct"] = 100.0 * res["earlier_s"] / res["original"]["t_in"]
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/realflight_sim")
    ap.add_argument("--quick", action="store_true", help="只跑主情境（測試用）")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _, xp_rf, _ = build(profile="realflight")
    w_rf = float(xp_rf["png"]["weight"])
    rows = []

    def add(group, label, r, **info):
        rows.append(dict(group=group, label=label, **info, **{f"{m}_{k}": v for m in ("original", "proposed")
                                                              for k, v in r[m].items()},
                         earlier_s=r["earlier_s"], earlier_pct=r["earlier_pct"]))
        print(f"[{group}] {label}: 原版 {r['original']['t_in']:.2f} s、本研究 {r['proposed']['t_in']:.2f} s → 早 "
              f"{r['earlier_s']:.2f} s（{r['earlier_pct']:.1f}%）；坡度 {r['original']['bank_max']:.1f}° / "
              f"{r['proposed']['bank_max']:.1f}°", flush=True)

    if not a.quick:
        add("calibration", "scaled：20 m/s、半徑 94 m、800 m 起始",
            compare("scaled", 20.0, 94.0, 800.0, 15.8, 40.0, 300.0, 1e6), v_jeep=20.0, R_turn=642.0)
        for vj in (10.0, 12.0, 14.0):
            radius = max(30.0, vj ** 2 / 3.3)
            for R_turn in (214.0, 300.0, 400.0):
                start = R_turn + (20.0 - vj) * T_TURN
                add("sweep", f"車 {vj:g} m/s、轉彎時 {R_turn:g} m", compare("realflight", vj, radius, start, T_TURN, 50.0, 100.0, w_rf),
                    v_jeep=vj, R_turn=R_turn, start=start, radius=radius)
    for radius, tau in ((30.0, 0.52), (94.0, 0.52), (30.0, 0.8)):
        add("sensitivity", f"主情境（車 10 m/s、轉彎時 400 m）半徑 {radius:g} m、τ {tau:g} s",
            compare("realflight", 10.0, radius, 486.0, T_TURN, 50.0, 100.0, w_rf, tau=tau),
            v_jeep=10.0, R_turn=400.0, start=486.0, radius=radius, tau=tau)
    (out / "realflight_sim.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = ["| 組別 | 情境 | 原版進入 R_M (s) | 本研究 (s) | 早 (s) | 早 (%) | 最大坡度 原版／本研究 (°) |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['group']} | {r['label']} | {r['original_t_in']:.2f} | {r['proposed_t_in']:.2f} | {r['earlier_s']:.2f} | "
                     f"{r['earlier_pct']:.1f} | {r['original_bank_max']:.1f}／{r['proposed_bank_max']:.1f} |")
    (out / "realflight_sim.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
