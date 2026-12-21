"""量失速速度（最低可定高速度）：檢查飛機能不能用實機規模（--profile realflight，20 m/s）飛。

做法（每個坡度測一次，預設 0°、30°、45°）：
  1. 把飛機擺到高度 H、空速 v0，暫停 2 s 後開始；自駕儀（autopilot.py）定高並保持指定坡度。
  2. 前 hold_s 秒空速命令 = v0；之後每秒降 ramp（m/s），一直降到 v_end。
  3. 失速＝失速警告響起（sim/cockpit2/annunciators/stall_warning）、或坡度失控（偏離 25° 以上）、或機頭掉到 −8° 以下、
     或掉高度時攻角已 ≥ alpha_stall（預設 12°）。
     只掉高度、攻角卻不大 → 「自駕儀守不住高度（不是失速）」：2026-12-21 第一次實測，速度命令降太快（0.5 m/s²）
     把油門收到 0，飛機用滑翔掉高度，攻角只有 7°，被誤判成失速 → 預設改成每秒降 0.2 m/s，並分開記錄。
  4. 同時記錄攻角、總重（擺放後 2 s 的值）。

判斷（realflight：20 m/s）：最大測試坡度下「失速警告響起的空速」（沒有警告就用失速空速）≤ 17.4 m/s
  （20 m/s ÷ 1.15，留 15% 餘裕）→ 可以。坡度 φ 時失速速度 ≈ 平飛 × 1/√cosφ（30° ×1.07、45° ×1.19）。
  ⚠️ SP80 每邊油箱只裝得下約 5 kg（X-Plane 會截到容量），所以減油要用 --fuel 1 這種小值。

用法（飛機 PC，repo 根目錄；X-Plane 先載入要測的機型、飛在空中即可）：
    python -m yang2024.xplane.stall_check --profile realflight
    python -m yang2024.xplane.stall_check --profile realflight --fuel 1           # 每邊油箱 1 kg
    python -m yang2024.xplane.stall_check --profile realflight --flaps 0.5        # 襟翼放一半
    python -m yang2024.xplane.stall_check --dry-run                               # 假 X-Plane（沒有失速模型，只測程式）
"""
import argparse
import math
from pathlib import Path

import numpy as np

from .autopilot import BankToTurnAutopilot
from .common import Recorder, add_profile_arg, output_dir, save_json, setup

G = 9.81
EXTRA_DREFS = ["sim/flightmodel/position/alpha", "sim/cockpit2/annunciators/stall_warning",
               "sim/flightmodel/weight/m_total", "sim/flightmodel/controls/flaprqst"]
REQUIRED = 17.4        # 最大測試坡度下的失速（警告）速度上限：20 m/s ÷ 1.15


def read_extra(link):
    try:
        rows = link.c.getDREFs(EXTRA_DREFS)
        return [float(r[0]) if len(r) else float("nan") for r in rows]
    except Exception:  # noqa: BLE001 — 只是記錄用
        return [float("nan")] * len(EXTRA_DREFS)


def run_one(link, clock, xp, H, bank_deg, v0, v_end, ramp, hold_s, drop_m, rec, alpha_stall=12.0):
    """回傳這個坡度的結果 dict。"""
    ap_cfg = xp["autopilot"]
    st = link.read()
    link.place(st.x, st.y, st.z - st.agl + H, st.psi, v0, throttle=ap_cfg["thr_trim"])
    clock.sleep(2.0)
    autopilot = BankToTurnAutopilot(ap_cfg, V_cmd=v0, H_cmd=H)
    tick = 1.0 / xp["loop"]["control_hz"]
    min_agl = xp["loop"]["min_agl_ratio"] * H
    t_ramp_end = hold_s + (v0 - v_end) / ramp
    t0 = last = clock.now()
    res = dict(bank_deg=bank_deg, v_detect=None, stalled=False, reason="到 v_end 都沒有失速、也守得住高度",
               v_min_hold=None, v_warn=None, alpha_at_detect=None, alpha_max=None, weight_kg=None, flap=None)
    alpha_max = -math.inf
    v_min_hold = math.inf
    link.pause(False)
    try:
        while True:
            now = clock.now()
            el = now - t0
            dt, last = now - last, now
            st = link.read()
            alpha, warn, m_total, flap = read_extra(link)
            if el > 2.0 and res["weight_kg"] is None and math.isfinite(m_total):   # 擺放後 2 s：油量已套用
                res["weight_kg"], res["flap"] = m_total, flap
            if math.isfinite(alpha) and el > 2.0:        # 擺放瞬間攻角會跳一下（2026-12-21 實測第一筆 16°），不算
                alpha_max = max(alpha_max, alpha)
            V_cmd = v0 if el < hold_s else max(v_end, v0 - ramp * (el - hold_s))
            autopilot.V_cmd = V_cmd
            # 前 3 s 平飛，之後保持坡度：phi_cmd = −atan(V·u/g) → u = −g·tan(φ)/V
            phi_target = bank_deg if el > 3.0 else 0.0
            u = -G * math.tan(math.radians(phi_target)) / max(st.airspeed, 1.0)
            elev, ail, rud, thr = autopilot.update(st, u, dt)
            link.controls(elev, ail, rud, thr)
            drop = H - st.agl
            rec.add(t=now, bank_target=phi_target, V_cmd=V_cmd, airspeed=st.airspeed, agl=st.agl, drop=drop, vz=st.vz,
                    roll=st.roll_deg, pitch=st.pitch_deg, alpha=alpha, stall_warning=warn, weight=m_total,
                    elevator=elev, throttle=thr, theta_cmd=autopilot.last["theta_cmd"])
            if el > hold_s and abs(drop) < 5.0:
                v_min_hold = min(v_min_hold, st.airspeed)
            if res["v_warn"] is None and el > 3.0 and math.isfinite(warn) and warn > 0.5:
                res["v_warn"] = st.airspeed
            if el > hold_s + 2.0:
                reason, stalled = None, True
                if abs(st.roll_deg - phi_target) > 25.0:
                    reason = f"失速：坡度失控（{st.roll_deg:+.0f}°）"
                elif st.pitch_deg < -8.0:
                    reason = f"失速：機頭掉下（{st.pitch_deg:.0f}°）"
                elif drop > drop_m and st.vz < -1.0:
                    if (math.isfinite(alpha) and alpha >= alpha_stall) or res["v_warn"] is not None:
                        reason = f"失速：守不住高度且攻角 {alpha:.0f}°"
                    else:
                        reason, stalled = (f"自駕儀守不住高度（低 {drop:.0f} m，攻角只有 {alpha:.0f}°、油門 {thr:.2f}，不是失速）"), False
                if reason:
                    res.update(v_detect=st.airspeed, reason=reason, alpha_at_detect=alpha, stalled=stalled)
                    break
            if st.agl < min_agl:
                res.update(reason=f"離地 {st.agl:.0f} m 太低，中止")
                break
            if el > t_ramp_end + 5.0:
                break
            clock.sleep(tick - (clock.now() - now))
    finally:
        link.pause(True)
    res["v_min_hold"] = v_min_hold if math.isfinite(v_min_hold) else None
    res["alpha_max"] = alpha_max if math.isfinite(alpha_max) else None
    return res


def plot(rec, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = rec.column("t")
    t = t - t[0]
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(t, rec.column("V_cmd"), label="airspeed command")
    ax[0].plot(t, rec.column("airspeed"), label="airspeed")
    ax[0].set_ylabel("m/s")
    ax[1].plot(t, -rec.column("drop"), label="AGL − H (m)")
    ax[1].plot(t, rec.column("pitch"), label="pitch (deg)")
    ax[1].plot(t, rec.column("alpha"), label="alpha (deg)")
    ax[2].plot(t, rec.column("roll"), label="roll (deg)")
    ax[2].plot(t, rec.column("bank_target"), label="bank target (deg)")
    ax[2].set_xlabel("t (s)")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle("Stall check: " + "; ".join(
        f"bank {r['bank_deg']:g}° → {('%.1f m/s' % r['v_detect']) if r['v_detect'] else 'no stall'}" for r in results))
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bank", type=float, nargs="*", default=[0.0, 30.0, 45.0], help="要測的坡度（度）")
    ap.add_argument("--v0", type=float, default=None, help="起始空速（預設 V_t + 10）")
    ap.add_argument("--v-end", type=float, default=8.0, help="空速命令最低降到多少")
    ap.add_argument("--ramp", type=float, default=0.2, help="空速命令每秒降多少（m/s）；太快會把油門收到 0、變成滑翔")
    ap.add_argument("--alpha-stall", type=float, default=12.0, help="掉高度時攻角 ≥ 這個值才算失速（度）")
    ap.add_argument("--hold", type=float, default=10.0, help="開始降速前先穩定幾秒")
    ap.add_argument("--drop", type=float, default=15.0, help="比目標高度低多少公尺算守不住")
    ap.add_argument("--fuel", type=float, default=None, help="每邊油箱油量 kg（預設 xp_params.yaml aircraft.fuel_kg_per_tank）")
    ap.add_argument("--flaps", type=float, default=None, help="襟翼放出比例 0–1（預設不設定）")
    ap.add_argument("--dry-run", action="store_true", help="用假的 X-Plane（沒有失速模型，只測程式）")
    ap.add_argument("--out", default=None)
    add_profile_arg(ap)
    a = ap.parse_args(argv)

    link, clock, params, xp, k = setup(dry_run=a.dry_run, profile=a.profile)
    if a.fuel is not None:
        link.aircraft["fuel_kg_per_tank"] = a.fuel
    if a.flaps is not None:
        link.aircraft["flap_ratio"] = a.flaps
    H, V = params["H"], params["V_t"]
    v0 = a.v0 if a.v0 is not None else V + 10.0
    out = Path(a.out) if a.out else output_dir(xp, "stall_check")
    out.mkdir(parents=True, exist_ok=True)
    print(f"[stall check] H = {H:g} m、起始 {v0:g} m/s，先穩定 {a.hold:g} s，再每秒降 {a.ramp:g} m/s 到 {a.v_end:g} m/s；"
          f"油量每邊 {link.aircraft.get('fuel_kg_per_tank', 232)} kg、襟翼 {link.aircraft.get('flap_ratio')}")
    rec, results = Recorder(), []
    try:
        for b in a.bank:
            print(f"[stall check] 坡度 {b:g}° ...")
            r = run_one(link, clock, xp, H, b, v0, a.v_end, a.ramp, a.hold, a.drop, rec, alpha_stall=a.alpha_stall)
            results.append(r)
            vd = f"{r['v_detect']:.1f} m/s" if r["v_detect"] else "—"
            rnd = lambda x: None if x is None else round(x, 1)
            print(f"  → 停在 {vd}（{r['reason']}）；失速警告 {rnd(r['v_warn'])} m/s；最大攻角 {rnd(r['alpha_max'])}°；"
                  f"最後還守得住高度的空速 {rnd(r['v_min_hold'])} m/s；總重 {rnd(r['weight_kg'])} kg")
    except KeyboardInterrupt:
        print("\n[stall check] 使用者中斷")
    finally:
        link.pause(True)
        if rec.rows:
            rec.save_csv(out / "log.csv")
            plot(rec, results, out / "stall_check.png")
        verdict = None
        if results:
            r = max(results, key=lambda x: x["bank_deg"])
            v_lim = r["v_warn"] if r["v_warn"] is not None else (r["v_detect"] if r["stalled"] else None)
            if v_lim is None and r["v_detect"] is None:
                verdict = f"可以：坡度 {r['bank_deg']:g}° 降到 {a.v_end:g} m/s 都沒有失速"
            elif v_lim is None:
                verdict = f"無法判斷：坡度 {r['bank_deg']:g}° 時是自駕儀先守不住高度（不是失速），試 --ramp 0.1 或先做 step_test 調定高"
            elif v_lim <= REQUIRED:
                verdict = f"可以用 20 m/s 飛：坡度 {r['bank_deg']:g}° 時失速（警告）速度 {v_lim:.1f} ≤ {REQUIRED} m/s"
            else:
                verdict = f"還不行：坡度 {r['bank_deg']:g}° 時失速（警告）速度 {v_lim:.1f} > {REQUIRED} m/s，需要再降失速速度"
        save_json(out / "summary.json", {"results": results, "verdict": verdict, "fuel_kg_per_tank": link.aircraft.get("fuel_kg_per_tank", 232),
                                         "flap_ratio": link.aircraft.get("flap_ratio"), "profile": a.profile, "v0": v0, "ramp": a.ramp})
        print(f"[stall check] 判斷：{verdict or '（沒有坡度 45° 的結果，或到 v_end 都沒有失速）'}")
        print(f"[stall check] 結果在 {out}")
    return out, results


if __name__ == "__main__":
    main()
