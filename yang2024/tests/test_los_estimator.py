"""改進 1：視線角 + DKF 的離線檢查。"""
import math

import numpy as np
import pytest

from yang2024 import geometry as geo
from yang2024.los_estimator import LOSRateDKF, los_azimuth_from_ideal, los_azimuth_from_pixel, wrap


def test_los_azimuth_matches_truth_direction():
    """目標在世界座標 (100, 50, -300) 相對飛機；相機任意朝向，像素 → 方位角 = atan2(50, 100)。"""
    f, psi = 1662.8, math.radians(30)
    rel = np.array([100.0, 50.0, -300.0])
    C_H = geo.camera_rows(math.radians(20), math.radians(-60))
    cam = C_H @ (geo.rot_z(psi).T @ rel)
    u, v = f * cam[0] / cam[2], f * cam[1] / cam[2]
    az, el = los_azimuth_from_pixel(u, v, C_H, psi, f)
    assert az == pytest.approx(math.atan2(50, 100), abs=1e-9)
    assert el == pytest.approx(math.atan2(-300, math.hypot(100, 50)), abs=1e-9)
    # Ideal State 路徑：同一條射線
    alpha = math.atan(300 / 150)
    u2, v2, _, _, ok = geo.ideal_and_down_from_ray(geo.ray_level_from_pixel(u, v, C_H, f), alpha, f)
    assert ok
    assert los_azimuth_from_ideal(u2, v2, psi, f, alpha)[0] == pytest.approx(az, abs=1e-9)


def _run(rate_dps, T=10.0, hz=12.5, noise_deg=0.2, delay=0.045, drop=None, q0=0.0, seed=0):
    rng = np.random.default_rng(seed)
    dkf = LOSRateDKF(sigma_meas_deg=0.3, q_acc=0.08)
    w = math.radians(rate_dps)
    out = []
    for k in range(int(T * hz)):
        t_now = k / hz
        t_cap = t_now - delay
        if drop is None or not (drop[0] <= t_now < drop[1]):
            dkf.update(wrap(q0 + w * t_cap + math.radians(noise_deg) * rng.standard_normal()), t_cap)
        out.append((t_now, *dkf.predict(t_now)))
    return np.array(out), w


def test_constant_rate_converges_and_compensates_delay():
    out, w = _run(2.0)
    t, q, qd = out.T
    late = t > 5
    assert np.degrees(np.sqrt(np.mean((qd[late] - w) ** 2))) < 0.3          # 角速率誤差 < 0.3 °/s
    # 推算到「現在」：角度誤差應遠小於延遲造成的 2°/s × 45 ms
    err = np.degrees(np.abs(wrap(q[late] - w * t[late])))
    assert np.median(err) < 0.15


def test_dropout_keeps_predicting():
    out, w = _run(3.0, T=12, drop=(6.0, 8.0))
    t, q, qd = out.T
    gap = (t > 6.5) & (t < 8.0)
    assert np.all(np.isfinite(q[gap]))
    assert np.degrees(np.max(np.abs(wrap(q[gap] - w * t[gap])))) < 1.0       # 漏框 2 s 仍沿著模型推算


def test_wraps_across_pi():
    out, w = _run(-5.0, T=6, q0=math.radians(-178), noise_deg=0.05)
    t, q, qd = out.T
    assert np.all(np.abs(q) <= math.pi + 1e-9)
    assert np.degrees(qd[-1]) == pytest.approx(-5.0, abs=0.5)                # 跨過 ±180° 角速率不會爆掉


def test_old_or_duplicate_measurement_ignored():
    d = LOSRateDKF()
    assert d.update(0.1, 1.0)
    assert not d.update(0.2, 1.0)
    assert not d.update(0.2, 0.9)
    assert d.n_updates == 1


def test_run_yang_logs_los_and_analyze_los_runs(tmp_path):
    """run_yang（假 X-Plane）會記錄 los_* 欄位；analyze_los 能讀（線上模式）並輸出結果。"""
    from yang2024.xplane import analyze_los, run_yang
    from yang2024.xplane.analyze_turn import load_log
    out = run_yang.main(["--dry-run", "--time", "10", "--out", str(tmp_path / "run")])
    L = load_log(out)
    for c in ("los_meas", "los_est", "losrate_est", "los_truth"):
        assert c in L
    assert np.isfinite(L["losrate_est"]).sum() > 100
    analyze_los.main([str(out), "--out", str(tmp_path / "los")])
    assert (tmp_path / "los" / "los_metrics.md").exists()


def _dropout_run(tmp_path, name, extra, monkeypatch, drop=(12.0, 20.0)):
    """假 X-Plane、真值量測，在 drop 時段強制「偵測不到」。回傳 log。"""
    from yang2024.xplane import camera as camera_mod
    from yang2024.xplane import run_yang
    from yang2024.xplane.analyze_turn import load_log
    state = {"t0": None}
    orig = camera_mod.XPCamera.in_image

    def in_image(self, u, v):
        import time as _t
        now = run_yang._DROP_CLOCK() if hasattr(run_yang, "_DROP_CLOCK") else None
        if now is not None:
            if state["t0"] is None:
                state["t0"] = now
            if drop[0] <= now - state["t0"] < drop[1]:
                return False
        return orig(self, u, v)
    monkeypatch.setattr(camera_mod.XPCamera, "in_image", in_image)
    orig_setup = run_yang.setup

    def setup_spy(*a, **k):
        out = orig_setup(*a, **k)
        monkeypatch.setattr(run_yang, "_DROP_CLOCK", out[1].now, raising=False)
        return out
    monkeypatch.setattr(run_yang, "setup", setup_spy)
    out = run_yang.main(["--dry-run", "--time", "26", "--vc", "10", "--out", str(tmp_path / name)] + extra)
    return load_log(out)


def test_los_predict_keeps_camera_on_target_and_leaves_mpc_unchanged(tmp_path, monkeypatch):
    base = _dropout_run(tmp_path, "base", [], monkeypatch)
    pred = _dropout_run(tmp_path, "pred", ["--los-predict"], monkeypatch)
    n = min(len(base["t"]), len(pred["t"]))
    assert (base["predicted"][:n] == 1).sum() > 50                       # 真的有跟丟
    both = (base["predicted"][:n] == 1) & (pred["predicted"][:n] == 1)
    first_lost = np.argmax(both)
    end_both = first_lost + np.argmax(~both[first_lost:])
    # 兩邊都在跟丟（推算）期間，MPC 命令完全相同：階段 1b 不改控制器，只改雲台與閘門用的預測方向
    assert np.nanmax(np.abs(base["u_cmd"][:end_both] - pred["u_cmd"][:end_both])) < 1e-9
    # 1b 找回目標不會比原版晚（原版推算方向偏太多，被閘門擋掉）
    back_b = first_lost + np.argmax(base["meas_valid"][first_lost:n] == 1)
    back_p = first_lost + np.argmax(pred["meas_valid"][first_lost:n] == 1)
    assert back_p <= back_b
    # 跟丟期間：目標離畫面中心的最大距離（真值投影）較小
    off_b = np.hypot(base["u1_truth"][:n][both], base["v1_truth"][:n][both])
    off_p = np.hypot(pred["u1_truth"][:n][both], pred["v1_truth"][:n][both])
    assert np.nanmax(off_p) < np.nanmax(off_b)
