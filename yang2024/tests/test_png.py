"""改進 2：PNG 參考命令。"""
import math

import numpy as np
import pytest

from yang2024.models import corner_profile
from yang2024.png import PNGReference


def test_png_clip_fade_and_modes():
    png = PNGReference(K=3.0, weight=1e5, u_max=0.3125, el_full_deg=50, el_zero_deg=70, modes=("Jg", "J2"))
    u, w = png(math.radians(2.0), math.radians(-30), "Jg")
    assert u == pytest.approx(3 * math.radians(2.0)) and w == pytest.approx(1e5)
    u, w = png(math.radians(20.0), math.radians(-30), "J2")
    assert u == pytest.approx(0.3125)                                     # 限制在 u_max
    assert png(0.01, math.radians(-60), "Jg")[1] == pytest.approx(0.5e5)   # 俯角 60°：權重一半
    assert png(0.01, math.radians(-75), "Jg")[1] == 0.0                     # 接近正下方：不用
    assert png(0.01, math.radians(-30), "J1") == (0.0, 0.0)                 # 不在清單的模式 = 原版
    assert png(float("nan"), -0.5, "Jg") == (0.0, 0.0)


def test_orbit_rate_reference():
    """盤旋式參考：q̇ 等於盤旋角速率時 u_ref = 盤旋角速率（不是 K 倍）。"""
    wr = -30.0 / 150.0
    png = PNGReference(K=2.0, weight=1.0, u_max=0.3125, modes=("J1",), orbit_modes=("J1",), orbit_rate=wr)
    assert png(wr, math.radians(-40), "J1")[0] == pytest.approx(wr)
    assert png(wr + 0.05, math.radians(-40), "J1")[0] == pytest.approx(wr + 2 * 0.05)


def test_mpc_png_weight_zero_is_yang():
    """w = 0 時 MPC 解和原版完全相同；w > 0 時往 u_ref 靠。"""
    from yang2024.mpc import YangMPC
    from yang2024.xplane.config import build
    p, _, _ = build(profile="scaled")
    mpc = YangMPC(p)
    U0 = np.zeros(p["N_p"])
    U_a, _ = mpc.solve("J2", -300.0, 200.0, 0.0, U0)
    U_b, _ = mpc.solve("J2", -300.0, 200.0, 0.0, U0, u_ref=0.2, w_png=0.0)
    assert np.allclose(U_a, U_b)
    U_c, _ = mpc.solve("J2", -300.0, 200.0, 0.0, U0, u_ref=-0.2, w_png=1e7)
    assert U_c[0] < U_a[0]


def test_corner_profile():
    prof = corner_profile(10.0, v0=20.0, a_brake=2.5, a_lat=3.0, radius=20.0)
    tb, t1, t2, t3 = prof.times
    assert prof(5.0) == (20.0, 0.0)
    v_turn = math.sqrt(60.0)
    assert t1 == pytest.approx(10.0 + (20.0 - v_turn) / 2.5)
    v, w = prof(0.5 * (t1 + t2))
    assert v == pytest.approx(v_turn) and w == pytest.approx(-v_turn / 20.0)   # 右轉
    assert (t2 - t1) * v_turn / 20.0 == pytest.approx(math.pi / 2)            # 轉 90°
    assert prof(t3 + 1.0) == (20.0, 0.0)


def test_run_yang_png_dry_run(tmp_path):
    """假 X-Plane：--png 能跑、有記錄 u_ref／w_png；--png-w 0 時命令和原版完全相同。"""
    import json
    from yang2024.xplane import run_yang
    from yang2024.xplane.analyze_turn import load_log
    base = load_log(run_yang.main(["--dry-run", "--time", "12", "--out", str(tmp_path / "b")]))
    zero = load_log(run_yang.main(["--dry-run", "--time", "12", "--png", "--png-w", "0", "--out", str(tmp_path / "z")]))
    n = min(len(base["u_cmd"]), len(zero["u_cmd"]))
    assert np.nanmax(np.abs(base["u_cmd"][:n] - zero["u_cmd"][:n])) < 1e-9
    out = run_yang.main(["--dry-run", "--time", "12", "--png", "--out", str(tmp_path / "p")])
    L = load_log(out)
    assert "u_ref" in L and "w_png" in L
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))["summary"]
    assert s["png"] is True and s["png_modes"] == ["Jg"]
