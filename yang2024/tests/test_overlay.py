"""overlay 畫面文字（2026-12-21 精簡）：不出現 Yang 2024、n1、s2；提前參考只在 Proposed 顯示。"""
import numpy as np

from yang2024.xplane.overlay import WINDOW_NAME, text_lines


def _all_text(s):
    return " | ".join(t for t, _, _ in text_lines(s))


BASE = dict(R_M=100.0, t=5.0, R=300.0, u_cmd=-0.05, roll=8.0, mode="Jg", vision_text="YOLO: detected", gimbal_text="")


def test_no_yang_n1_s2():
    for s in (dict(BASE, method="Original: IBVS-MPC", png=False),
              dict(BASE, method="Proposed: IBVS-MPC + LOS-rate lead", png=True, qdot=0.01, u_ref=-0.03, w_png=3.6e5)):
        txt = _all_text(s)
        assert "Yang" not in txt and "yang" not in txt
        assert "n1" not in txt and "s2" not in txt
    assert "Yang" not in WINDOW_NAME


def test_lead_line_only_for_proposed():
    orig = _all_text(dict(BASE, method="Original: IBVS-MPC", png=False))
    prop = _all_text(dict(BASE, method="Proposed: IBVS-MPC + LOS-rate lead", png=True,
                          qdot=np.radians(-1.8), u_ref=-0.094, w_png=3.6e5))
    assert "u_ref" not in orig
    assert "u_ref = -0.094" in prop and "LOS rate = -1.80 deg/s" in prop
    inside = _all_text(dict(BASE, mode="J2", R=90.0, method="Proposed: IBVS-MPC + LOS-rate lead", png=True, w_png=0.0))
    assert "lead reference off" in inside


def test_gimbal_line_only_when_saturated():
    assert "gimbal" not in _all_text(dict(BASE, method="Original: IBVS-MPC"))
    assert "SATURATED" in _all_text(dict(BASE, method="Original: IBVS-MPC", gimbal_text="gimbal: SATURATED"))
