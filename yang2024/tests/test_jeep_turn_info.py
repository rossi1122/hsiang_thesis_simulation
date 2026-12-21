"""run_yang.jeep_turn_info：轉彎時距離、沿路速度、轉彎後進入 R_M 的時間。"""
import math

import numpy as np

from yang2024.xplane.run_yang import jeep_turn_info


def _turning_run(v=10.0, t_turn=10.0, radius=40.0, uav_speed=20.0, R0=500.0):
    """吉普車往北 v m/s，t_turn 秒後以 radius 右轉 90° 再往東；飛機在後方往北 uav_speed（只用來產生 R）。"""
    t = np.arange(0.0, 40.0, 0.02)
    jx, jy = np.zeros_like(t), np.zeros_like(t)
    arc_t = (math.pi / 2) * radius / v
    for i, ti in enumerate(t):
        if ti < t_turn:
            jx[i], jy[i] = 0.0, v * ti
        elif ti < t_turn + arc_t:
            a = v * (ti - t_turn) / radius
            jx[i], jy[i] = radius * (1 - math.cos(a)), v * t_turn + radius * math.sin(a)
        else:
            jx[i], jy[i] = radius + v * (ti - t_turn - arc_t), v * t_turn + radius
    ux, uy = np.zeros_like(t), -R0 + uav_speed * t
    R = np.hypot(jx - ux, jy - uy)
    return t + 1000.0, jx, jy, R


def test_turn_detected_with_distance_and_speed():
    t, jx, jy, R = _turning_run()
    info = jeep_turn_info(t, jx, jy, R, R_M=250.0)   # 測試用飛機只往北飛，最近約 200 m
    assert abs(info["jeep_speed_run"] - 10.0) < 0.2          # 沿路速度，不是起終點直線距離
    assert 10.0 <= info["jeep_turn_t_s"] <= 11.0              # 方向差 > 5° 時才算開始轉彎
    i = np.searchsorted(t - t[0], info["jeep_turn_t_s"])
    assert abs(info["jeep_turn_R_m"] - R[i]) < 5.0
    assert np.isfinite(info["turn_to_RM_s"]) and info["turn_to_RM_s"] > 0


def test_straight_run_has_no_turn():
    t = np.arange(0.0, 20.0, 0.02)
    info = jeep_turn_info(t, np.zeros_like(t), 10.0 * t, 300.0 - 10.0 * t, R_M=100.0)
    assert abs(info["jeep_speed_run"] - 10.0) < 0.1
    assert math.isnan(info["jeep_turn_R_m"]) and math.isnan(info["turn_to_RM_s"])
