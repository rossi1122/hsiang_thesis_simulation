"""改進 1（Yan et al. 2025, IEEE TIE）：影像視線角 + DKF → 視線角速率 q̇_z。不做目標定位。

1. 視線角（Yan Eq. 5、7）：像素 + 雲台/相機姿態 + 飛機航向 → 世界座標的視線方向 → 水平方位角 q_z。
   只用方向，不需要距離。
2. DKF：狀態 [q, q̇]（等角速率模型）。YOLO 結果晚約 45 ms 才到：
   用「拍攝時間」更新濾波器，需要時再從拍攝時間推算到現在（延遲補償）；漏框時照模型繼續推算。

2026-11-26 用 3 次路口右轉基準 log 離線調參（docs/reproduction_log.md）：
sigma_meas = 0.3°、q_acc = 0.08 rad/s² → 減速到最近點這段 q̇ 誤差 0.5–0.8 °/s，偵測延遲 0.2–0.4 s。
"""
import math

import numpy as np

from . import geometry as geo


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def los_world(ray_level, psi):
    """水平航向座標 H 的射線 → 世界座標視線（只轉航向）。"""
    return geo.rot_z(psi) @ np.asarray(ray_level, float)


def los_azimuth_from_pixel(u1, v1, C_level, psi, f):
    """像素 (u1, v1)（相對主點）+ 相機姿態（H 座標的相機列）+ 航向 → (方位角 q_z, 仰角)，rad。"""
    return geo.los_angles(los_world(geo.ray_level_from_pixel(u1, v1, C_level, f), psi))


def los_azimuth_from_ideal(u2, v2, psi, f, alpha):
    """Ideal State (u2, v2) + 航向 → (方位角, 仰角)。離線分析舊 log 用（log 有 u2、v2）。"""
    return geo.los_angles(los_world(geo.ideal_ray_level(u2, v2, f, alpha), psi))


class LOSRateDKF:
    """視線方位角的延遲卡爾曼濾波（等角速率模型）。角度單位 rad、時間單位 s。"""

    def __init__(self, sigma_meas_deg=0.3, q_acc=0.08, sigma_rate0_dps=5.0):
        self.R = math.radians(sigma_meas_deg) ** 2
        self.q_acc = float(q_acc)
        self.P0_rate = math.radians(sigma_rate0_dps) ** 2
        self.x = None          # [q（不 wrap，連續）, q̇]
        self.P = None
        self.t = None          # 狀態對應的時間（最後一筆量測的拍攝時間）
        self.n_updates = 0

    @classmethod
    def from_config(cls, cfg):
        cfg = dict(cfg or {})
        for k in ("enabled", "min_updates"):      # 不是濾波器參數
            cfg.pop(k, None)
        return cls(**cfg)

    @property
    def ready(self):
        return self.x is not None

    def _propagate(self, x, P, dt):
        F = np.array([[1.0, dt], [0.0, 1.0]])
        q = self.q_acc ** 2
        Q = q * np.array([[dt ** 4 / 4.0, dt ** 3 / 2.0], [dt ** 3 / 2.0, dt ** 2]])
        return F @ x, F @ P @ F.T + Q

    def update(self, q_meas, t_meas):
        """加入一筆量測（q_meas：方位角 rad，t_meas：拍攝時間）。比目前狀態舊或同一張的量測忽略。回傳是否採用。"""
        if not (np.isfinite(q_meas) and np.isfinite(t_meas)):
            return False
        if self.x is None:
            self.x = np.array([float(q_meas), 0.0])
            self.P = np.diag([self.R, self.P0_rate])
            self.t = float(t_meas)
            self.n_updates = 1
            return True
        dt = float(t_meas) - self.t
        if dt <= 1e-6:
            return False
        x, P = self._propagate(self.x, self.P, dt)
        y = wrap(float(q_meas) - wrap(x[0]))     # 方位角跨 ±180° 也正確
        S = P[0, 0] + self.R
        K = P[:, 0] / S
        self.x = x + K * y
        self.P = P - np.outer(K, P[0, :])
        self.t = float(t_meas)
        self.n_updates += 1
        return True

    def predict(self, t_now):
        """推算到 t_now（延遲補償；漏框時也用這個）。回傳 (q 已 wrap, q̇)；尚未初始化回傳 (nan, nan)。"""
        if self.x is None:
            return float("nan"), float("nan")
        dt = max(0.0, float(t_now) - self.t)
        return wrap(self.x[0] + self.x[1] * dt), float(self.x[1])

    def rate_std(self):
        return float(math.sqrt(self.P[1, 1])) if self.P is not None else float("nan")
