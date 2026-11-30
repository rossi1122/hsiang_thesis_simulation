"""改進 2（Yan et al. 2025, IEEE TIE, Eq. 6、9）：比例導引 PNG 當 MPC 的參考命令。

    u_ref = K · q̇_z            （q̇_z：水平視線角速率，改進 1 的 DKF 估測；不做目標定位）
    MPC 成本 += w_eff · Σ (u_psi(i|k) − u_ref)²

- u_ref 限制在 ±u_max（飛機轉不了更快）。
- 目標接近正下方時，水平方位角變化很快（X-Plane 基準：最近點前約 16 °/s → K·q̇ 到 0.85 rad/s），PNG 不再有意義，
  所以依「視線俯角」（由影像與姿態算出，不需距離）把權重從 1 線性降到 0：|俯角| ≤ el_full 全權重、≥ el_zero 權重 0。
- 只在指定的 MPC 模式使用（預設 Jg、J2：追近與重新抓回；J1 盤旋時視線本來就會一直轉，PNG 會叫飛機一直加速轉彎）。
"""
import math

import numpy as np


class PNGReference:
    def __init__(self, K=3.0, weight=0.0, u_max=0.3125, el_full_deg=50.0, el_zero_deg=70.0,
                 modes=("Jg", "J2"), orbit_modes=(), orbit_rate=0.0):
        self.K, self.weight, self.u_max = float(K), float(weight), float(u_max)
        self.el_full, self.el_zero = math.radians(el_full_deg), math.radians(el_zero_deg)
        self.modes = tuple(modes)
        # 盤旋式參考（追蹤不是攔截）：在 orbit_modes 中把視線角速率導向「以 R_d 盤旋時的角速率」q̇_d = orbit_rate，
        # 而不是 0（0 = 攔截、會一路飛到目標正上方）。u_ref = q̇_d + K·(q̇ − q̇_d)；q̇_d = 0 時就是 Yan 的 PNG。
        self.orbit_modes = tuple(orbit_modes)
        self.orbit_rate = float(orbit_rate)

    @classmethod
    def from_config(cls, cfg, u_max):
        cfg = dict(cfg or {})
        cfg.pop("enabled", None)
        return cls(u_max=u_max, **cfg)

    def fade(self, el):
        """el：視線仰角（往下為負，rad）。回傳 0–1 的權重係數。"""
        d = abs(float(el))
        if not np.isfinite(d):
            return 0.0
        if d <= self.el_full:
            return 1.0
        if d >= self.el_zero:
            return 0.0
        return (self.el_zero - d) / (self.el_zero - self.el_full)

    def __call__(self, qdot, el, mode):
        """回傳 (u_ref, w_eff)。q̇ 或俯角無效、或模式不在清單 → (0, 0)，等於 Yang 原版。"""
        if mode not in self.modes or not np.isfinite(qdot):
            return 0.0, 0.0
        qd_des = self.orbit_rate if mode in self.orbit_modes else 0.0
        u_ref = float(np.clip(qd_des + self.K * (qdot - qd_des), -self.u_max, self.u_max))
        return u_ref, self.weight * self.fade(el)
