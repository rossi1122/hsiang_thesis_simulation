"""V9 情境圖：最終要追蹤的目標運動（M1–M6）與飛機的任務（從 300–500 m 追近，進入 R_M 後保持）。"""
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon

OUT = __import__('os').path.dirname(__import__('os').path.abspath(__file__)) + '/'
BL, GR, GY, RD = '#1f77b4', '#2e7d32', '#9e9e9e', '#d62728'
CAR = '#333333'


def arc(cx, cy, r, a0, a1, n=40):
    a = np.radians(np.linspace(a0, a1, n)); return cx + r * np.cos(a), cy + r * np.sin(a)


def path_turn(L1=150, R=20, L2=150, right=True):
    x = [0, 0]; y = [0, L1]
    if right:
        ax_, ay_ = arc(R, L1, R, 180, 90)
    else:
        ax_, ay_ = arc(-R, L1, R, 0, 90)
    x += list(ax_); y += list(ay_)
    x += [x[-1] + (L2 if right else -L2)]; y += [y[-1]]
    return np.array(x), np.array(y)


def path_curve(L1=120, R=70, L2=70):
    ax_, ay_ = arc(R, L1, R, 180, 90)
    return np.r_[0, 0, ax_, ax_[-1] + L2], np.r_[0, L1, ay_, ay_[-1]]


def path_s(L=320, A=40, P=160):
    y = np.linspace(0, L, 200); return A * np.sin(2 * np.pi * y / P), y


def path_random():
    P = np.array([(0, 0), (0, 70), (60, 110), (110, 130), (110, 190), (40, 215), (-60, 230), (-90, 280), (-40, 315)], float)
    for _ in range(4):      # Chaikin smoothing
        Q = [P[0]]
        for a_, b_ in zip(P[:-1], P[1:]):
            Q += [0.75 * a_ + 0.25 * b_, 0.25 * a_ + 0.75 * b_]
        Q.append(P[-1]); P = np.array(Q)
    return P[:, 0], P[:, 1]


def draw_car_path(ax, x, y, c=CAR, lw=2.2, arrow=True, alpha=1.0, ls='-'):
    ax.plot(x, y, color=c, lw=lw, alpha=alpha, ls=ls, solid_capstyle='round')
    if arrow:
        ax.annotate('', xy=(x[-1], y[-1]), xytext=(x[-3], y[-3]),
                    arrowprops=dict(arrowstyle='-|>', color=c, lw=lw, alpha=alpha, mutation_scale=12))


def uav(ax, x, y, s=26, c=BL, heading=90):
    th = np.radians(heading)
    pts = np.array([[1.0, 0], [-0.7, 0.55], [-0.4, 0], [-0.7, -0.55]]) * s
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    ax.add_patch(Polygon(pts @ R.T + [x, y], closed=True, fc=c, ec='k', lw=0.8, zorder=6))


fig = plt.figure(figsize=(6.3, 3.6), dpi=220)
# ---------- 左：任務概念 ----------
ax = fig.add_axes([0.0, 0.0, 0.40, 1.0])
ax.set_aspect('equal'); ax.axis('off')
ax.set_xlim(-200, 200); ax.set_ylim(-575, 370)
for (px, py) in (path_turn(150, 20, 150, True), path_turn(100, 20, 150, False), path_s(300, 35, 150), path_curve(60, 70)):
    draw_car_path(ax, px, py, c='#8d6e63', lw=1.5, alpha=0.55)
ax.text(-198, 355, 'vehicle path unknown (M1–M6)', fontsize=6.8, color='#6d4c41', va='top')
ax.add_patch(Circle((0, 0), 100, fill=False, ls='--', ec=GR, lw=1.4, zorder=3))
ax.text(-198, -150, 'R$_M$ = 100 m', color=GR, fontsize=7)
ax.plot(0, 0, 's', ms=8, mfc='#6b8e23', mec='k', zorder=7)
ax.text(-16, 14, 'vehicle', ha='right', va='bottom', fontsize=7)
ax.text(16, -140, '② keep within R$_M$:\nfollow (moving)\ncircle (slow, stopped)', color=GR, fontsize=6.8, va='top')
uav(ax, 0, -455)
ax.annotate('', xy=(0, -112), xytext=(0, -420), arrowprops=dict(arrowstyle='-|>', color=BL, lw=2.0, mutation_scale=13))
ax.text(14, -330, '① catch up\nfrom 300–500 m', color=BL, fontsize=7, va='center')
ax.text(-198, -500, 'UAV 20 m/s, H = 120 m,\nbank ≤ 30°, gimbal camera', color=BL, fontsize=6.8, va='top')
# ---------- 右：目標運動類型 M1–M6 ----------
items = [
    ('M1 Straight', '5–15 m/s', lambda a: draw_car_path(a, np.array([0, 0, 0]), np.array([0, 150, 300]))),
    ('M2 Speed change', '15 ↔ 5 m/s, stop', None),
    ('M3 Intersection turn', 'slow down, R ≈ 10–20 m', lambda a: (draw_car_path(a, *path_turn(170, 18, 130, True)),
                                                                 draw_car_path(a, *path_turn(170, 18, 130, False), alpha=0.35))),
    ('M4 Curve', 'no slowdown, R ≥ 30 m', lambda a: draw_car_path(a, *path_curve(140, 75))),
    ('M5 S-curve', '±45°, period ≈ 30 s', lambda a: draw_car_path(a, *path_s(300, 45, 150))),
    ('M6 Arbitrary', 'random mix of M1–M5', lambda a: draw_car_path(a, *path_random())),
]
refs = ['[7] [9]', '[5] [11]', '[9] [11]', 'initial result', '[5] [8]', '[9]']
W, Hh = 0.192, 0.455
for k, ((name, spec, fn), ref) in enumerate(zip(items, refs)):
    col, row = k % 3, k // 3
    a = fig.add_axes([0.41 + col * (W + 0.005), 0.505 - row * 0.50, W, Hh])
    a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
    for s_ in a.spines.values(): s_.set_color('#bbbbbb')
    a.set_xlim(-170, 170); a.set_ylim(-75, 340)
    if fn is None:      # M2：點距表示速度（密 = 慢、疏 = 快），方塊 = 停車
        ys = np.r_[np.arange(0, 120, 30), np.arange(120, 190, 12), [190], np.arange(205, 320, 30)]
        a.plot([0, 0], [0, 320], color=CAR, lw=1.0, alpha=0.4)
        a.plot(np.zeros_like(ys), ys, 'o', ms=3.2, color=CAR)
        a.plot(0, 190, 's', ms=7, mfc='white', mec=RD, mew=1.5)
        a.text(14, 190, 'stop', color=RD, fontsize=6.5, va='center')
        a.text(14, 60, 'fast', fontsize=6, color='#555555', va='center')
        a.text(14, 150, 'slow', fontsize=6, color='#555555', va='center')
        a.annotate('', xy=(0, 325), xytext=(0, 300), arrowprops=dict(arrowstyle='-|>', color=CAR, lw=1.6, mutation_scale=10))
    else:
        fn(a)
    a.set_title(name, fontsize=7.6, pad=2, loc='left')
    a.text(0.03, 0.03, spec, transform=a.transAxes, fontsize=6.3, color='#444444', va='bottom')
    a.text(0.97, 0.97, ref, transform=a.transAxes, fontsize=6, color='#777777', va='top', ha='right')
fig.savefig(OUT + '20261225_final_scenario.png', facecolor='white')
print('ok')
