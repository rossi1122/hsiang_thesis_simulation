"""攻角問題回覆的圖：(1) X-Plane stall_check 的攻角 vs 空速；(2) 正式實驗中的俯仰、坡度與估計攻角。"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

import os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
U = REPO + '/results/20261221_realflight_aircraft/'
L = REPO + '/results/20261222_realflight_formal/logs/'
OUT = REPO + '/docs/figures/20261225_'
BL, GR, BR, RD, GY = '#1f77b4', '#2e7d32', '#8d6e63', '#d62728', '#9e9e9e'


def curves(f):
    d = pd.read_csv(U + f); d['t'] = d.t - d.t.iloc[0]
    out = {}
    for b, g in d.groupby('bank_target'):
        g = g[g.t - g.t.iloc[0] > 2].reset_index(drop=True)
        i0 = int(g.airspeed.idxmax()); i1 = int(g.airspeed.idxmin())      # 連續的減速段：最高速 → 最低速
        g = g.iloc[i0:i1 + 1]
        bins = np.arange(np.floor(g.airspeed.min() * 4) / 4, g.airspeed.max() + 0.25, 0.25)   # 每 0.25 m/s 取平均：單值曲線
        idx = np.digitize(g.airspeed.values, bins)
        v = np.array([g.airspeed.values[idx == k].mean() for k in np.unique(idx)])
        a = np.array([g.alpha.values[idx == k].mean() for k in np.unique(idx)])
        o = np.argsort(v); out[b] = (v[o], a[o], g)
    return out


light = curves('stall_check_fuel1kg_log.csv')      # 每邊油 1 kg：26.7 kg，坡度 0／30°
full = curves('stall_check_fullfuel_log.csv')       # 滿油：35.7 kg，坡度 0／30／45°

# ---------- 圖 1：攻角 vs 空速 ----------
fig = plt.figure(figsize=(6.2, 3.9), dpi=220); ax = fig.add_axes([0.10, 0.13, 0.58, 0.83])
for b, ls in ((0, '-'), (30, '-')):
    v, a, _ = light[b]
    ax.plot(v, a, ls, color=BL if b == 0 else GR, lw=2.4, label=f'26.7 kg (used), bank {b:.0f}°')
for b, c in ((0, BL), (30, GR), (45, BR)):
    v, a, _ = full[b]
    ax.plot(v, a, '--', color=c, lw=1.5, alpha=0.75, label=f'35.7 kg (full fuel), bank {b:.0f}°')
ax.axhline(16, color=RD, ls=':', lw=1.6)
ax.text(30.3, 16.3, 'stall ≈ 16°', color=RD, fontsize=8.5, ha='left', va='bottom')
ax.axvspan(19.6, 20.6, color='#fff3e0', zorder=0)
ax.text(20.1, 17.6, 'experiments\n20 m/s', ha='center', va='bottom', fontsize=8.5, color='#e65100')
for b, val, c in ((0, 5.9, BL), (30, 7.4, GR)):
    ax.plot(20.5, val, 'o', color=c, ms=7, mec='k', zorder=5)
    ax.annotate(f'{val}°', xy=(20.5, val), xytext=(21.4, val - 2.2 if b == 0 else val + 1.4), fontsize=9.5, color=c,
                fontweight='bold', arrowprops=dict(arrowstyle='-', color=c, lw=1))
ax.set_xlim(30.5, 19.0); ax.set_ylim(0, 19.5)
ax.set_xlabel('Airspeed (m/s)  ← slowing down'); ax.set_ylabel('Angle of attack (°)')
ax.grid(alpha=0.3)
fig.legend(*ax.get_legend_handles_labels(), loc='center left', bbox_to_anchor=(0.69, 0.55), fontsize=7.6, frameon=False)
fig.savefig(OUT + 'aoa_vs_speed.png', facecolor='white'); plt.close(fig)

# ---------- 圖 2：正式實驗中的姿態（原版第 3 次、本研究第 4 次） ----------
fig, axs = plt.subplots(2, 1, figsize=(6.2, 3.9), dpi=220, sharex=True)
for n, c, lab in (('yang2', BL, 'Original (run 3)'), ('png2', RD, 'Proposed (run 4)')):
    e = pd.read_csv(L + n + '_log.csv'); t = (e.t - e.t.iloc[0]).values
    th, ph = np.radians(e.pitch.values), np.radians(e.roll.values)
    a_est = np.degrees(np.arcsin(np.clip(np.sin(th) / np.cos(ph), -1, 1)))
    k = np.argmax(e.R_truth.values <= 100)
    axs[0].plot(t, np.abs(e.roll.values), color=c, lw=1.5, label=lab)
    axs[1].plot(t, a_est, color=c, lw=1.5, label=lab)
    for a_ in axs:
        a_.axvline(t[k], color=c, ls=':', lw=1)
axs[0].set_ylabel('|Bank| (°)'); axs[0].set_ylim(0, 38); axs[0].axhline(30, color=GY, ls='--', lw=1)
axs[0].text(12, 31, 'bank limit 30°', fontsize=8, color='#616161')
fig.legend(*axs[0].get_legend_handles_labels(), loc='upper center', ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.0))
axs[1].set_ylabel('Est. AoA (°)'); axs[1].set_ylim(0, 18); axs[1].axhline(16, color=RD, ls=':', lw=1.4)
axs[1].text(0.5, 16.3, 'stall ≈ 16°', fontsize=8, color=RD, va='bottom')
axs[1].text(0.5, 9.0, 'catch-up: ≤ 5.9°;  with 30° turns after R$_M$: ≤ 7.6°', fontsize=8.5, color='#333333')
axs[1].set_xlabel('Time (s)   (dotted line: UAV enters R$_M$ = 100 m)')
for a_ in axs: a_.grid(alpha=0.3)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT + 'attitude_runs.png', facecolor='white'); plt.close(fig)
print('ok')
