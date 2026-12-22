"""V8 figures from the 6 real-flight-scale X-Plane runs (2026-12-22)."""
import sys, json, csv, numpy as np
sys.path.insert(0, '/home/user/hsiang_thesis_simulation')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from yang2024.xplane.analyze_turn import load_log, turn_metrics
from yang2024.xplane.run_yang import plot as rplot
from yang2024.xplane.common import Recorder
L = '/home/user/hsiang_thesis_simulation/results/20261222_realflight_formal/logs/'
OUT = '/tmp/claude-0/-home-user-hsiang-thesis-simulation/3b1eaef9-a5d6-5273-83f8-6f7a25fb0335/scratchpad/v8/'
BL, RD = '#1f77b4', '#d62728'
M = json.load(open(OUT + 'metrics.json'))
logs = {n: load_log(L + n + '_log.csv') for n in M}

def tt(n):
    lg = logs[n]; t = lg['t'] - lg['t'][0]; return t - M[n]['t_brake'], lg

# ---------- 1. scenario (replaces image22, 1054x1020) ----------
lg = logs['yang2']; tau, _ = tt('yang2')
k0 = np.searchsorted(tau, 0.0)
jx, jy = lg['jx'] - lg['jx'][k0], lg['jy'] - lg['jy'][k0]
ux, uy = lg['x'][k0] - lg['jx'][k0], lg['y'][k0] - lg['jy'][k0]
fig, ax = plt.subplots(figsize=(5.27, 5.1), dpi=200)
sel = (tau >= 0) & (tau <= 25)
ax.plot(jx[sel], jy[sel], color='#bbbbbb', lw=9, solid_capstyle='butt', zorder=1)
ax.plot(jx[sel], jy[sel], 'k--', lw=2, zorder=2)
pre = tau < 0
kk = np.where(pre)[0]
ax.plot([jx[kk[0]] * 0, 0], [ -470, 0], color='#bbbbbb', lw=9, solid_capstyle='butt', zorder=1)
ax.plot([0, 0], [-470, 0], 'k--', lw=2, zorder=2)
th = np.linspace(0, 2 * np.pi, 200)
ax.plot(100 * np.cos(th), 100 * np.sin(th), '--', color='#2e7d32', lw=1.6)
ax.text(75, -95, 'R_M = 100 m', color='#2e7d32', fontsize=10)
ax.plot(0, 0, 's', ms=11, mfc='#6b8e23', mec='k', zorder=5)
ax.text(-12, 18, 'jeep starts\nturning', ha='right', va='bottom', fontsize=10)
ax.plot(ux, uy, '^', ms=13, mfc=BL, mec='k', zorder=5)
ax.text(ux + 20, uy + 2, 'UAV 20 m/s, H = 120 m', color=BL, fontsize=10, va='center')
ax.annotate('', xy=(-150, 0), xytext=(-150, uy), arrowprops=dict(arrowstyle='<->', lw=1.3))
ax.plot([-160, 0], [0, 0], 'k:', lw=0.7); ax.plot([-160, ux], [uy, uy], 'k:', lw=0.7)
ax.text(-165, uy / 2, f'≈ {abs(uy):.0f} m', rotation=90, ha='right', va='center', fontsize=10)
ax.text(140, 95, '10 m/s, no slowdown\nturn radius ≈ 30 m', fontsize=10)
ax.annotate('', xy=(330, 55), xytext=(230, 55), arrowprops=dict(arrowstyle='->', lw=1.4))
ax.text(ux + 20, uy - 22, '(placed 500 m behind the jeep)', fontsize=9, color='#555555', va='top')
ax.set_xlim(-260, 380); ax.set_ylim(-520, 160); ax.set_aspect('equal')
ax.set_xlabel('East (m)'); ax.set_ylabel('North (m)'); ax.grid(alpha=0.3)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(OUT + 'scenario.png'); plt.close(fig)

# ---------- 2. trajectory comparison (replaces image25, 1040x1120) ----------
fig, ax = plt.subplots(figsize=(5.2, 5.6), dpi=200)
for n, c, lab in (('yang2', BL, 'Original'), ('png2', RD, 'Proposed')):
    tau, lg = tt(n); k0 = np.searchsorted(tau, 0.0)
    ox, oy = lg['jx'][k0], lg['jy'][k0]
    kin = np.where((tau >= 0) & (lg['R_truth'] <= 100))[0][0]
    x, y = lg['x'] - ox, lg['y'] - oy
    ax.plot(x[:k0 + 1], y[:k0 + 1], color=c, lw=2, alpha=0.3)
    ax.plot(x[k0:kin + 1], y[k0:kin + 1], color=c, lw=2.4, label=lab)
    ax.plot(x[k0], y[k0], 'o', color=c, ms=9, zorder=5)
    ks = np.where((tau >= 0) & (np.abs(lg['u_cmd']) > 0.05))[0][0]
    ax.plot(x[ks], y[ks], '*', color=c, ms=17, mec='white', zorder=6)
    if n == 'yang2':
        jx, jy = lg['jx'] - ox, lg['jy'] - oy
        ax.plot(jx[:kin + 1], jy[:kin + 1], 'k', lw=5, label='Jeep', solid_capstyle='round')
        ax.plot(0, 0, 'ko', ms=8, zorder=6)
        ax.text(10, -12, 'jeep starts\nturning', fontsize=10, va='top')
        ax.annotate(f"Original:\nturns right\n{M['yang2']['turn_u005']:.1f} s after\nthe jeep turns", xy=(x[ks] - 6, y[ks] - 5),
                    xytext=(x[ks] - 115, y[ks] - 40), color=c, fontsize=10, ha='right', va='center',
                    arrowprops=dict(arrowstyle='->', color=c, lw=1.2))
        ax.plot(x[kin], y[kin], 'D', color=c, ms=6)
    else:
        ax.annotate(f"Proposed:\nturns right\n{M['png2']['turn_u005']:.1f} s after\nthe jeep turns", xy=(x[ks] + 6, y[ks]),
                    xytext=(x[ks] + 70, y[ks] - 25), color=c, fontsize=10, ha='left', va='center',
                    arrowprops=dict(arrowstyle='->', color=c, lw=1.2))
        ax.plot(x[kin], y[kin], 'D', color=c, ms=6)
ax.text(0.98, 0.02, '◆ = enters R_M = 100 m', transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5, color='#444444')
ax.set_title('Right turn, Original vs Proposed (● = jeep starts turning, ★ = UAV turns)', fontsize=9)
ax.set_xlabel('East (m)'); ax.set_ylabel('North (m)'); ax.set_aspect('equal'); ax.grid(alpha=0.3)
ax.set_xlim(-230, 270); ax.set_ylim(-470, 90)
ax.legend(loc='upper left', fontsize=10)
fig.tight_layout(); fig.savefig(OUT + 'traj.png'); plt.close(fig)

# ---------- 3. distance vs time (replaces image26, 1440x880) ----------
g = np.arange(-5, 25.01, 0.05)
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
ent = {}
for grp, c, lab in (('yang', BL, 'Original'), ('png', RD, 'Proposed')):
    Rs = []
    for i in (1, 2, 3):
        tau, lg = tt(f'{grp}{i}'); ok = np.isfinite(lg['R_truth'])
        Rs.append(np.interp(g, tau[ok], lg['R_truth'][ok], left=np.nan, right=np.nan))
    Rs = np.array(Rs); mR = np.nanmean(Rs, 0)
    ax.fill_between(g, np.nanmin(Rs, 0), np.nanmax(Rs, 0), color=c, alpha=0.18, lw=0)
    ax.plot(g, mR, color=c, lw=2.6, label=lab)
    ent[grp] = float(np.mean([M[f'{grp}{i}']['enter_RM'] for i in (1, 2, 3)]))
ax.axhline(100, color='k', ls='--', lw=1.2); ax.text(-4.7, 106, '100 m (R_M)', fontsize=10)
ax.axvline(0, color='#888888', lw=1.2); ax.text(0.3, 490, 'jeep starts turning', color='#888888', fontsize=10, va='top')
ax.annotate('', xy=(ent['png'], 100), xytext=(ent['yang'], 100), arrowprops=dict(arrowstyle='<->', lw=2))
ax.annotate(f"{ent['yang'] - ent['png']:.1f} s earlier\n(3.3 s at the same turn distance)", xy=((ent['png'] + ent['yang']) / 2, 96),
            xytext=(12, 40), ha='center', va='center', fontsize=10.5, fontweight='bold', arrowprops=dict(arrowstyle='->', lw=1.2))
ax.set_xlim(-5, 25); ax.set_ylim(0, 500)
ax.set_xlabel('Time after the jeep starts turning (s)'); ax.set_ylabel('Distance to the jeep (m)')
ax.set_title('Distance to the turning jeep (average of 3 runs)', fontsize=12)
ax.legend(loc='upper right', fontsize=11); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(OUT + 'dist.png'); plt.close(fig)

# ---------- 4. overview, catch-up phase only (replaces image23 / image24, 1760x880) ----------
params = dict(R_M=100.0, u_max=0.283, H=120.0, V_t=20.0)
for n, fn, title in (('yang2', 'ov_orig.png', 'Original: IBVS-MPC (X-Plane, real-flight scale, YOLO), run 3: until the UAV enters R_M = 100 m'),
                     ('png2', 'ov_prop.png', 'Proposed: IBVS-MPC + LOS-rate lead (X-Plane, real-flight scale, YOLO), run 4: until the UAV enters R_M = 100 m')):
    with open(L + n + '_log.csv', newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    tau, lg = tt(n)
    kin = np.where((tau >= 0) & (lg['R_truth'] <= 100))[0][0]
    rec = Recorder()
    for r in rows[:max(kin - 3, 1)]:
        rec.add(**{k: (float(v) if v not in ('', None) and k != 'mode' else np.nan) for k, v in r.items() if k != 'mode'})
    rplot(rec, params, OUT + fn, title)
print('ok', ent)
