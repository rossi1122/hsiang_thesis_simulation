import sys, json, numpy as np
sys.path.insert(0, '/home/user/hsiang_thesis_simulation')
from yang2024.xplane.analyze_turn import load_log, turn_metrics
L = '/home/user/hsiang_thesis_simulation/results/20261222_realflight_formal/logs/'
out = {}
for n in ['yang1', 'yang2', 'yang3', 'png1', 'png2', 'png3']:
    log = load_log(L + n + '_log.csv')
    m, _ = turn_metrics(log, band=(60, 100), post_max=25)
    t = log['t'] - log['t'][0]; tb = m['t_brake']
    R = log['R_truth']; u = log['u_cmd']; roll = log['roll']
    a = t >= tb
    k_in = np.where(a & (R <= 100))[0][0]
    k_u = np.where(a & (np.abs(u) > 0.05))[0][0]
    k_b = np.where(a & (np.abs(roll) > 5))[0][0]
    out[n] = dict(t_brake=float(tb), R_turn=float(np.interp(tb, t, R)), enter_RM=float(t[k_in] - tb),
                  turn_u005=float(t[k_u] - tb), turn_bank5=float(t[k_b] - tb), closed20=float(m['closed_20s']),
                  R20=float(np.interp(tb + 20, t, R)), R15=float(np.interp(tb + 15, t, R)))
for n, v in out.items(): print(n, {k: round(x, 1) for k, x in v.items()})
json.dump(out, open('/tmp/claude-0/-home-user-hsiang-thesis-simulation/3b1eaef9-a5d6-5273-83f8-6f7a25fb0335/scratchpad/v8/metrics.json', 'w'), indent=1)
for g in ('yang', 'png'):
    vals = [out[f'{g}{i}'] for i in (1, 2, 3)]
    print(g, {k: f"{np.mean([v[k] for v in vals]):.1f}±{np.std([v[k] for v in vals]):.1f}" for k in vals[0]})
