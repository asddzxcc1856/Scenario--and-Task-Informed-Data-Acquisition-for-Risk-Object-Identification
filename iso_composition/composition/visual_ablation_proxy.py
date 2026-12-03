"""Visual weight: which features drive it?  (user 11-29)  No retraining: from the stored per-composition main-effect contributions A_{c,j} of each arm's ridge fit
(out/selv/weights_R1_<arm>.json) -> (1) share of the variance of V_c carried by each feature, (2) leave-one-feature-out / drop-a-group / main-only V_c: rank correlation
with the full V_c and how many windows of the quota move relative to the full visual quota.   -> out/vabl/proxy.json"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr
sys.argv = sys.argv[:1]
import sel_split as SS
from sel2_split import ETA, WMIN, WMAX, wfill
H = os.path.dirname(os.path.abspath(__file__)); O = H + '/out/'; os.makedirs(O + 'vabl', exist_ok=True)
M = ['RAND', 'UNC', 'LOSS', 'GRAD', 'KCG']
F = ['size', 'contrast', 'visible', 'pos_x', 'pos_y', 'dist', 'flow', 'flow_lat', 'traj', 'accel', 'bright', 'visib', 'relvel']
G = {'Geometry (size, dist, pos_x, pos_y)': ['size', 'dist', 'pos_x', 'pos_y'], 'Motion (flow, flow_lat, traj, accel, relvel)': ['flow', 'flow_lat', 'traj', 'accel', 'relvel'],
     'Appearance (contrast, bright, visib)': ['contrast', 'bright', 'visib'], 'Visibility (visible)': ['visible']}
avail = SS.segments().groupby('c').n.sum().to_dict()
def quota(V, comps):
    z = (V - V.mean()) / (V.std() or 1); w = np.clip(np.exp(ETA * z), WMIN, WMAX); w = w / w.mean()
    return wfill({c: avail[c] for c in comps}, SS.B, dict(zip(comps, w)))
res = {}
for me in M:
    d = json.load(open(O + 'selv/weights_R1_%s_iso_s0.json' % me)); comps = sorted(d['comps'])
    A = np.array([[d['comps'][c]['main'][f] for f in F] for c in comps]); I = np.array([d['comps'][c]['inter'] for c in comps]); V = A.sum(1) + I
    q0 = quota(V, comps); r = {}
    r['var_share'] = {f: float(np.var(A[:, j]) / sum(np.var(A[:, k]) for k in range(len(F)))) for j, f in enumerate(F)}
    r['var_share_inter_vs_main'] = float(np.var(I) / (np.var(I) + np.var(A.sum(1))))
    def rep(Vx):
        q = quota(Vx, comps); return dict(rho=float(spearmanr(V, Vx)[0]), moved=float(sum(abs(q[c] - q0[c]) for c in comps) / 2 / SS.B))
    r['drop_feature'] = {f: rep(V - A[:, j]) for j, f in enumerate(F)}
    r['drop_group'] = {g: rep(V - A[:, [F.index(f) for f in fs]].sum(1)) for g, fs in G.items()}
    r['only_group'] = {g: rep(A[:, [F.index(f) for f in fs]].sum(1)) for g, fs in G.items()}
    r['main_only'] = rep(A.sum(1)); r['inter_only'] = rep(I)
    r['vs_equal_moved'] = float(sum(abs(q0[c] - SS.B / 64) for c in comps) / 2 / SS.B)
    res[me] = r
json.dump(res, open(O + 'vabl/proxy.json', 'w'), indent=1)
avg = lambda f: np.mean([f(res[m]) for m in M])
print('1) share of the variance of main-effect part carried by each feature (mean of 5 arms)')
for f in sorted(F, key=lambda f: -avg(lambda r: r['var_share'][f])): print('  %-9s %4.1f%%' % (f, 100 * avg(lambda r: r['var_share'][f])))
print('   interaction part carries %.0f%% of Var(V) on average' % (100 * avg(lambda r: r['var_share_inter_vs_main'])))
print('2) drop one feature: rank corr with full V / quota moved (% of 1600, mean of 5)')
for f in sorted(F, key=lambda f: -avg(lambda r: r['drop_feature'][f]['moved'])): print('  -%-9s rho %.2f  moved %.1f%%' % (f, avg(lambda r: r['drop_feature'][f]['rho']), 100 * avg(lambda r: r['drop_feature'][f]['moved'])))
print('3) groups')
for g in G: print('  drop %-48s rho %.2f moved %.1f%% | only: rho %.2f moved %.1f%%' % (g, avg(lambda r: r['drop_group'][g]['rho']), 100 * avg(lambda r: r['drop_group'][g]['moved']), avg(lambda r: r['only_group'][g]['rho']), 100 * avg(lambda r: r['only_group'][g]['moved'])))
print('  main only: rho %.2f moved %.1f%% | interactions only: rho %.2f moved %.1f%% | full visual quota vs equal moved %.1f%%' % (avg(lambda r: r['main_only']['rho']), 100 * avg(lambda r: r['main_only']['moved']), avg(lambda r: r['inter_only']['rho']), 100 * avg(lambda r: r['inter_only']['moved']), 100 * avg(lambda r: r['vs_equal_moved'])))
