"""Retrained visual-feature ablation (SEL2NVA<tag>_<M>_iso_s0) next to equal SCC and the full visual weight; -> static/vabl/{table.json, vabl_bars.png}.  Rerun by stage_scatter_all.sh."""
import json, os, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); O = H + '/out/'
ST = '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/eval_framework/static/vabl/'
m = json.load(open(O + 'sel/metrics.json')); m.update(json.load(open(O + 'sel2/metrics.json')))
HO = set(json.load(open(O + 'sel/status.json'))['held_out']); M = ['RAND', 'UNC', 'LOSS', 'GRAD', 'KCG']
ARMS = [('R1', 'R1 +SCC (start)', 'SEL_%s_iso_s0', '#1C6FC4'), ('eq', 'R2 equal SCC', 'SEL2NE_%s_iso_s0', '#7B61FF'), ('full', 'R2 visual, all features', 'SEL2NV_%s_iso_s0', '#0F8B6D'),
        ('dGeo', 'drop Geometry (size, dist, pos_x, pos_y)', 'SEL2NVAdGeo_%s_iso_s0', '#D9480F'), ('dMot', 'drop Motion (flow, flow_lat, traj, accel, relvel)', 'SEL2NVAdMot_%s_iso_s0', '#E8A33D'),
        ('dApp', 'drop Appearance + Visibility (contrast, bright, visib, visible)', 'SEL2NVAdApp_%s_iso_s0', '#98A2B3'), ('noInt', 'main effects only (no interactions)', 'SEL2NVAnoInt_%s_iso_s0', '#475467')]
def sc(k, sub):
    r = m.get(k)
    if r is None: return None
    pc = pd.Series(r['per_comp']); pc = pc[[(c in HO) == (sub == 'ho') for c in pc.index]] if sub in ('ho', 'seen') else pc
    return float(pc.mean())
rows = []
for me in M:
    for key, lab, pat, col in ARMS:
        rows.append(dict(method=me, arm=key, ho=sc(pat % me, 'ho'), seen=sc(pat % me, 'seen'), all=sc(pat % me, 'all')))
D = pd.DataFrame(rows)
f, ax = plt.subplots(1, 3, figsize=(21, 5), sharey=True)
w = .8 / len(ARMS)
for A, (sub, name) in zip(ax, (('ho', 'Held-out (28)'), ('seen', 'Seen (22)'), ('all', 'All 50 test compositions'))):
    for j, (key, lab, pat, col) in enumerate(ARMS):
        v = [D[(D.method == me) & (D.arm == key)][sub].iloc[0] for me in M]; v = [np.nan if x is None else x for x in v]
        A.bar(np.arange(5) + (j - 3) * w, v, w, color=col, label=lab, edgecolor='k', linewidth=.3)
    A.set_xticks(range(5)); A.set_xticklabels(['Random', 'Uncertainty', 'Loss', 'Gradient', 'K-center']); A.set_title(name, fontweight='bold'); A.set_ylim(.3, .52); A.grid(axis='y', alpha=.3)
ax[0].set_ylabel('macro Risk-IoU'); ax[0].legend(fontsize=7, loc='upper left'); f.suptitle('Visual-feature ablation (round 2, seed 0): dropping a feature group and refitting the weight, then retraining', fontsize=11)
f.tight_layout(rect=[0, 0, 1, .95]); f.savefig(ST + 'vabl_bars.png', dpi=85); plt.close(f)
avg = {k: {s: (float(np.nanmean([x for x in D[D.arm == k][s] if x is not None])) if D[D.arm == k][s].notna().any() else None) for s in ('ho', 'seen', 'all')} for k, *_ in ARMS}
n = {k: int(D[D.arm == k]['all'].notna().sum()) for k, *_ in ARMS}
json.dump(dict(updated=time.strftime('%F %T'), arms=[dict(key=k, label=l) for k, l, *_ in ARMS], rows=D.where(D.notna(), None).to_dict('records'), mean=avg, n=n), open(ST + 'table.json', 'w'), indent=1)
print(n, {k: {s: (round(x, 3) if x else None) for s, x in v.items()} for k, v in avg.items()})
