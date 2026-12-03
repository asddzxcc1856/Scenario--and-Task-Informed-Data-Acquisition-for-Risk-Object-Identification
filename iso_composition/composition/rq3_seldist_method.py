"""Round-2 selected-data distribution per method, same layout as comp_dist.py (round 1): Equal SCC vs Failure-guided vs Visual-guided SCC.
Seed 0.  Shares = % of the 1,600 selected risk windows.  -> static/rq3/seldist_comp.png, seldist_attr_method.png"""
import json, os
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); O = H + '/out/'
FIG = '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/eval_framework/static/rq3/'
M = ['RAND', 'UNC', 'LOSS', 'GRAD', 'KCG']
av = json.load(open(O + 'cc/split.json'))['avail']; comps = sorted(av, key=lambda c: -av[c])
F = {'Equal': 'split_R2NE_%s_iso_s0.json', 'Failure': 'split_R2N_%s_iso_s0.json', 'Visual': 'split_R2NV_%s_iso_s0.json'}
COL = {'Equal': '#1C6FC4', 'Failure': '#D9480F', 'Visual': '#0F8B6D'}
LAB = {'Equal': 'Equal-weight SCC', 'Failure': 'Failure-guided SCC', 'Visual': 'Visual-guided SCC'}
S = {(a, m): np.array([100 * json.load(open(O + 'sel2/' + F[a] % m))['alloc'].get(c, 0) / 1600 for c in comps]) for a in F for m in M}
pool = np.array([av[c] for c in comps], float); pool = 100 * pool / pool.sum()
f, ax = plt.subplots(len(M), 1, figsize=(22, 3.3 * len(M)), sharex=True)
x = np.arange(64)
for A, m in zip(ax, M):
    for j, a in enumerate(F):
        A.bar(x + (j - 1) * .27, S[(a, m)], .27, color=COL[a], label=LAB[a])
    A.step(np.r_[x - .5, 63.5], np.r_[pool, pool[-1]], where='post', color='#101828', lw=1.2, label='Training pool share')
    A.axhline(100 / 64, color='#98A2B3', ls='--', lw=1, label='Uniform 1.56%')
    A.set_ylabel('% of selected windows'); A.set_title(m, loc='left', fontweight='bold', fontsize=10); A.grid(axis='y', alpha=.3)
ax[0].legend(ncol=5, fontsize=9, loc='upper right')
ax[-1].set_xticks(x); ax[-1].set_xticklabels([c.replace('|', ' | ') for c in comps], rotation=90, fontsize=6)
f.suptitle('Round 2: share of the 1,600 selected risk windows in each of the 64 training compositions (sorted by pool share; seed 0)', fontsize=11)
f.text(.5, .003, 'How to read: bars at the same composition compare the three weighting strategies. Equal SCC gives every composition about 1.56%; guided SCC moves windows toward compositions with a higher weight.', ha='center', fontsize=9)
f.tight_layout(rect=(0, .015, 1, .97)); f.savefig(FIG + 'seldist_comp.png', dpi=80); plt.close(f)
DIMS = [('Object category', 0), ('Object behaviour', 1), ('Junction type', 2)]
def attr(v, d):
    r = {}
    for c, p in zip(comps, v): r[c.split('|')[d]] = r.get(c.split('|')[d], 0) + p
    return r
vals = [sorted({c.split('|')[d] for c in comps}, key=lambda v: -attr(pool, d)[v]) for _, d in DIMS]
f, ax = plt.subplots(len(M), 3, figsize=(18, 3.4 * len(M)), gridspec_kw=dict(width_ratios=[len(v) for v in vals]), squeeze=False)
for i, m in enumerate(M):
    for k, (name, d) in enumerate(DIMS):
        A = ax[i, k]; v = vals[k]; w = .2; xs = np.arange(len(v)); P = attr(pool, d)
        A.bar(xs - 1.5 * w, [P[u] for u in v], w, color='#101828', label='Training pool')
        for j, a in enumerate(F):
            r = attr(S[(a, m)], d); A.bar(xs + (j - .5) * w, [r[u] for u in v], w, color=COL[a], label=LAB[a])
        A.set_xticks(xs); A.set_xticklabels(v, rotation=40, ha='right', fontsize=8); A.set_ylim(0, 65); A.grid(axis='y', alpha=.3)
        A.set_title(m + ' | ' + name, fontsize=9)
        if k == 0: A.set_ylabel('% of windows')
ax[0, 0].legend(fontsize=8)
f.suptitle('Round 2: selected data by scenario attribute for each method (seed 0)', fontsize=11)
f.text(.5, .003, 'How to read: for each attribute value the bars show the pool share and the share of the 1,600 selected windows under equal, failure-guided and visual-guided SCC.', ha='center', fontsize=9)
f.tight_layout(rect=(0, .015, 1, .97)); f.savefig(FIG + 'seldist_attr_method.png', dpi=80); plt.close(f)
# per-method numbers: top-5 share, compositions with >= 2x / <= 0.5x equal windows
for m in M:
    print(m, {a: 'top5 %.0f%%, max %.1f%%, min %.1f%%' % (np.sort(S[(a, m)])[::-1][:5].sum(), S[(a, m)].max(), S[(a, m)].min()) for a in F})
