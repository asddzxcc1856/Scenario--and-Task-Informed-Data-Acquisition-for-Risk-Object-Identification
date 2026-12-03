"""Round-2 selected-data distribution of the three weighting strategies (seed 0, 5 methods): Equal (SEL2NE) vs Failure (SEL2N) vs Visual (SEL2NV).
Per composition: windows allocated (alloc), weight W, quota.  -> out/rq3/seldist.json, static/rq3/seldist_attr.png, seldist_move.png"""
import json, os
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); O = H + '/out/'
FIG = '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/eval_framework/static/rq3/'
M = ['RAND', 'UNC', 'LOSS', 'GRAD', 'KCG']
av = json.load(open(O + 'cc/split.json'))['avail']; comps = sorted(av, key=lambda c: -av[c])
F = {'Equal': 'split_R2NE_%s_iso_s0.json', 'Failure': 'split_R2N_%s_iso_s0.json', 'Visual': 'split_R2NV_%s_iso_s0.json'}
D = {a: {m: json.load(open(O + 'sel2/' + F[a] % m)) for m in M} for a in F}
def vec(d, k): return np.array([d[k].get(c, 0) for c in comps], float)
A = {a: np.array([vec(D[a][m], 'alloc') for m in M]) for a in F}      # (5, 64) windows
W = {a: np.array([vec(D[a][m], 'W') for m in M]) for a in F}
pool = np.array([av[c] for c in comps], float)
def wins(d):
    s = set()
    for v, n, st in d['clips']:
        for i in range(st, st + n): s.add((v, i))
    return s
out = {}
for g in ('Failure', 'Visual'):
    d = A[g] - A['Equal']
    moved = np.array([np.clip(x, 0, None).sum() for x in d])
    ov = [len(wins(D[g][m]) & wins(D['Equal'][m])) / 1600 for m in M]
    out[g] = dict(moved_per_method=dict(zip(M, moved.tolist())), moved_mean=float(moved.mean()), same_windows=dict(zip(M, ov)),
                  comps_changed=float(np.mean([(np.abs(x) >= 1).sum() for x in d])),
                  corr_pool=float(np.corrcoef(d.mean(0), pool)[0, 1]),
                  Wrange=[float(W[g].min()), float(W[g].max())], Wsd=float(W[g].std(1).mean()))
    print('\n==', g, 'vs Equal: windows moved per method', np.round(moved).astype(int).tolist(), 'mean %.0f of 1600 (%.1f%%)' % (moved.mean(), moved.mean() / 16),
          '| compositions changed by >=1 window %.1f' % out[g]['comps_changed'], '| share of identical windows', np.round(ov, 2).tolist(),
          '| corr(change, pool size) %.2f' % out[g]['corr_pool'], '| W range %.2f-%.2f, sd %.2f' % (W[g].min(), W[g].max(), out[g]['Wsd']))
    mean_d = d.mean(0)
    o = np.argsort(mean_d)
    out[g]['gain'] = [(comps[i], float(mean_d[i])) for i in o[::-1][:6]]; out[g]['loss'] = [(comps[i], float(mean_d[i])) for i in o[:6]]
    print(' top gains :', [(c, round(v, 1)) for c, v in out[g]['gain']]); print(' top losses:', [(c, round(v, 1)) for c, v in out[g]['loss']])
cw = {g: W[g].mean(0) for g in F}
out['corrW_failure_visual'] = float(np.corrcoef(cw['Failure'], cw['Visual'])[0, 1])
print('\ncorr of composition weights (mean of 5 methods) failure vs visual: %.2f' % out['corrW_failure_visual'])
print('corr of failure weight across methods (pairwise mean): %.2f' % np.mean([np.corrcoef(W['Failure'][i], W['Failure'][j])[0, 1] for i in range(5) for j in range(i + 1, 5)]))
print('corr of visual weight across methods (pairwise mean): %.2f' % np.mean([np.corrcoef(W['Visual'][i], W['Visual'][j])[0, 1] for i in range(5) for j in range(i + 1, 5)]))
# attribute-level
DIMS = [('Object category', 0), ('Object behaviour', 1), ('Junction type', 2)]
def attr(v, d):
    r = {}
    for c, x in zip(comps, v): r[c.split('|')[d]] = r.get(c.split('|')[d], 0) + x
    return r
f, ax = plt.subplots(1, 3, figsize=(18, 5.2), gridspec_kw=dict(width_ratios=[7, 6, 5]))
tab = {}
for k, (name, d) in enumerate(DIMS):
    vals = sorted({c.split('|')[d] for c in comps}, key=lambda v: -attr(pool, d)[v]); xs = np.arange(len(vals)); w = .27
    P = attr(100 * pool / pool.sum(), d)
    ax[k].bar(xs - w, [P[v] for v in vals], w, color='#101828', label='Training pool')
    for j, (g, c) in enumerate((('Equal', '#1C6FC4'), ('Failure', '#D9480F'), ('Visual', '#0F8B6D'))):
        sh = [np.mean([attr(100 * x / 1600, d)[v] for x in A[g]]) for v in vals]
        ax[k].bar(xs + (j - 0.0) * w if False else xs + j * w - 0.0, sh, w, color=c, label=g + ' SCC' if g == 'Equal' else g + '-guided')
        tab.setdefault(name, {})[g] = dict(zip(vals, sh))
    ax[k].set_xticks(xs + .0); ax[k].set_xticklabels(vals, rotation=40, ha='right', fontsize=8); ax[k].set_title(name); ax[k].grid(axis='y', alpha=.3)
    if k == 0: ax[k].set_ylabel('% of selected windows')
ax[0].legend(fontsize=8)
f.suptitle('Round-2 selected data by scenario attribute: training pool vs equal / failure-guided / visual-guided SCC (mean of 5 methods, seed 0)', fontsize=11)
f.text(.5, .01, 'How to read: bars of the same attribute value show what share of the 1,600 selected windows falls in it. Equal SCC is the same for every composition; the guided arms shift windows between compositions.', ha='center', fontsize=9)
f.tight_layout(rect=(0, .04, 1, .95)); f.savefig(FIG + 'seldist_attr.png', dpi=85); plt.close(f)
out['attr'] = tab
for name in tab:
    print('\n', name, {v: tuple(round(tab[name][g][v], 1) for g in ('Equal', 'Failure', 'Visual')) for v in tab[name]['Equal']})
# moved windows vs weight
f, ax = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
for a, g, c in zip(ax, ('Failure', 'Visual'), ('#D9480F', '#0F8B6D')):
    a.scatter(W[g].mean(0), (A[g] - A['Equal']).mean(0), color=c, s=22); a.axhline(0, color='k', lw=.7)
    a.set_xlabel('Composition weight W (mean of 5 methods)'); a.set_title(g + '-guided minus equal SCC'); a.grid(alpha=.3)
ax[0].set_ylabel('Change in selected windows of the composition')
f.suptitle('How many windows each of the 64 compositions gains or loses, by weight (round 2, seed 0)', fontsize=11)
f.text(.5, .01, 'How to read: each dot is one training composition; right of the middle = higher weight; above 0 = the composition receives more windows than under equal SCC.', ha='center', fontsize=9)
f.tight_layout(rect=(0, .04, 1, .95)); f.savefig(FIG + 'seldist_move.png', dpi=85); plt.close(f)
json.dump(out, open(O + 'rq3/seldist.json', 'w'))
