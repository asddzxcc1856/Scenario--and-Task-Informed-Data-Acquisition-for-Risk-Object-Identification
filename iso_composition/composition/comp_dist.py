"""Round-1 selected-data distribution over the 64 training compositions, WITHOUT vs WITH the SCC quota (user 11-29: "compare the data distribution in each composition %").
base = the method alone, iso = + SCC quota (water-filled over all 64).  Mean of seeds 0-2, 5 methods (Herding excluded).  Shares are % of the 1,600 risk windows (L0 included).
Writes static/stage_scatter/{comp_dist,attr_dist_sel,attr_dist_sel_method}.png and static/comp_dist.json"""
import json, os
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); O = H + '/out/'
ST = '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/eval_framework/static/'
av = json.load(open(O + 'cc/split.json'))['avail']; comps = sorted(av, key=lambda c: -av[c])
M = ['RAND', 'UNC', 'LOSS', 'GRAD', 'KCG']
arms = {s: json.load(open(O + 'sel/split_s%d.json' % s))['arms'] for s in (0, 1, 2)}
pool = np.array([av[c] for c in comps], float); pool = 100 * pool / pool.sum()
def share(m, v):                                   # (3 seeds, 64) % of the selected windows
    return np.array([[100 * arms[s]['%s_%s_s%d' % (m, v, s)]['alloc'].get(c, 0) / 1600 for c in comps] for s in (0, 1, 2)])
S = {(m, v): share(m, v) for m in M for v in ('base', 'iso')}
CB, CS, CP = '#98A2B3', '#1C6FC4', '#101828'
# ---- fig 1: per composition
f, ax = plt.subplots(len(M), 1, figsize=(22, 3.1 * len(M)), sharex=True)
x = np.arange(64)
for A, m in zip(ax, M):
    A.bar(x - .2, S[(m, 'base')].mean(0), .4, color=CB, label='Without SCC (method alone)'); A.bar(x + .2, S[(m, 'iso')].mean(0), .4, color=CS, label='With SCC quota (all 64)')
    A.step(np.r_[x - .5, 63.5], np.r_[pool, pool[-1]], where='post', color=CP, lw=1.2, label='Training pool share')
    A.axhline(100 / 64, color='#D9480F', ls='--', lw=1, label='Uniform 1.56%')
    A.set_ylabel('% of selected windows'); A.set_title(m, loc='left', fontweight='bold', fontsize=10); A.grid(axis='y', alpha=.3)
ax[0].legend(ncol=4, fontsize=9, loc='upper right')
ax[-1].set_xticks(x); ax[-1].set_xticklabels([c.replace('|', ' | ') for c in comps], rotation=90, fontsize=6)
f.suptitle('Share of the 1,600 selected risk windows in each of the 64 training compositions (sorted by pool share; mean of 3 seeds)', fontsize=11)
f.tight_layout(rect=[0, 0, 1, .97]); f.savefig(ST + 'stage_scatter/comp_dist.png', dpi=80); plt.close(f)
# ---- attribute level
DIMS = [('Object category', 0), ('Object behaviour', 1), ('Junction type', 2)]
def attr(vec, d):
    out = {}
    for c, p in zip(comps, vec): out[c.split('|')[d]] = out.get(c.split('|')[d], 0) + p
    return out
vals = [sorted({c.split('|')[d] for c in comps}, key=lambda v: -attr(pool, d)[v]) for _, d in DIMS]
def fig_attr(rows, fname, h):
    f, ax = plt.subplots(len(rows), 3, figsize=(18, h * len(rows)), gridspec_kw=dict(width_ratios=[len(v) for v in vals]), squeeze=False)
    for i, m in enumerate(rows):
        for k, (name, d) in enumerate(DIMS):
            A = ax[i, k]; v = vals[k]; w = .27; xs = np.arange(len(v))
            P = attr(pool, d)
            if m == 'mean':
                B = [np.mean([[attr(S[(mm, 'base')][s], d)[u] for s in range(3)] for mm in M]) for u in v]; I = [np.mean([[attr(S[(mm, 'iso')][s], d)[u] for s in range(3)] for mm in M]) for u in v]
            else:
                B = [np.mean([attr(S[(m, 'base')][s], d)[u] for s in range(3)]) for u in v]; I = [np.mean([attr(S[(m, 'iso')][s], d)[u] for s in range(3)]) for u in v]
            A.bar(xs - w, [P[u] for u in v], w, color=CP, label='Training pool'); A.bar(xs, B, w, color=CB, label='Without SCC'); A.bar(xs + w, I, w, color=CS, label='With SCC')
            A.set_xticks(xs); A.set_xticklabels(v, rotation=40, ha='right', fontsize=8); A.set_ylim(0, 65); A.grid(axis='y', alpha=.3)
            A.set_title(('All 5 methods (mean) | ' if m == 'mean' else m + ' | ') + name, fontsize=9)
            if k == 0: A.set_ylabel('% of windows')
    ax[0, 0].legend(fontsize=8); f.tight_layout(); f.savefig(ST + 'stage_scatter/' + fname, dpi=85); plt.close(f)
fig_attr(['mean'], 'attr_dist_sel.png', 4.6); fig_attr(M, 'attr_dist_sel_method.png', 3.6)
# ---- summary table
def stats(q):                                       # q (64,) % of windows
    p = q / q.sum(); ent = -(p[p > 0] * np.log(p[p > 0])).sum()
    return dict(comps=int((q > 0).sum()), max=float(q.max()), top5=float(np.sort(q)[-5:].sum()), tv_pool=float(0.5 * abs(q / 100 - pool / 100).sum()), tv_unif=float(0.5 * abs(q / 100 - 1 / 64).sum()), eff=float(np.exp(ent)))
rows = []
for m in M:
    r = dict(method=m)
    for v in ('base', 'iso'):
        st = [stats(S[(m, v)][s]) for s in range(3)]; r[v] = {k: float(np.mean([x[k] for x in st])) for k in st[0]}
    rows.append(r)
pst = stats(pool); json.dump(dict(rows=rows, pool=pst, uniform=dict(comps=64, max=100 / 64, top5=5 * 100 / 64, tv_pool=float(0.5 * abs(1 / 64 - pool / 100).sum()), tv_unif=0, eff=64.0)), open(ST + 'comp_dist.json', 'w'), indent=1)
for r in rows: print(r['method'], {v: {k: round(x, 2) for k, x in r[v].items()} for v in ('base', 'iso')})
print('pool', {k: round(x, 2) for k, x in pst.items()})
