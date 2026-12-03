"""Stage scatter (user 11-29): per condition VALUE (object type / behaviour / junction) and overall per dimension, performance across stages, and how the change follows
the amount of training data each value received.   seed 0, 6 methods.
Stages: A = R1 base (method alone) | B = R1 +SCC (equal, all 64) | C = R2 failure weight (SEL2N) | D = R2 visual weight (SEL2NV)
Performance of a value = mean test Risk-IoU over the TEST compositions containing it (per_comp of the run; 50 test compositions); n_comps = how many.
Training amount of a value = windows the stage's selection (alloc) gives to compositions containing it (of 1,600).
Transitions: A->B (what the quota does), B->C, B->D (round 2), C->D (visual vs failure).
    python stage_scatter.py -> out/stage_scatter/{scatter_perf.png, scatter_alloc.png, overall.png, table.csv, table.md, data.json}"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
H = os.path.dirname(os.path.abspath(__file__)); O = H + '/out/'; OUT = O + 'stage_scatter/'
m = json.load(open(O + 'sel/metrics.json')); m.update(json.load(open(O + 'sel2/metrics.json')))
s0 = json.load(open(O + 'sel/split_s0.json'))['arms']
SUB = os.environ.get('SUBSET', 'all')                       # all | heldout (the 28 held-out compositions) | seen (the 22 seen test compositions)
SFX = '' if SUB == 'all' else '_' + SUB
HO = set(json.load(open(O + 'sel/status.json'))['held_out'])
M = ['RAND', 'UNC', 'LOSS', 'GRAD', 'KCG']; DIMS = ['Object type', 'Behaviour', 'Junction']   # Herding excluded (user 11-29)
ST = {'A': 'R1 base (method alone)', 'B': 'R1 +SCC (equal)', 'C': 'R2 failure weight', 'D': 'R2 visual weight', 'E': 'R2 base (method alone)', 'F': 'R2 equal SCC (no weight)'}
def alloc(stage, me):
    if stage == 'A': return s0['%s_base_s0' % me]['alloc']
    if stage == 'B': return s0['%s_iso_s0' % me]['alloc']
    f = O + ('sel2/split_R2N_%s_base_s0.json' % me if stage == 'E' else 'sel2/split_R2NE_%s_iso_s0.json' % me if stage == 'F' else 'sel2/split_R2N%s_%s_iso_s0.json' % ('V' if stage == 'D' else '', me))
    return json.load(open(f))['alloc'] if os.path.exists(f) else None
def run(stage, me):
    k = {'A': 'SEL_%s_base_s0', 'B': 'SEL_%s_iso_s0', 'C': 'SEL2N_%s_iso_s0', 'D': 'SEL2NV_%s_iso_s0', 'E': 'SEL2N_%s_base_s0', 'F': 'SEL2NE_%s_iso_s0'}[stage] % me
    return m.get(k)
rows = []                                           # one row per (stage, method, dimension, value)
for st in ST:
    for me in M:
        r, al = run(st, me), alloc(st, me)
        if r is None or al is None: continue
        pc = pd.Series(r['per_comp'])
        if SUB != 'all':
            pc = pc[[(c in HO) == (SUB == 'heldout') for c in pc.index]]
        for d in range(3):
            v = pc.index.map(lambda c: c.split('|')[d]); g = pc.groupby(v)
            amt = pd.Series(al); amt = amt.groupby(amt.index.map(lambda c: c.split('|')[d])).sum()
            for val, x in g.mean().items():
                rows.append(dict(stage=st, method=me, dim=DIMS[d], value=val, perf=x, ncomp=int(g.size()[val]), amount=int(amt.get(val, 0))))
P = pd.DataFrame(rows)
P.to_json(OUT + 'data%s.json' % SFX, orient='records')
CMP = {('A', 'B'), ('C', 'D'), ('F', 'C'), ('F', 'D')}          # comparisons of two parallel arms (never a sequence); the others are round changes WITHIN one arm
TR = [('A', 'B'), ('A', 'E'), ('B', 'C'), ('B', 'D'), ('B', 'F'), ('F', 'C'), ('F', 'D'), ('C', 'D')]
col = dict(zip(M, ['#7f7f7f', '#1f77b4', '#d62728', '#2ca02c', '#9467bd']))
mk = dict(zip(DIMS, ['o', 's', '^']))
def joined(a, b):
    x = P[P.stage == a].set_index(['method', 'dim', 'value']); y = P[P.stage == b].set_index(['method', 'dim', 'value'])
    j = x.join(y, lsuffix='_a', rsuffix='_b', how='inner'); j['dperf'] = j.perf_b - j.perf_a; j['damt'] = j.amount_b - j.amount_a
    return j.reset_index()
J = {t: joined(*t) for t in TR}
def fig(xk, yk, fname, xl, yl, diag):
    f, ax = plt.subplots(len(TR), 3, figsize=(15, 4.75 * len(TR)))
    for i, (a, b) in enumerate(TR):
        j = J[(a, b)]
        for k, d in enumerate(DIMS):
            q = j[j.dim == d]; A = ax[i, k]
            for me in M:
                z = q[q.method == me]
                A.scatter(z[xk], z[yk], s=15 + 10 * z.ncomp_a, c=col[me], alpha=.7, edgecolor='k', linewidth=.3, label=me)
            if diag: lo, hi = 0, .8; A.plot([lo, hi], [lo, hi], 'k--', lw=.8); A.set_xlim(lo, hi); A.set_ylim(lo, hi)
            else: A.axhline(0, c='k', lw=.8); A.axvline(0, c='k', lw=.8)
            A.set_title(('%s vs %s (two parallel arms) | %s' if (a, b) in CMP else '%s -> %s (same arm, next round) | %s') % (ST[a], ST[b], d), fontsize=9); A.set_xlabel(xl.format(ST[a])); A.set_ylabel(yl.format(ST[b]))
            for _, r in q.iterrows():                                            # label the biggest movers
                if abs(r.dperf) > .12: A.annotate(r.value[:14], (r[xk], r[yk]), fontsize=6, alpha=.8)
    h, l = ax[0, 0].get_legend_handles_labels(); f.legend(h, l, loc='upper center', ncol=5, fontsize=10)
    f.tight_layout(rect=[0, 0, 1, .97]); f.savefig(OUT + fname, dpi=110); plt.close(f)
fig('perf_a', 'perf_b', 'scatter_perf%s.png' % SFX, 'test Risk-IoU, {}', 'test Risk-IoU, {}', True)
fig('damt', 'dperf', 'scatter_alloc%s.png' % SFX, 'change in training windows of the value (of 1,600)', 'change in test Risk-IoU of the value', False)
# overall per dimension (macro over values) per stage
f, ax = plt.subplots(1, 3, figsize=(15, 4.6))
O_ = P.groupby(['stage', 'method', 'dim']).perf.mean().reset_index()
for k, d in enumerate(DIMS):
    for me in M:                                   # round 1 = two PARALLEL arms (no line between them); round 2 continues each arm
        z = O_[(O_.method == me) & (O_.dim == d)].set_index('stage').perf
        c = col[me]
        if 'A' in z: ax[k].plot([-.08], [z['A']], 'o', mfc='white', mec=c, ms=7, mew=1.6)
        if 'B' in z: ax[k].plot([.08], [z['B']], 'o', c=c, ms=6)
        if 'A' in z and 'E' in z: ax[k].plot([-.08, .92], [z['A'], z['E']], ':', c=c, lw=1.2); ax[k].plot([.92], [z['E']], 's', mfc='white', mec=c, ms=7, mew=1.6)
        if 'B' in z and 'C' in z: ax[k].plot([.08, 1.0], [z['B'], z['C']], '-', c=c, lw=1.2); ax[k].plot([1.0], [z['C']], 's', c=c, ms=6)
        if 'B' in z and 'D' in z: ax[k].plot([.08, 1.08], [z['B'], z['D']], '--', c=c, lw=1.2); ax[k].plot([1.08], [z['D']], '^', c=c, ms=6)
        if 'B' in z and 'F' in z: ax[k].plot([.08, .96], [z['B'], z['F']], '-.', c=c, lw=1.2); ax[k].plot([.96], [z['F']], 'D', c=c, ms=5)
    ax[k].plot([], [], 'o', mfc='white', mec='k', label='base (method alone)'); ax[k].plot([], [], 'o', c='k', label='+SCC (equal)'); ax[k].plot([], [], 's', c='k', label='R2 failure weight (solid)'); ax[k].plot([], [], '^', c='k', label='R2 visual weight (dashed)'); ax[k].plot([], [], 's', mfc='white', mec='k', label='R2 base (dotted)'); ax[k].plot([], [], 'D', c='k', label='R2 equal SCC (dash-dot)')
    ax[k].set_xticks([0, 1]); ax[k].set_xticklabels(['Round 1\n(open = base, filled = +SCC;\ntwo parallel arms)', 'Round 2\n(each arm continues its own line)'], fontsize=8); ax[k].set_xlim(-.4, 1.4)
    ax[k].set_title('Overall %s (macro over its values)' % d); ax[k].set_ylabel('test Risk-IoU')
ax[2].legend(fontsize=6.5, loc='lower right'); f.tight_layout(); f.savefig(OUT + 'overall%s.png' % SFX, dpi=110); plt.close(f)

# ---- one panel per METHOD (user 11-29: compare all methods at once) ----
def fig_method(xk, yk, fname, xl, yl, diag):
    f, ax = plt.subplots(len(TR), len(M), figsize=(3.6 * len(M), 3.5 * len(TR)), squeeze=False)
    for i, (a, b) in enumerate(TR):
        j = J[(a, b)]
        for k, me in enumerate(M):
            A = ax[i, k]; z = j[j.method == me]
            for d in DIMS:
                q = z[z.dim == d]; A.scatter(q[xk], q[yk], s=14 + 8 * q.ncomp_a, marker=mk[d], c=col[me], alpha=.7, edgecolor='k', linewidth=.3, label=d)
            if diag: A.plot([0, .8], [0, .8], 'k--', lw=.8); A.set_xlim(0, .8); A.set_ylim(0, .8)
            else: A.axhline(0, c='k', lw=.8); A.axvline(0, c='k', lw=.8)
            if len(z): A.text(.03, .97, 'mean change %+.3f' % z.dperf.mean(), transform=A.transAxes, va='top', fontsize=7)
            if i == 0: A.set_title(me, fontsize=12, fontweight='bold')
            if k == 0: A.set_ylabel(('%s vs %s' if (a, b) in CMP else '%s -> %s') % (ST[a], ST[b]) + '\n' + yl, fontsize=7)
            A.set_xlabel(xl, fontsize=7); A.tick_params(labelsize=7)
    h, l = ax[0, 0].get_legend_handles_labels(); f.legend(h, l, loc='upper center', ncol=3, fontsize=10, title='marker = dimension (circle object type, square behaviour, triangle junction)')
    f.tight_layout(rect=[0, 0, 1, .96]); f.savefig(OUT + fname, dpi=90); plt.close(f)
fig_method('perf_a', 'perf_b', 'by_method_perf%s.png' % SFX, 'test Risk-IoU, first stage', 'test Risk-IoU, second stage', True)
fig_method('damt', 'dperf', 'by_method_alloc%s.png' % SFX, 'change in training windows (of 1,600)', 'change in test Risk-IoU', False)
f, ax = plt.subplots(3, len(M), figsize=(3.4 * len(M), 9.5), sharey='row', squeeze=False)
for k, d in enumerate(DIMS):
    for c, me in enumerate(M):
        z = O_[(O_.method == me) & (O_.dim == d)].set_index('stage').perf; A = ax[k, c]; cc = col[me]
        if 'A' in z: A.plot([-.08], [z['A']], 'o', mfc='white', mec=cc, ms=7, mew=1.6)
        if 'B' in z: A.plot([.08], [z['B']], 'o', c=cc, ms=6)
        if 'A' in z and 'E' in z: A.plot([-.08, .92], [z['A'], z['E']], ':', c=cc); A.plot([.92], [z['E']], 's', mfc='white', mec=cc, ms=7, mew=1.6)
        if 'B' in z and 'C' in z: A.plot([.08, 1.0], [z['B'], z['C']], '-', c=cc); A.plot([1.0], [z['C']], 's', c=cc, ms=6)
        if 'B' in z and 'D' in z: A.plot([.08, 1.08], [z['B'], z['D']], '--', c=cc); A.plot([1.08], [z['D']], '^', c=cc, ms=6)
        if 'B' in z and 'F' in z: A.plot([.08, .96], [z['B'], z['F']], '-.', c=cc); A.plot([.96], [z['F']], 'D', c=cc, ms=5)
        A.set_xticks([0, 1]); A.set_xticklabels(['Round 1', 'Round 2'], fontsize=8); A.set_xlim(-.4, 1.4)
        if k == 0: A.set_title(me, fontsize=12, fontweight='bold')
        if c == 0: A.set_ylabel('%s\ntest Risk-IoU' % d)
f.legend(handles=[plt.Line2D([], [], marker='o', mfc='white', mec='k', ls='', label='R1 base'), plt.Line2D([], [], marker='o', c='k', ls='', label='R1 +SCC'), plt.Line2D([], [], marker='s', mfc='white', mec='k', ls=':', label='R2 base (dotted)'),
         plt.Line2D([], [], marker='s', c='k', ls='-', label='R2 failure weight (solid)'), plt.Line2D([], [], marker='^', c='k', ls='--', label='R2 visual weight (dashed)'), plt.Line2D([], [], marker='D', c='k', ls='-.', label='R2 equal SCC (dash-dot)')], loc='upper center', ncol=6, fontsize=10)
f.tight_layout(rect=[0, 0, 1, .96]); f.savefig(OUT + 'by_method_overall%s.png' % SFX, dpi=100); plt.close(f)

# ---- per condition VALUE x METHOD heatmaps (user 11-29: how each attribute value is learned in each method) ----
def vorder():
    o = []
    for d in DIMS:
        q = P[(P.dim == d) & (P.stage == 'A')].groupby('value').ncomp.max().sort_values(ascending=False)
        o += [(d, v, int(n)) for v, n in q.items()]
    return o
VO = vorder()
def mat(fn):
    return np.array([[fn(d, v, me) for me in M] for d, v, n in VO], float)
PI = P.set_index(['stage', 'method', 'dim', 'value']).perf
def pv(st):
    return lambda d, v, me: PI.get((st, me, d, v), np.nan)
def heat(ax, Z, title, cmap, vmin, vmax, fmt):
    im = ax.imshow(Z, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(M))); ax.set_xticklabels(M, fontsize=8); ax.set_title(title, fontsize=9)
    ax.set_yticks(range(len(VO))); ax.set_yticklabels(['%s (%d)' % (v[:18], n) for d, v, n in VO], fontsize=7)
    for i in range(Z.shape[0]):
        for k in range(Z.shape[1]):
            if not np.isnan(Z[i, k]): ax.text(k, i, fmt % Z[i, k], ha='center', va='center', fontsize=6)
    c = 0
    for d in DIMS[:-1]:
        c += sum(1 for x in VO if x[0] == d); ax.axhline(c - .5, c='k', lw=1.5)
    return im
SO = ['A', 'B', 'E', 'F', 'C', 'D']
f, ax = plt.subplots(1, len(SO), figsize=(25, 0.36 * len(VO) + 2.2), sharey=True)
for a_, st in zip(ax, SO): im = heat(a_, mat(pv(st)), ST[st], 'viridis', .1, .7, '%.2f')
f.suptitle('Test Risk-IoU of each condition value (rows: object type | behaviour | junction; number in brackets = test compositions containing it) by method', fontsize=10)
f.colorbar(im, ax=ax, fraction=.012); f.savefig(OUT + 'value_perf%s.png' % SFX, dpi=100, bbox_inches='tight'); plt.close(f)
f, ax = plt.subplots(1, len(TR), figsize=(30, 0.36 * len(VO) + 2.2), sharey=True)
for a_, (a, b) in zip(ax, TR):
    im = heat(a_, mat(pv(b)) - mat(pv(a)), (('%s vs %s' if (a, b) in CMP else '%s -> %s') % (ST[a], ST[b])).replace(' (method alone)', '').replace(' weight', ''), 'RdBu', -.2, .2, '%+.2f')
f.suptitle('Change in test Risk-IoU of each condition value, by method (blue = better, red = worse; blank = run not finished)', fontsize=10)
f.colorbar(im, ax=ax, fraction=.012); f.savefig(OUT + 'value_change%s.png' % SFX, dpi=100, bbox_inches='tight'); plt.close(f)

def bars(Zfn, fname, titles, ylab, ylim, zero):
    nr = len(titles); wid = [sum(1 for x in VO if x[0] == d) for d in DIMS]
    f, ax = plt.subplots(nr, 3, figsize=(24, 3.6 * nr), gridspec_kw=dict(width_ratios=wid), squeeze=False)
    for i in range(nr):
        Z = Zfn(i)
        for k, d in enumerate(DIMS):
            idx = [r for r, x in enumerate(VO) if x[0] == d]; A = ax[i, k]; w = .8 / len(M)
            for c, me in enumerate(M):
                A.bar(np.arange(len(idx)) + (c - (len(M) - 1) / 2) * w, Z[idx, c], w, color=col[me], label=me, edgecolor='k', linewidth=.3)
            A.set_xticks(range(len(idx))); A.set_xticklabels(['%s (%d)' % (VO[r][1][:16], VO[r][2]) for r in idx], rotation=40, ha='right', fontsize=7)
            if zero: A.axhline(0, c='k', lw=.8)
            if ylim: A.set_ylim(*ylim)
            A.set_title('%s | %s' % (titles[i], d), fontsize=9); A.set_ylabel(ylab, fontsize=8); A.grid(axis='y', alpha=.3)
    h, l = ax[0, 0].get_legend_handles_labels(); f.legend(h, l, loc='upper center', ncol=5, fontsize=10)
    f.tight_layout(rect=[0, 0, 1, .97]); f.savefig(OUT + fname, dpi=80); plt.close(f)
tt = lambda a, b: (('%s vs %s' if (a, b) in CMP else '%s -> %s') % (ST[a], ST[b])).replace(' (method alone)', '')
bars(lambda i: mat(pv(SO[i])), 'value_perf_bars%s.png' % SFX, [ST[x] for x in SO], 'test Risk-IoU', (0, .8), False)
bars(lambda i: mat(pv(TR[i][1])) - mat(pv(TR[i][0])), 'value_change_bars%s.png' % SFX, [tt(a, b) for a, b in TR], 'change in test Risk-IoU', (-.4, .4), True)
# table
rng = np.random.default_rng(0); T = []
for (a, b), j in J.items():
    for d in DIMS + ['All three']:
        q = j if d == 'All three' else j[j.dim == d]
        if not len(q): continue
        bs = [rng.choice(q.dperf.values, len(q)).mean() for _ in range(1000)]
        ov = (O_[(O_.stage == b) & (O_.dim != 'x')].pipe(lambda z: z if d == 'All three' else z[z.dim == d]).perf.mean() -
              O_[(O_.stage == a) & (O_.method.isin(q.method.unique()))].pipe(lambda z: z if d == 'All three' else z[z.dim == d]).perf.mean())
        T.append({'transition': (('%s vs %s (two parallel arms; change = second - first)' if (a, b) in CMP else '%s -> %s (same arm, next round)') % (ST[a], ST[b])), 'dimension': d, 'points (value x method)': len(q), 'mean change': q.dperf.mean(), '95% CI': '[%+.3f, %+.3f]' % (np.percentile(bs, 2.5), np.percentile(bs, 97.5)),
                  'improved (>+0.02)': '%d%%' % round(100 * (q.dperf > .02).mean()), 'worsened (<-0.02)': '%d%%' % round(100 * (q.dperf < -.02).mean()),
                  'rho(start perf, change)': spearmanr(q.perf_a, q.dperf)[0], 'rho(change in data, change)': spearmanr(q.damt, q.dperf)[0] if q.damt.std() > 0 else float('nan'),
                  'methods with overall gain': '%d/%d' % (int(sum(q[q.method == me].dperf.mean() > 0 for me in q.method.unique())), q.method.nunique())})
TB = pd.DataFrame(T); TB.to_csv(OUT + 'table%s.csv' % SFX, index=False)
pd.set_option('display.width', 250); pd.set_option('display.float_format', lambda x: '%+.3f' % x); print(TB.to_string(index=False))
open(OUT + 'table%s.md' % SFX, 'w').write(TB.to_markdown(index=False, floatfmt='+.3f') if hasattr(TB, 'to_markdown') else TB.to_string(index=False))
import shutil, time
ST_DIR = '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/eval_framework/static/stage_scatter/'
for f in ('scatter_perf', 'scatter_alloc', 'overall', 'by_method_perf', 'by_method_alloc', 'by_method_overall', 'value_perf', 'value_change', 'value_perf_bars', 'value_change_bars'):
    shutil.copy(OUT + f + SFX + '.png', ST_DIR + f + SFX + '.png')
json.dump(dict(subset=SUB, updated=time.strftime('%F %T'), rows=TB.to_dict('records'), methods={st: sorted(P[P.stage == st].method.unique().tolist()) for st in ST}, stages=ST),
          open(ST_DIR + 'table%s.json' % SFX, 'w'), indent=1, default=float)
print('values per dim', P.groupby('dim').value.nunique().to_dict(), 'stages x methods', P.groupby('stage').method.nunique().to_dict())
