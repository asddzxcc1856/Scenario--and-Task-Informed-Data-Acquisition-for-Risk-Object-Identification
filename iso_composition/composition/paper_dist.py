"""Paper figures / tables for "which training-data distribution generalizes better" (user 11-24), from out/d3h/transfer/dist.json (d3t_dist.py).
    python paper_dist.py   -> out/d3h/paper/rq3/{fig5_two_factors, fig6_values, fig7_dose}.pdf/png, dist_tables.json, dist_tables.md"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import d3t_analyze as A

TD, OD = A.TD, os.path.join(A.OUT, 'd3h', 'paper', 'rq3')
BLUE, ORANGE, INK, MUTED = '#2a78d6', '#eb6834', '#0b0b0b', '#77756f'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e', 'savefig.dpi': 300})
PAIRS = [(0, 1), (0, 2), (1, 2)]


def pcor(F, y, a, ctrl):
    r = stats.rankdata
    Z = np.column_stack([np.ones(len(y))] + [r(F[c]) for c in ctrl])
    ea = r(F[a]) - Z @ np.linalg.lstsq(Z, r(F[a]), rcond=None)[0]
    eb = r(y) - Z @ np.linalg.lstsq(Z, r(y), rcond=None)[0]
    rr = float(np.corrcoef(ea, eb)[0, 1])
    n = len(y) - 2 - len(ctrl)
    return rr, float(2 * stats.t.sf(abs(rr * np.sqrt(n / (1 - rr ** 2))), n))


def cover():
    """greedy smallest set of scope compositions covering all held-out target value pairs (ties -> higher transfer value)"""
    H = json.load(open(os.path.join(TD, 'h2_design.json')))
    val = {tuple(c.split('|')): v for c, v in H['value'].items()}
    P = pd.read_csv(os.path.join(TD, 'pairs.csv'))
    sw = P.drop_duplicates('source').set_index('source').source_windows.to_dict()
    tg = [tuple(t.split('|')) for t in pd.read_csv(os.path.join(TD, 'targets.csv')).target]
    need = {(i, t[i], j, t[j]) for t in tg for i, j in PAIRS}
    cov = lambda c: {(i, c[i], j, c[j]) for i, j in PAIRS} & need
    left, S = set(need), []
    while left:
        c = max(val, key=lambda c: (len(cov(c) & left), val[c]))
        if not cov(c) & left:
            break
        S.append(c)
        left -= cov(c)
    w = lambda c: min(750, sw.get('|'.join(c), 0))
    return dict(pairs=len(need), comps=['|'.join(c) for c in S], windows=int(sum(w(c) for c in S)), per=[int(w(c)) for c in S], new_pairs=None,
                full_windows=int(sum(sw.values())), uncovered=len(left))


def main():
    d = json.load(open(os.path.join(TD, 'dist.json')))
    F = pd.DataFrame(d['feats']).T.astype(float)
    y = pd.Series(d['y'])[F.index]
    FH = pd.DataFrame(d['h2_feats']).T.astype(float)
    yh = pd.Series(d['recipe']['h2_actual'])
    rq = json.load(open(os.path.join(TD, 'rq.json')))
    pf = rq['rq1']['P_full']

    # ---- Figure 5: the two independent factors ----
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    vmin, vmax = min(y.min(), yh.min()), max(y.max(), yh.max())
    sc = ax.scatter(F['share target types'] * 100, F['distinct target pairs covered'] * 100, c=y, cmap='Blues', vmin=vmin - .05, vmax=vmax, s=42, edgecolor='#52514e', linewidth=.5, zorder=3)
    ax.scatter(FH['share target types'] * 100, FH['distinct target pairs covered'] * 100 + np.array([0, 1.2])[:len(FH)], c=yh, cmap='Blues', vmin=vmin - .05, vmax=vmax,
               marker='D', s=70, edgecolor=ORANGE, linewidth=1.6, zorder=4)
    ax.annotate('Transfer-32', (FH['share target types'].mean() * 100, FH['distinct target pairs covered'].mean() * 100), xytext=(-22, 2), textcoords='offset points', color=ORANGE, fontsize=8, fontweight='bold')
    cb = fig.colorbar(sc, ax=ax, fraction=.05, pad=.02)
    cb.set_label('Held-out macro Risk-IoU')
    ax.set_xlabel('Risk windows on object types that occur\namong the held-out targets (% of 6,000)')
    ax.set_ylabel('Held-out target value pairs present\nin training (% of 45)')
    ax.grid(color='#ebeae6', lw=.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OD, 'fig5_two_factors.' + ext), bbox_inches='tight')
    plt.close(fig)

    # ---- Figure 6: per value association ----
    rows = []
    for nm, lab in (('D1', 'Type'), ('D2', 'Behaviour'), ('D3', 'Junction')):
        for p in d['profile'][nm]:
            if p['rho'] is not None:
                rows.append((lab, p['value'], p['rho'], p['q'], p['random'], p['h2'], p['target']))
    rows.sort(key=lambda r: r[2])
    fig, ax = plt.subplots(figsize=(5.2, 5.6))
    yy = np.arange(len(rows))
    for i, r in enumerate(rows):
        col = ORANGE if r[2] > 0 else BLUE
        ax.barh(i, r[2], color=col, alpha=1 if r[3] < .05 else .35, height=.7)
        ax.text(-0.02, i, '%s: %s%s' % (r[0], r[1], ' ★' if r[6] else ''), ha='right', va='center', fontsize=7, transform=ax.get_yaxis_transform(), color=INK)
        ax.text(1.03, i, '%.0f%% → %.0f%%' % (r[4] * 100, r[5] * 100), ha='left', va='center', fontsize=6.5, color=INK if r[3] < .05 else MUTED, transform=ax.get_yaxis_transform())
    ax.axvline(0, color='#52514e', lw=.8)
    ax.text(1.03, len(rows) - .2, 'share of windows\nRandom32 → Transfer-32', ha='left', va='bottom', fontsize=6.5, color=MUTED, transform=ax.get_yaxis_transform())
    ax.set_yticks([])
    ax.set_xlim(-1, 1)
    ax.set_xlabel('Spearman ρ between the value\'s share of windows\nand held-out macro Risk-IoU (Random32 runs)')
    ax.spines['left'].set_visible(False)
    fig.subplots_adjust(left=.47, right=.8, top=.93, bottom=.12)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OD, 'fig6_values.' + ext), bbox_inches='tight')
    plt.close(fig)

    # ---- Figure 7: dose response ----
    Dz = d['dose']
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    xb = np.array([b['x'] for b in Dz['bins']])
    db = np.array([b['d'] for b in Dz['bins']])
    lo = np.array([b['ci'][0] for b in Dz['bins']])
    hi = np.array([b['ci'][1] for b in Dz['bins']])
    ax.errorbar(xb * 1000, db, yerr=[db - lo, hi - db], fmt='o', color=BLUE, ms=6, capsize=0, lw=1.6, label='Random32, binned (95 % CI)')
    for b, xv, dv in zip(Dz['bins'], xb, db):
        ax.text(xv * 1000, dv + .012, 'n=%d' % b['n'], ha='center', fontsize=6.5, color=MUTED)
    xs = np.linspace(0, max(Dz['x_max'], Dz['h2_x'] or 0) * 1.05, 200)
    s, bl = Dz['log']['scale'], Dz['log']['b']
    curve = bl * np.log1p(xs / s)
    off = np.average(db - bl * np.log1p(xb / s), weights=[b['n'] for b in Dz['bins']])
    ax.plot(xs * 1000, curve + off, color=MUTED, ls='--', lw=1, label='log fit (within-target)')
    if Dz['h2_x']:
        ax.axvline(Dz['h2_x'] * 1000, color=ORANGE, lw=1.2)
        ax.text(Dz['h2_x'] * 1000, ax.get_ylim()[0] + .005, ' Transfer-32', color=ORANGE, fontsize=8, va='bottom')
    ax.axhline(0, color='#c9c8c3', lw=.8)
    ax.set_xlabel('Risk windows sharing the target\'s object type, per target')
    ax.set_ylabel('Risk-IoU minus the target\'s mean')
    ax.legend(frameon=False, fontsize=7, loc='upper left')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OD, 'fig7_dose.' + ext), bbox_inches='tight')
    plt.close(fig)

    # ---- tables ----
    RL = d['run_level']
    keys = [('share target types', 'Share of windows on target object types', 100, '%'), ('share static', 'Share of windows on static objects', 100, '%'),
            ('distinct target pairs covered', 'Target value pairs present (of 45)', 100, '%'), ('target pairs seen', 'Target pairs seen per target (0–3)', 1, ''),
            ('windows sharing type per target (k)', 'Windows sharing the target type, per target', 1000, ''), ('windows sharing type+junction per target (k)', 'Windows sharing type + junction, per target', 1000, ''),
            ('D2 evenness', 'Evenness of behaviours', 1, ''), ('compositions evenness', 'Evenness over compositions', 1, ''), ('share pedestrians', 'Share of windows on pedestrians', 100, '%'),
            ('target values seen', 'Target single values seen per target (0–3)', 1, ''), ('D1 values', 'Distinct object types', 1, '')]
    fmt = lambda v, k, u: ('%.0f' % (v * k) + u) if k != 1 else ('%.2f' % v if v < 20 else '%.0f' % v)
    t5 = [['Training-set distribution feature', 'Spearman ρ with held-out Risk-IoU [95 % CI]', 'BH q', 'Random32 mean [min, max]', 'Transfer-32']]
    for k, nm, m, u in keys:
        v = RL[k]
        t5.append([nm, '%+.2f [%+.2f, %+.2f]' % (v['rho'], v['ci'][0], v['ci'][1]) if v['ci'][0] is not None else '%+.2f' % v['rho'], '%.3f' % v['q'],
                   '%s [%s, %s]' % (fmt(v['r_mean'], m, u), fmt(v['r_min'], m, u), fmt(v['r_max'], m, u)), fmt(v['h2'], m, u)])
    parts = [('share static', ['share target types']), ('share target types', ['share static']), ('distinct target pairs covered', ['share target types']),
             ('share target types', ['distinct target pairs covered']), ('windows sharing type+junction per target (k)', ['share target types', 'distinct target pairs covered']),
             ('D2 evenness', ['share static']), ('share pedestrians', ['share static'])]
    NM = {k: nm for k, nm, _, _ in keys}
    t6 = [['Feature', 'Holding fixed', 'Partial Spearman ρ', 'p']]
    for a, c in parts:
        rr, p = pcor(F, y, a, c)
        t6.append([NM[a], ', '.join(NM[x] for x in c), '%+.2f' % rr, '%.3f' % p])
    cv = cover()
    rc = d['recipe']
    out = dict(t5=t5, t6=t6, cover=cv, recipe=rc, dose=Dz, rho_static_types=float(F[['share static', 'share target types']].corr(method='spearman').iloc[0, 1]),
               full_windows=19387, n_random=len(y))
    json.dump(out, open(os.path.join(OD, 'dist_tables.json'), 'w'), indent=1, ensure_ascii=False)
    md = lambda tb: '\n'.join(['| ' + ' | '.join(tb[0]) + ' |', '|' + '---|' * len(tb[0])] + ['| ' + ' | '.join(r) + ' |' for r in tb[1:]])
    open(os.path.join(OD, 'dist_tables.md'), 'w').write('### Table 5\n\n' + md(t5) + '\n\n### Table 6\n\n' + md(t6) + '\n\n### Pair cover\n\n' + json.dumps(cv, indent=1))
    print(md(t5))
    print(md(t6))
    print(cv['windows'], len(cv['comps']))


if __name__ == '__main__':
    main()
