"""Paper version of the RQ3 result (user 11-24: figures + tables telling others the answer to RQ3, usable as the paper's experiment section).
RQ3: can the learned transfer ability guide training-data selection?  Random32 (= D3T runs, random 32 of 64 compositions) vs Transfer-32
(transfer-guided 32 compositions, d3h2_design.py), same 6,000 risk windows, per-composition cap 750, same 541 non-interactive variants,
same recipe; Full-64 (all 64 compositions, 3 seeds) for reference.  Outcome = held-out macro Risk-IoU over the 28 never-trained compositions.
Re-run any time; numbers follow the Random32 runs finished so far (provisional until 40).
    python paper_rq3.py   -> out/d3h/paper/rq3/{fig1..fig4 .pdf/.png, tables.md, tables.tex, results.json}"""
import glob
import itertools
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import d3t_analyze as A
import d3t_common as CM
import d3t_rq as RQ

TD = A.TD
OD = os.path.join(A.OUT, 'd3h', 'paper', 'rq3')
BLUE, ORANGE, INK, GREY, MUTED = '#2a78d6', '#eb6834', '#0b0b0b', '#b9b8b3', '#77756f'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#52514e', 'axes.labelcolor': INK, 'xtick.color': '#52514e', 'ytick.color': '#52514e', 'savefig.dpi': 300})
TYPES = ['Passenger car', 'Motorcycle', 'Bicyclist', 'Truck', 'Fire truck']
rng = np.random.default_rng(0)


def feats(uc, tg):
    """training-set characteristics relative to the 28 held-out targets"""
    uc = {tuple(c.split('|')): x for c, x in uc.items() if x > 0}
    tot = sum(uc.values())
    tset = set(t[0] for t in tg)
    row = dict(n_comp=len(uc), windows=tot,
               share_type=sum(x for c, x in uc.items() if c[0] in tset) / tot,                       # windows whose type occurs among the targets
               share_static=sum(x for c, x in uc.items() if c[1] == 'Static') / tot)
    X = np.array([[sum(x for c, x in uc.items() if A.shared(c, t) == p) / 1000 for p in A.PATS] for t in tg])
    for i, p in enumerate(A.PATS):
        row['x_' + p] = float(X[:, i].mean())
    row['x_D1any'] = float(X[:, [0, 3, 4]].sum(1).mean())
    row['k_t'] = float(np.mean([sum(any(c[i] == t[i] and c[j] == t[j] for c in uc) for i, j in RQ.PAIRS) for t in tg]))
    row['sc_t'] = float(np.mean([sum(any(c[j] == t[j] for c in uc) for j in range(3)) for t in tg]))
    return row


def main():
    os.makedirs(OD, exist_ok=True)
    D = json.load(open(os.path.join(TD, 'design.json')))
    tgdf = pd.read_csv(os.path.join(TD, 'targets.csv'))
    tg = [tuple(t.split('|')) for t in tgdf.target]
    ev = dict(zip(tgdf.target, tgdf.test_events.astype(int)))
    L = CM.table().dropna(subset=['y'])
    runs = sorted(L.run.unique())
    Y = L.pivot(index='run', columns='target', values='y')                      # Random32: run x target
    rec = pd.read_parquet(os.path.join(A.OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].copy()
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    T = rec[rec.c.isin(set(tgdf.target))][['variant', 'obj', 'event', 'c']]
    F = RQ.full_targets(T)['mean']
    H2D = [json.load(open(os.path.join(TD, 'h2_design.json')))] + [json.load(open(f)) for f in sorted(glob.glob(os.path.join(TD, 'h2_design_*.json')))]
    H = {}
    for hd in H2D:
        o = A.outcomes([dict(name=hd['run']['name'])], T)
        if len(o):
            H[hd['run']['name']] = o.set_index('target').y
    H = pd.DataFrame(H).T.reindex(columns=Y.columns)
    FS = A.outcomes([dict(name=n) for n in ('D3_FULL_N64', 'D3_FULL_N64_t1', 'D3_FULL_N64_t2')], T).pivot(index='run', columns='target', values='y').reindex(columns=Y.columns)
    w = np.array([ev[t] for t in Y.columns], float)
    macro = lambda M: M.mean(1)
    evw = lambda M: (M * w).sum(1) / w.sum()
    r_m, h_m, f_m = macro(Y), macro(H), macro(FS)
    r_e, h_e, f_e = evw(Y), evw(H), evw(FS)
    p90 = float(np.percentile(r_m, 90))
    # random pairs of Random32 runs: how often does the mean of 2 random runs reach the Transfer-32 mean
    pm = np.array([(r_m.iloc[i] + r_m.iloc[j]) / 2 for i, j in itertools.combinations(range(len(r_m)), 2)])
    p_pair = float((pm >= h_m.mean()).mean())
    # per target: Transfer-32 mean vs Random32 mean
    gain = H.mean(0) - Y.mean(0)
    bs = [gain.values[rng.integers(0, len(gain), len(gain))].mean() for _ in range(10000)]
    pos = int((gain > 0).sum())
    sign_p = float(stats.binomtest(pos, len(gain)).pvalue)
    wil = stats.wilcoxon(gain.values)
    top = gain.idxmax()
    keep = [t for t in Y.columns if t != top]
    r_m2, h_m2 = Y[keep].mean(1), H[keep].mean(1)
    p90_2 = float(np.percentile(r_m2, 90))
    # training-set characteristics
    FR = pd.DataFrame({r['name']: feats(r['used_compositions'], tg) for r in D['runs'] if r['name'] in runs}).T
    FH = pd.DataFrame({hd['run']['name']: feats(hd['run']['used_compositions'], tg) for hd in H2D}).T
    # predicted (transfer score) vs actual
    b = np.array([H2D[0]['beta'][p] for p in A.PATS])
    sc = lambda uc: float(np.mean([sum(x / 1000 * b[A.PATS.index(A.shared(tuple(c.split('|')), t))] for c, x in uc.items() if x > 0 and A.shared(tuple(c.split('|')), t)) for t in tg]))
    s_r = pd.Series({r['name']: sc(r['used_compositions']) for r in D['runs'] if r['name'] in runs})
    s_h = pd.Series({hd['run']['name']: sc(hd['run']['used_compositions']) for hd in H2D if hd['run']['name'] in H.index})
    # rho of score vs actual among random runs uses the full-data beta here (in-sample); the cross-fitted version is in rq.json
    rq = json.load(open(os.path.join(TD, 'rq.json')))
    res = dict(n_random=len(runs), n_h2=len(H), p90=p90, random=dict(mean=float(r_m.mean()), sd=float(r_m.std()), min=float(r_m.min()), max=float(r_m.max()), ev_mean=float(r_e.mean())),
               h2={n: dict(macro=float(h_m[n]), ev=float(h_e[n]), pct=float((r_m < h_m[n]).mean() * 100), above_p90=bool(h_m[n] > p90)) for n in H.index},
               h2_mean=float(h_m.mean()), h2_ev_mean=float(h_e.mean()), full=dict(mean=float(f_m.mean()), seeds=f_m.tolist(), ev_mean=float(f_e.mean())),
               pair_p=p_pair, gain=dict(mean=float(gain.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], pos=pos, n=len(gain), sign_p=sign_p, wilcoxon_p=float(wil.pvalue)),
               drop_top=dict(target=top, events=ev[top], gain=float(gain[top]), p90=p90_2, h2={n: float(h_m2[n]) for n in H.index}, random_mean=float(r_m2.mean())),
               selector=dict(rho_cross=rq['rq3']['selectors']['model']['rho'], p=rq['rq3']['selectors']['model']['p'], rho_cov=rq['rq3']['selectors']['coverage']['rho']),
               verdict=rq['rq3']['h2']['verdict'])
    json.dump(res, open(os.path.join(OD, 'results.json'), 'w'), indent=1)

    # ---------------- Figure 1: main result ----------------
    fig, ax = plt.subplots(figsize=(6.8, 2.5))
    yj = rng.uniform(-.12, .12, len(r_m))
    ax.scatter(r_m, 1 + yj, s=22, color=BLUE, alpha=.55, edgecolor='white', linewidth=.6, zorder=3, label='Random32 (random 32 of 64 compositions), n = %d' % len(r_m))
    ax.scatter(f_m, np.full(len(f_m), 0), s=26, color=INK, marker='s', zorder=3, label='Full-64 (all 64 compositions), 3 seeds')
    ax.scatter(h_m, np.full(len(h_m), 2), s=60, color=ORANGE, marker='D', edgecolor='white', linewidth=.8, zorder=4, label='Transfer-32 (transfer-guided 32 compositions), %d runs' % len(h_m))
    for x, y_, m in ((r_m.mean(), 1, '|'), (f_m.mean(), 0, '|'), (h_m.mean(), 2, '|')):
        ax.plot([x, x], [y_ - .3, y_ + .3], color=INK, lw=1.6, zorder=5)
    ax.axvline(p90, color=MUTED, ls='--', lw=1)
    ax.text(p90 - .002, 2.75, '90th percentile of Random32 = %.3f\n(pre-registered success bar)' % p90, ha='right', va='center', fontsize=7.5, color=MUTED)
    ax.text(.99, .02, 'black bar = group mean', transform=ax.transAxes, ha='right', va='bottom', fontsize=7, color=MUTED)
    for n, x in h_m.items():
        ax.annotate(n.replace('D3H2_', 'Transfer-32 '), (x, 2), xytext=(0, -13), textcoords='offset points', ha='center', fontsize=7.5, color=ORANGE)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(['Full-64\n(19,387 risk windows)', 'Random32\n(6,000 risk windows)', 'Transfer-32 (ours)\n(6,000 risk windows)'])
    ax.set_ylim(-.6, 3.2)
    ax.set_xlabel('Held-out macro Risk-IoU (mean over 28 never-trained compositions, higher is better)')
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color='#ebeae6', lw=.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OD, 'fig1_main.' + ext), bbox_inches='tight')
    plt.close(fig)

    # ---------------- Figure 2: per target ----------------
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    xr, yh = Y.mean(0), H.mean(0)
    sz = np.array([ev[t] for t in Y.columns]) * 18 + 10
    up = yh > xr
    ax.plot([0, .7], [0, .7], color=MUTED, lw=1, ls='--', zorder=1)
    ax.scatter(xr[up], yh[up], s=sz[up.values], color=ORANGE, alpha=.8, edgecolor='white', linewidth=.6, zorder=3, label='Transfer-32 better (%d)' % up.sum())
    ax.scatter(xr[~up], yh[~up], s=sz[~up.values], color=BLUE, alpha=.8, edgecolor='white', linewidth=.6, zorder=3, label='Random32 better (%d)' % (~up).sum())
    for k, t in enumerate(gain.sort_values(ascending=False).index[:2]):
        ax.annotate(t.replace('|', ' | '), (xr[t], yh[t]), xytext=(18, -4 - 10 * k), textcoords='offset points', fontsize=6.3, color=INK, va='center',
                    arrowprops=dict(arrowstyle='-', color=MUTED, lw=.6))
    lim = max(xr.max(), yh.max()) * 1.08
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect('equal')
    ax.set_xlabel('Random32: mean Risk-IoU over %d runs' % len(Y))
    ax.set_ylabel('Transfer-32: mean Risk-IoU over %d runs' % len(H))
    ax.legend(frameon=False, fontsize=7, loc='lower right', title='marker area = test events (1–3)', title_fontsize=6.5)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OD, 'fig2_per_target.' + ext), bbox_inches='tight')
    plt.close(fig)

    # ---------------- Figure 3: what the selection changes in the training set ----------------
    cols = [('x_D1', 'Type only'), ('x_D1+D2', 'Type + behaviour'), ('x_D1+D3', 'Type + junction'), ('x_D2', 'Behaviour only'), ('x_D3', 'Junction only'), ('x_D2+D3', 'Behaviour + junction')]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.5), gridspec_kw=dict(width_ratios=[1.7, 1]))
    ax = axs[0]
    yy = np.arange(len(cols))[::-1]
    for i, (c, nm) in enumerate(cols):
        v = FR[c].astype(float)
        ax.plot([v.min(), v.max()], [yy[i], yy[i]], color=BLUE, alpha=.35, lw=5, solid_capstyle='round')
        ax.scatter(v.mean(), yy[i], color=BLUE, s=26, zorder=3, label='Random32 mean (bar = range)' if i == 0 else None)
        ax.scatter(FH[c].astype(float).mean(), yy[i], color=ORANGE, marker='D', s=34, zorder=4, edgecolor='white', linewidth=.6, label='Transfer-32' if i == 0 else None)
        bt = H2D[0]['beta'][c[2:]]
        ax.text(1.02, yy[i], 'β %+.3f' % bt, transform=ax.get_yaxis_transform(), va='center', fontsize=7, color=INK if bt > .05 else MUTED)
    ax.set_yticks(yy)
    ax.set_yticklabels(['Shares ' + nm.lower() for _, nm in cols])
    ax.set_xlabel('Risk windows per target that share the pattern (thousands)')
    ax.legend(frameon=False, fontsize=7, loc='lower left', bbox_to_anchor=(-.02, 1.0), ncol=2)
    ax.grid(axis='x', color='#ebeae6', lw=.8)
    ax.set_axisbelow(True)
    ax = axs[1]
    for i, (c, nm) in enumerate([('k_t', 'Target pairs seen (0–3)'), ('sc_t', 'Target values seen (0–3)')]):
        v = FR[c].astype(float)
        ax.plot([v.min(), v.max()], [1 - i, 1 - i], color=BLUE, alpha=.35, lw=5, solid_capstyle='round')
        ax.scatter(v.mean(), 1 - i, color=BLUE, s=26, zorder=3)
        ax.scatter(FH[c].astype(float).mean(), 1 - i, color=ORANGE, marker='D', s=34, zorder=4, edgecolor='white', linewidth=.6)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(['Target pairs\nseen', 'Target values\nseen'])
    ax.set_xlim(1.4, 3.05)
    ax.set_ylim(-.6, 1.6)
    ax.set_xlabel('Mean over the 28 targets (0–3)')
    ax.grid(axis='x', color='#ebeae6', lw=.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OD, 'fig3_training_set.' + ext), bbox_inches='tight')
    plt.close(fig)

    # ---------------- Figure 4: predicted transfer score vs actual ----------------
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    ax.scatter(s_r, r_m.reindex(s_r.index), s=20, color=BLUE, alpha=.6, edgecolor='white', linewidth=.6, label='Random32 runs')
    ax.scatter(s_h, h_m.reindex(s_h.index), s=50, color=ORANGE, marker='D', edgecolor='white', linewidth=.8, label='Transfer-32 runs')
    bb = np.polyfit(s_r.values, r_m.reindex(s_r.index).values, 1)
    xs = np.linspace(s_r.min(), s_h.max(), 50)
    ax.plot(xs, np.polyval(bb, xs), color=MUTED, lw=1, ls='--', label='Linear fit on Random32')
    ax.axhline(f_m.mean(), color=INK, lw=.8, ls=':')
    ax.text(s_r.min(), f_m.mean() + .003, 'Full-64', fontsize=7, color=INK)
    ax.set_xlabel('Predicted transfer score of the training set\n(H1 model, Risk-IoU units)')
    ax.set_ylabel('Held-out macro Risk-IoU')
    ax.legend(frameon=False, fontsize=7, loc='lower right')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OD, 'fig4_score_vs_actual.' + ext), bbox_inches='tight')
    plt.close(fig)

    # ---------------- Tables ----------------
    f3 = lambda x: '%.3f' % x
    sg = lambda x: '%+.3f' % x
    hn = list(H.index)
    t1 = [['Training set', 'Compositions', 'Risk windows', 'Runs', 'Macro Risk-IoU', 'Event-weighted Risk-IoU', 'Percentile in Random32', 'Δ vs Random32 mean', 'Δ vs Full-64'],
          ['Full-64 (all compositions)', '64', '19,387', '3', '%s ± %s' % (f3(f_m.mean()), f3(f_m.std())), f3(f_e.mean()), '–', sg(f_m.mean() - r_m.mean()), '–'],
          ['Random32 (random half)', '32', '6,000', str(len(r_m)), '%s ± %s' % (f3(r_m.mean()), f3(r_m.std())), f3(r_e.mean()), '–', '–', sg(r_m.mean() - f_m.mean())]]
    for n in hn:
        t1.append(['Transfer-32 (%s)' % n.replace('D3H2_', ''), '32', '6,000', '1', f3(h_m[n]), f3(h_e[n]), '%.0f %%' % ((r_m < h_m[n]).mean() * 100), sg(h_m[n] - r_m.mean()), sg(h_m[n] - f_m.mean())])
    t1.append(['**Transfer-32 mean**', '32', '6,000', str(len(hn)), '**%s**' % f3(h_m.mean()), f3(h_e.mean()), '–', '**%s**' % sg(h_m.mean() - r_m.mean()), sg(h_m.mean() - f_m.mean())])
    t2 = [['Training-set property', 'Random32 mean [min, max]', 'Transfer-32 mean'],
          *[[nm, '%.2f [%.2f, %.2f]' % (FR[c].astype(float).mean(), FR[c].astype(float).min(), FR[c].astype(float).max()), '%.2f' % FH[c].astype(float).mean()]
            for c, nm in [('share_type', 'Share of windows whose object type occurs among the targets'), ('share_static', 'Share of windows with static objects'),
                          ('x_D1any', 'Windows per target sharing its type (thousands)'), ('x_D1+D3', 'Windows per target sharing type + junction (thousands)'),
                          ('k_t', 'Target value pairs seen, mean over targets (0–3)'), ('sc_t', 'Target single values seen, mean over targets (0–3)')]]]
    t3 = [['Check', 'Result'],
          ['Transfer-32 runs above the Random32 90th percentile (%s)' % f3(p90), '%d / %d' % (sum(h_m > p90), len(h_m))],
          ['Pre-registered verdict (rule frozen before training)', {'supported': 'Supported', 'partial': 'Partially supported', 'not_supported': 'Not supported'}.get(res['verdict'], 'pending')],
          ['P(mean of 2 random Random32 runs ≥ Transfer-32 mean)', ('%d / %d pairs' % (int((pm >= h_m.mean()).sum()), len(pm))) + (' (p < %.3f)' % (1 / len(pm)) if p_pair == 0 else ' (p = %.3f)' % p_pair)],
          ['Targets where Transfer-32 beats the Random32 mean', '%d / %d (sign test p = %.3f; Wilcoxon p = %.3f)' % (pos, len(gain), sign_p, wil.pvalue)],
          ['Mean per-target gain [95 % bootstrap CI]', '%s [%s, %s]' % (sg(gain.mean()), sg(res['gain']['ci'][0]), sg(res['gain']['ci'][1]))],
          ['Without the largest-gain target (%s, %d event, gain %s)' % (top, ev[top], sg(gain[top])),
           'Transfer-32 %s vs 90th pct %s; %d / %d above' % (' / '.join(f3(h_m2[n]) for n in hn), f3(p90_2), sum(h_m2 > p90_2), len(hn))],
          ['Event-weighted instead of macro', 'Transfer-32 %s vs Random32 %s vs Full-64 %s' % (f3(h_e.mean()), f3(r_e.mean()), f3(f_e.mean()))],
          ['Run-to-run spread of Transfer-32 (same compositions, ~90 % shared variants)', '%s (Random32 SD %s)' % (f3(h_m.max() - h_m.min()), f3(r_m.std()))],
          ['Transfer score predicts Random32 performance (cross-fitted Spearman ρ)', '%.2f (permutation p %s)' % (res['selector']['rho_cross'], '< .001' if res['selector']['p'] < .001 else '%.3f' % res['selector']['p'])]]
    t4 = [['Held-out composition (type, behaviour, junction)', 'Test events', 'Random32 mean [10–90 %]', 'Transfer-32 mean', 'Full-64', 'Δ Transfer-32 − Random32']]
    for t in gain.sort_values(ascending=False).index:
        q = Y[t]
        t4.append([t.replace('|', ' \\| '), str(ev[t]), '%s [%s, %s]' % (f3(q.mean()), f3(q.quantile(.1)), f3(q.quantile(.9))), f3(H[t].mean()), f3(F.get(t, np.nan)), sg(gain[t])])
    md = lambda tb: '\n'.join(['| ' + ' | '.join(tb[0]) + ' |', '|' + '---|' * len(tb[0])] + ['| ' + ' | '.join(r) + ' |' for r in tb[1:]])
    TT = dict(t1=t1, t2=t2, t3=t3, t4=t4)
    open(os.path.join(OD, 'tables.md'), 'w').write('\n\n'.join('### %s\n\n%s' % (k, md(v)) for k, v in TT.items()))
    tex = lambda tb, cap, lab: ('\\begin{table}[t]\n\\centering\\small\n\\caption{%s}\\label{%s}\n\\begin{tabular}{%s}\n\\toprule\n' % (cap, lab, 'l' + 'r' * (len(tb[0]) - 1)) +
                                ' & '.join(tb[0]) + ' \\\\\n\\midrule\n' + '\n'.join(' & '.join(c.replace('**', '').replace('%', '\\%').replace('\\\\|', '|').replace('≥', '$\\geq$').replace('Δ', '$\\Delta$').replace('ρ', '$\\rho$').replace('±', '$\\pm$').replace('–', '--').replace('−', '$-$') for c in r) + ' \\\\' for r in tb[1:]) +
                                '\n\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    open(os.path.join(OD, 'tables.tex'), 'w').write('\n'.join([tex(t1, 'Transfer-guided vs random training-data selection at a fixed budget.', 'tab:rq3_main'),
                                                               tex(t2, 'What the transfer-guided selection changes in the training set.', 'tab:rq3_set'),
                                                               tex(t3, 'Robustness of the RQ3 result.', 'tab:rq3_robust'),
                                                               tex(t4, 'Per held-out composition results.', 'tab:rq3_target')]))
    json.dump(dict(results=res, tables=TT), open(os.path.join(OD, 'results.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1)[:2500])
    print(md(t2))


if __name__ == '__main__':
    main()
