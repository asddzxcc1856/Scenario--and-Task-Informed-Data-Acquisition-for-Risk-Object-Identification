"""Full-64 vs Random32 vs Transfer-32 on every test split (user 11-24: "need to compare full random transfer").
Per model (last checkpoint, GT boxes):
  held-out      macro Risk-IoU over the 28 compositions no model trained on (record -> event mean -> composition mean)
  in-scope      macro over the test compositions that belong to the 64 trainable scope compositions; for Random32 / Transfer-32 also split
                into compositions the run trained on vs the scope compositions it left out
  all test      macro over every interactive test composition
  good          share of held-out events with Risk-IoU >= 0.5
  false alarm   non-interactive test clips (BPT_testni): per clip share of object-frames with a predicted risk tube, mean over clips (lower = better)
  non-risk FA   interactive test clips: share of non-risk object-frames with a tube
    python paper_compare.py   -> out/d3h/paper/rq3/{fig0_compare.pdf/png, compare.json, compare.md}"""
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import d3t_analyze as A
from capability import P1

TD, OD = A.TD, os.path.join(A.OUT, 'd3h', 'paper', 'rq3')
BLUE, ORANGE, INK, MUTED = '#2a78d6', '#eb6834', '#0b0b0b', '#77756f'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e', 'savefig.dpi': 300})


def load(run):
    d = os.path.join(P1, 'rows_detd3_%s_test' % run)
    if not os.path.exists(os.path.join(d, 'done')):
        return None, None
    x = pd.concat([pd.read_parquet(f, columns=['variant', 'obj_id', 'risk', 'risk_iou', 'pred_vol']) for f in sorted(glob.glob(os.path.join(d, 'chunk_*.parquet')))])
    rec = x[x.risk == 1].groupby(['variant', 'obj_id']).risk_iou.mean().reset_index().rename(columns={'obj_id': 'obj', 'risk_iou': 'riou'})
    nr = x[x.risk != 1]
    fa_int = float((nr.pred_vol > 0).groupby(nr.variant).mean().mean())
    dn = os.path.join(P1, 'rows_detd3ni_%s_test' % run)
    fa_ni = None
    if os.path.exists(os.path.join(dn, 'done')):
        z = pd.concat([pd.read_parquet(f, columns=['variant', 'pred_vol']) for f in sorted(glob.glob(os.path.join(dn, 'chunk_*.parquet')))])
        fa_ni = float((z.pred_vol > 0).groupby(z.variant).mean().mean())
    return rec, dict(fa_int=fa_int, fa_ni=fa_ni)


def macro(t):
    if not len(t):
        return np.nan
    return float(t.groupby(['c', 'event']).riou.mean().groupby('c').mean().mean())


def main():
    D = json.load(open(os.path.join(TD, 'design.json')))
    HO = set(pd.read_csv(os.path.join(TD, 'targets.csv')).target)
    scope = set(json.load(open(os.path.join(A.OUT, 'd3h', 'sampling_config.json')))['scope'])
    rec = pd.read_parquet(os.path.join(A.OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].copy()
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    R = rec[['variant', 'obj', 'event', 'c']]
    groups = [('Full-64', ['D3_FULL_N64', 'D3_FULL_N64_t1', 'D3_FULL_N64_t2'], {c: 1 for c in scope}, 19387)]
    groups.append(('Random32', [r['name'] for r in D['runs']], {r['name']: set(r['selected']) for r in D['runs']}, 6000))
    hd = [json.load(open(os.path.join(TD, 'h2_design.json')))] + [json.load(open(f)) for f in sorted(glob.glob(os.path.join(TD, 'h2_design_*.json')))]
    groups.append(('Transfer-32', [h['run']['name'] for h in hd], {h['run']['name']: set(h['run']['selected']) for h in hd}, 6000))
    rows = []
    for g, runs, sel, win in groups:
        for run in runs:
            r, fa = load(run)
            if r is None:
                continue
            t = R.merge(r, on=['variant', 'obj']).dropna(subset=['riou'])
            S = scope if g == 'Full-64' else sel[run]
            ho = t[t.c.isin(HO)]
            ins = t[t.c.isin(scope)]
            ev = ho.groupby(['c', 'event']).riou.mean()
            rows.append(dict(group=g, run=run, windows=win, held_out=macro(ho), in_scope=macro(ins), in_scope_trained=macro(ins[ins.c.isin(S)]),
                             in_scope_untrained=macro(ins[~ins.c.isin(S)]), all_test=macro(t),
                             static=macro(t[t.c.str.contains('|Static|', regex=False)]), moving=macro(t[~t.c.str.contains('|Static|', regex=False)]), good=float((ev >= .5).mean()), **fa))
    M = pd.DataFrame(rows)
    n_ins = int(R[R.c.isin(scope)].c.nunique())
    n_all = int(R.c.nunique())
    n_st = int(R[R.c.str.contains('|Static|', regex=False)].c.nunique())
    n_mov = n_all - n_st
    met = [('held_out', 'Held-out compositions (28, never trained)', True), ('in_scope_trained', 'Scope compositions the model trained on', True),
           ('in_scope_untrained', 'Scope compositions the model left out', True), ('in_scope', 'All scope test compositions (%d)' % n_ins, True),
           ('all_test', 'All interactive test compositions (%d)' % n_all, True),
           ('moving', 'All test compositions with a moving risk object (%d)' % n_mov, True), ('static', 'All test compositions with a static risk object (%d)' % n_st, True), ('good', 'Held-out events with Risk-IoU ≥ 0.5', True),
           ('fa_ni', 'False alarm, non-interactive clips', False), ('fa_int', 'False alarm, non-risk objects in interactive clips', False)]
    S = {}
    for g, q in M.groupby('group', sort=False):
        S[g] = {k: dict(mean=float(q[k].mean()), sd=float(q[k].std()) if len(q) > 1 else None, min=float(q[k].min()), max=float(q[k].max()), n=int(q[k].notna().sum())) for k, _, _ in met}
        S[g]['runs'] = len(q)
        S[g]['windows'] = int(q.windows.iloc[0])
    # Transfer-32 percentile within Random32 per metric
    pct = {}
    rr = M[M.group == 'Random32']
    for k, _, hib in met:
        v = S['Transfer-32'][k]['mean']
        pct[k] = float(((rr[k] < v) if hib else (rr[k] > v)).mean() * 100)
    json.dump(dict(n_static=n_st, n_moving=n_mov, summary=S, pct=pct, per_run=M.to_dict(orient='records'), n_in_scope=n_ins, n_all=n_all), open(os.path.join(OD, 'compare.json'), 'w'), indent=1)

    # ---- table ----
    f3 = lambda x: '–' if x is None or not np.isfinite(x) else '%.3f' % x
    cell = lambda s: f3(s['mean']) + ('' if s['sd'] is None else ' ± ' + f3(s['sd']))
    tb = [['Test split / metric', 'Full-64', 'Random32', 'Transfer-32', 'Transfer-32 percentile in Random32']]
    tb.append(['Risk windows (compositions)', '19,387 (64)', '6,000 (32)', '6,000 (32)', ''])
    tb.append(['Runs', str(S['Full-64']['runs']), str(S['Random32']['runs']), str(S['Transfer-32']['runs']), ''])
    for k, nm, hib in met:
        tb.append([nm + ('' if hib else ' (lower is better)'), cell(S['Full-64'][k]) if k not in ('in_scope_untrained',) else 'n/a', cell(S['Random32'][k]), cell(S['Transfer-32'][k]), '%.0f %%' % pct[k]])
    md = '\n'.join(['| ' + ' | '.join(tb[0]) + ' |', '|' + '---|' * len(tb[0])] + ['| ' + ' | '.join(r) + ' |' for r in tb[1:]])
    open(os.path.join(OD, 'compare.md'), 'w').write(md)
    json.dump(dict(table=tb), open(os.path.join(OD, 'compare_table.json'), 'w'), ensure_ascii=False)

    # ---- figure: one panel per split ----
    panels = [('held_out', 'Held-out\n(28 never trained)'), ('moving', 'Moving risk object\n(%d test comps)' % n_mov), ('static', 'Static risk object\n(%d test comps)' % n_st),
              ('all_test', 'All interactive\ntest (%d comps)' % n_all), ('fa_ni', 'False alarm,\nnon-interactive ↓')]
    fig, axs = plt.subplots(1, len(panels), figsize=(7.4, 3.0), sharey=False)
    col = {'Full-64': INK, 'Random32': BLUE, 'Transfer-32': ORANGE}
    mk = {'Full-64': 's', 'Random32': 'o', 'Transfer-32': 'D'}
    rng = np.random.default_rng(0)
    for ax, (k, ttl) in zip(axs, panels):
        for i, g in enumerate(['Full-64', 'Random32', 'Transfer-32']):
            v = M[M.group == g][k].dropna()
            if not len(v):
                ax.text(i, np.nan, '')
                continue
            ax.scatter(i + rng.uniform(-.13, .13, len(v)), v, s=14 if g == 'Random32' else 30, color=col[g], marker=mk[g], alpha=.55 if g == 'Random32' else .95,
                       edgecolor='white', linewidth=.5, zorder=3)
            ax.plot([i - .28, i + .28], [v.mean(), v.mean()], color=col[g], lw=2.2, zorder=4)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(['Full-64', 'Random32', 'Transfer-32'], fontsize=7, rotation=40, ha='right')
        if k != 'fa_ni':
            ax.set_ylim(0, .46)
        ax.set_xlim(-.6, 2.6)
        ax.set_title(ttl, fontsize=8)
        ax.grid(axis='y', color='#ebeae6', lw=.8)
        ax.set_axisbelow(True)
    axs[0].set_ylabel('Macro Risk-IoU (higher is better)')
    for ax in axs[1:-1]:
        ax.set_yticklabels([])
    axs[-1].set_ylabel('Frames with a tube')
    fig.tight_layout(w_pad=.6)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(OD, 'fig0_compare.' + ext), bbox_inches='tight')
    plt.close(fig)
    print(md)


if __name__ == '__main__':
    main()
