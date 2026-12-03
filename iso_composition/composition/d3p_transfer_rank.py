"""Who transfers better, broken into sub-items (user 11-19: "應該是要去比較誰的tansfer能力比較好 然後把它拆成細項來看"; asked: both).
EXPLORATORY like d3p_transfer.py (same 14 Phase 2A runs; worded as learned transfer ability).

A  models   per model: held-out Risk-IoU minus Full-64 (seed mean), overall and per sub-item cell (pattern M, shared value v) = the held-out
            targets with value v on M; next to it the model's shared windows for those targets (x_M, per 1k) and Full-64's.
            95 % interval = paired bootstrap, targets of the cell then events within each (same draws for every model).
            Fair ranking = within the same N (same number of compositions).
            11-19 (user: add training counts / total so data amount and composition imbalance can be judged): every row carries the
            shared windows, the run's total risk windows and their share; per model the composition imbalance of its training windows
            (compositions, largest share, Gini, effective number exp(entropy), evenness = effective / compositions).
            11-19 (user: add the evenness of the training compositions to every transfer observation): per (model, target, pattern) also
            the evenness of the source compositions that share that pattern with the target (needs >= 2 sources), averaged per cell /
            pattern; per source the mean evenness of the training sets that include it; factors (d) model evenness and (e) shared-source
            evenness as covariates.
            11-20 (user: D3T must consider Single-Condition and Pairwise coverage): per model SC / PC (d3p_transfer.build) and per row the
            share of the cell's targets whose shared value (pair) occurs in training; factors (a) adds SC / PC; (f) coverage vs amount:
            within-target R2 of coverage indicators (value seen per dimension, pair seen per pair) vs windows per pattern vs both, with the
            indicator coefficients; (g) k_t (pairs seen, 0-3) and sc_t (values seen, 0-3) per target, alone and with the windows.
B  sources  which kind of shared data transfers best:
            pattern  gamma_M from d3p_transfer.py model B (gain per 1k windows over unrelated windows)
            cell     gamma per cell from d3p_transfer_cells.py
            source   per source composition s and per pattern M it shares with its targets: y ~ x_s + total on those targets
                     (target fixed effects, clustered by training set); supported = s in >= 3 and out of >= 3 training sets, >= 2 targets,
                     >= 3 test events
F  factors  is data amount / imbalance the key?  (a) 12 models: overall delta vs data ratio and imbalance (Pearson, partial on data
            ratio); (b) run x target, target fixed effects, clustered: total only / absolute x_M + total / share_M = x_M / total + total,
            within-target R2 compared; (c) imbalance inside the shared data: y ~ shared windows + concentration (largest source share of
            the target's shared windows) + total
    python d3p_transfer_rank.py   -> out/d3h/transfer/phase2a_rank.json, phase2a_rank_models.csv, phase2a_rank_sources.csv"""
import glob
import json
import os

import numpy as np
import pandas as pd

from capability import P1
from d3p_transfer import PFX, SET, build, not_ready, ready
from d3t_analyze import PATS, TD, bh, fit

IDX = {'D1': (0,), 'D2': (1,), 'D3': (2,), 'D1+D2': (0, 1), 'D1+D3': (0, 2), 'D2+D3': (1, 2)}
FULL = ['D3_FULL_N64', 'D3_FULL_N64_t1', 'D3_FULL_N64_t2']
NB = 1000


def event_means(run, T):
    d = os.path.join(P1, 'rows_detd3_%s_test' % run)
    x = pd.concat([pd.read_parquet(f, columns=['variant', 'obj_id', 'risk', 'risk_iou']) for f in sorted(glob.glob(os.path.join(d, 'chunk_*.parquet')))])
    s = x[x.risk == 1].groupby(['variant', 'obj_id']).risk_iou.mean().reset_index().rename(columns={'obj_id': 'obj', 'risk_iou': 'riou'})
    return T.merge(s, on=['variant', 'obj']).dropna(subset=['riou']).groupby(['c', 'event']).riou.mean()


def cells(HO):
    for m in PATS:
        for v in sorted({tuple(t.split('|')[k] for k in IDX[m]) for t in HO}):
            yield m, ' · '.join(v), [t for t in HO if tuple(t.split('|')[k] for k in IDX[m]) == v]


def main():
    HO, runs, U, X, L, w_of = build()
    if not ready(L):
        return not_ready(L, 'rank.json')
    if SET == 'd3t':
        L = L[L.pair.isin(L.groupby('pair').run.nunique().loc[lambda s: s == 2].index)]
    done = sorted(L.run.unique())
    pil = [r for r in runs if r['name'] in done and r['name'] not in FULL]
    import d3p_transfer
    rec = pd.read_parquet(os.path.join(d3p_transfer.OUT, 'bpt', 'records.parquet'))
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    T = rec[(rec.cs_split == 'test') & rec.c.isin(HO)][['variant', 'obj', 'event', 'c']]
    E = {r: event_means(r, T) for r in sorted(set(done) | set(FULL))}
    ref = pd.concat([E[f] for f in FULL], axis=1).mean(axis=1)
    ev = {t: sorted(ref.loc[t].index) for t in HO}
    rng = np.random.default_rng(0)
    # ---- A: models x cells
    allcells = [('all', 'all held-out', HO)] + list(cells(HO))
    draws = {}
    for m, v, tg in allcells:
        draws[(m, v)] = [[(tg[i], list(rng.choice(ev[tg[i]], len(ev[tg[i]])))) for i in rng.choice(len(tg), len(tg))] for _ in range(NB)]
    xf = X[X.run == 'D3_FULL_N64'].set_index('target')
    cw = U.drop_duplicates(['run', 'source']).groupby('run')
    imb = {}
    for rn, g in cw:
        w_ = np.sort(g.x.to_numpy())
        q = w_ / w_.sum()
        n = len(q)
        gini = float((2 * np.arange(1, n + 1) - n - 1).dot(w_) / (n * w_.sum()))
        eff = float(np.exp(-(q * np.log(q)).sum()))
        imb[rn] = dict(compositions=n, max_share=float(q.max()), gini=gini, effective_n=eff, evenness=eff / n)
    def evs(x):
        x = np.asarray(x, float)
        x = x[x > 0]
        if len(x) < 2:
            return len(x), None
        q = x / x.sum()
        return len(x), float(np.exp(-(q * np.log(q)).sum()) / len(x))
    SE = {}
    for (rn, t, m), g in U[U.pattern != 'none'].groupby(['run', 'target', 'pattern']):
        SE[(rn, t, m)] = evs(g.x)
    for (rn, t), g in U[U.pattern != 'none'].groupby(['run', 'target']):
        SE[(rn, t, 'shared')] = evs(g.x)
    sev = lambda rn, ts, m: [SE.get((rn, t, m), (0, None)) for t in ts]
    mean_ = lambda v: float(np.mean(v)) if len(v) else None
    COV = {'D1': 'cov_D1', 'D2': 'cov_D2', 'D3': 'cov_D3', 'D1+D2': 'cov_D1D2', 'D1+D3': 'cov_D1D3', 'D2+D3': 'cov_D2D3'}
    A = []
    for r in pil:
        d = (E[r['name']] - ref).to_dict()
        xr = X[X.run == r['name']].set_index('target')
        for m, v, tg in allcells:
            ok = [t for t in tg if all((t, e) in d for e in ev[t])]
            if not ok:
                continue
            est = float(np.mean([np.mean([d[(t, e)] for e in ev[t]]) for t in ok]))
            bs = [np.mean([np.mean([d[(t, e)] for e in es]) for t, es in dr if t in ok]) for dr in draws[(m, v)] if any(t in ok for t, _ in dr)]
            col = m if m != 'all' else 'total'
            A.append(dict(model=r['name'], strategy=r['strategy'], N=r['N'], data_ratio=round(r['risk_windows'] / 19387, 3), pattern=m, cell=v,
                          targets=len(ok), events=int(sum(len(ev[t]) for t in ok)), delta=est,
                          lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                          shared_k=float(xr.loc[ok, col].mean()), full_shared_k=float(xf.loc[ok, col].mean()),
                          total_k=float(xr.loc[ok, 'total'].mean()), full_total_k=float(xf.loc[ok, 'total'].mean()),
                          share=float((xr.loc[ok, col] / xr.loc[ok, 'total']).mean()), full_share=float((xf.loc[ok, col] / xf.loc[ok, 'total']).mean()),
                          shared_sources=mean_([a for a, _ in sev(r['name'], ok, m if m != 'all' else 'shared')]),
                          shared_evenness=mean_([b for _, b in sev(r['name'], ok, m if m != 'all' else 'shared') if b is not None]),
                          full_shared_evenness=mean_([b for _, b in sev('D3_FULL_N64', ok, m if m != 'all' else 'shared') if b is not None]),
                          SC=r['SC'], PC=r['PC'], held_SC=r['held_SC'], held_PC=r['held_PC'], held_SC_set=r['held_SC_set'], held_PC_set=r['held_PC_set'],
                          held_k=[r['held_k%d_calc' % k] for k in range(4)],
                          covered=float(xr.loc[ok, COV[m]].mean()) if m != 'all' else None, full_covered=float(xf.loc[ok, COV[m]].mean()) if m != 'all' else None,
                          target_sc=float(xr.loc[ok, 'sc_t'].mean() / 3), target_pc=float(xr.loc[ok, 'k_t'].mean() / 3),
                          **(imb[r['name']] if m == 'all' else {})))
    A = pd.DataFrame(A)
    A['supported'] = (A.pattern == 'all') | ((A.targets >= 2) & (A.events >= 3))
    A['rank_in_N'] = A.groupby(['N', 'pattern', 'cell']).delta.rank(ascending=False).astype(int)
    A.to_csv(os.path.join(TD, PFX + 'rank_models.csv'), index=False)
    # ---- B: pattern, cell, source
    P = json.load(open(os.path.join(TD, PFX + 'transfer.json')))['all']['macro']['B']
    Lp = L[~L.run.isin(FULL)]
    pat = sorted([dict(pattern=p, gamma=P['beta'][i], lo=P['ci_lo'][i], hi=P['ci_hi'][i], p_bh=P['p_bh'][i], shared_k=float(Lp[p].mean()),
                       total_k=float(Lp.total.mean()), share=float((Lp[p] / Lp.total).mean()), full_shared_k=float(xf[p].mean()),
                       full_share=float((xf[p] / xf.total).mean()),
                       shared_evenness=mean_([b for rn in Lp.run.unique() for _, b in sev(rn, HO, p) if b is not None]),
                       full_shared_evenness=mean_([b for _, b in sev('D3_FULL_N64', HO, p) if b is not None])) for i, p in enumerate(PATS)], key=lambda z: -z['gamma'])
    C = pd.read_csv(os.path.join(TD, PFX + 'cells.csv'))
    cel = C[C.supported].sort_values('simple_beta', ascending=False)[['pattern', 'value', 'targets', 'events', 'simple_beta', 'simple_ci_lo',
                                                                    'simple_ci_hi', 'simple_p_bh', 'typical_effect']].to_dict('records')
    for z in cel:
        tg = [t for t in HO if tuple(t.split('|')[k] for k in IDX[z['pattern']]) == tuple(z['value'].split(' · '))]
        g = Lp[Lp.target.isin(tg)]
        z.update(shared_k=float(g[z['pattern']].mean()), total_k=float(g.total.mean()), share=float((g[z['pattern']] / g.total).mean()),
                 full_shared_k=float(xf.loc[tg, z['pattern']].mean()), full_share=float((xf.loc[tg, z['pattern']] / xf.loc[tg, 'total']).mean()),
                 shared_sources=mean_([a for rn in Lp.run.unique() for a, _ in sev(rn, tg, z['pattern'])]),
                 shared_evenness=mean_([b for rn in Lp.run.unique() for _, b in sev(rn, tg, z['pattern']) if b is not None]),
                 full_shared_evenness=mean_([b for _, b in sev('D3_FULL_N64', tg, z['pattern']) if b is not None]))
    S = []
    designs = L.groupby('trainset').run.first().tolist()
    for (s, m), u in U[U.pattern != 'none'].groupby(['source', 'pattern']):
        tg = sorted(u.target.unique())
        g = L[L.target.isin(tg)].copy()
        xs = u.groupby(['run', 'target']).x.sum()
        g['x'] = [xs.get((a, b), 0.0) for a, b in zip(g.run, g.target)]
        inc = (g[g.run.isin(designs)].groupby('run').x.max() > 0)
        row = dict(source=s, pattern=m, targets=len(tg), events=int(sum(w_of.get(t, 0) for t in tg)), in_sets=int(inc.sum()),
                   out_sets=int((~inc).sum()), windows_k=float(u.x.max()))
        tin = L[L.run.isin(inc[inc].index)].groupby('run').total.first()
        row.update(total_k_in=float(tin.mean()), share_in=float(row['windows_k'] / tin.mean()), full_share=float(row['windows_k'] / xf.total.iloc[0]),
                   source_rank=0, evenness_in=mean_([imb[rn]['evenness'] for rn in inc[inc].index]),
                   evenness_out=mean_([imb[rn]['evenness'] for rn in inc[~inc].index]))
        row['supported'] = row['in_sets'] >= 3 and row['out_sets'] >= 3 and row['targets'] >= 2 and row['events'] >= 3
        if row['in_sets'] >= 1 and row['out_sets'] >= 1:
            f = fit(g, cols=['x', 'total'])
            row.update(gamma=f['beta'][0], lo=f['ci_lo'][0], hi=f['ci_hi'][0], p=f['p'][0])
            row['effect_full_source'] = row['gamma'] * row['windows_k'] if row['gamma'] is not None else None
        S.append(row)
    S = pd.DataFrame(S)
    su = S.drop_duplicates('source').set_index('source').full_share.rank(ascending=False, method='min').astype(int)
    S['source_rank'] = S.source.map(su)
    S['sources_total'] = len(su)
    sp = S.supported & S.p.notna()
    S.loc[sp, 'p_bh'] = bh(S.loc[sp, 'p'].tolist())
    S = S.sort_values('effect_full_source', ascending=False)
    S.to_csv(os.path.join(TD, PFX + 'rank_sources.csv'), index=False)
    # ---- F: is data amount / imbalance the key factor?
    ov = A[A.pattern == 'all'].copy()
    fac = dict(models=[])
    for c in ('data_ratio', 'SC', 'PC', 'held_SC', 'held_PC', 'held_SC_set', 'held_PC_set', 'effective_n', 'evenness', 'max_share', 'gini'):
        if ov[c].std() < 1e-3:          # D3T: data ratio is fixed by design
            fac['models'].append(dict(factor=c, r=None, partial_r_given_data_ratio=None))
            continue
        r_ = float(np.corrcoef(ov[c], ov.delta)[0, 1])
        if c != 'data_ratio' and ov.data_ratio.std() >= 1e-3:
            ra = np.polyfit(ov.data_ratio, ov.delta, 1); rb = np.polyfit(ov.data_ratio, ov[c], 1)
            pr = float(np.corrcoef(ov.delta - np.polyval(ra, ov.data_ratio), ov[c] - np.polyval(rb, ov.data_ratio))[0, 1])
        else:
            pr = None
        fac['models'].append(dict(factor=c, r=r_, partial_r_given_data_ratio=pr))
    Lw = L.copy()
    for p in PATS:
        Lw['s_' + p] = Lw[p] / Lw.total * 10          # share in units of 10 percentage points
    sh = U[U.pattern != 'none'].groupby(['run', 'target']).x
    Lw = Lw.merge((sh.max() / sh.sum()).rename('conc').reset_index(), on=['run', 'target'], how='left').fillna({'conc': 0})
    Lw['shared'] = Lw[PATS].sum(axis=1)

    def r2(cols):
        dm = lambda a: a - a.groupby(Lw.target).transform('mean')
        Xd, yd = dm(Lw[cols]).to_numpy(), dm(Lw.y).to_numpy()
        b = np.linalg.lstsq(Xd, yd, rcond=None)[0]
        return float(1 - ((yd - Xd @ b) ** 2).sum() / (yd ** 2).sum())
    fac['fit'] = [dict(model=nm, cols=cols, within_r2=r2(cols)) for nm, cols in (('total only', ['total']), ('absolute x_M + total', PATS + ['total']),
                                                                                ('share_M + total', ['s_' + p for p in PATS] + ['total']))]
    f = fit(Lw, cols=['s_' + p for p in PATS] + ['total'])
    fac['share_gamma'] = [dict(pattern=p, gamma_per_10pp=f['beta'][i], lo=f['ci_lo'][i], hi=f['ci_hi'][i], p=f['p'][i]) for i, p in enumerate(PATS)]
    f = fit(Lw, cols=['shared', 'conc', 'total'])
    fac['concentration'] = dict(shared_per_1k=dict(b=f['beta'][0], lo=f['ci_lo'][0], hi=f['ci_hi'][0], p=f['p'][0]),
                                conc=dict(b=f['beta'][1], lo=f['ci_lo'][1], hi=f['ci_hi'][1], p=f['p'][1]),
                                conc_mean=float(Lw.conc.mean()), conc_sd_within=float((Lw.conc - Lw.groupby('target').conc.transform('mean')).std()))
    Lw['run_evenness'] = Lw.run.map(lambda rn: imb[rn]['evenness'] * 10)        # per 0.1 evenness
    f = fit(Lw, cols=PATS + ['total', 'run_evenness'])
    fac['model_evenness'] = dict(b=f['beta'][7], lo=f['ci_lo'][7], hi=f['ci_hi'][7], p=f['p'][7],
                                 patterns=[dict(pattern=p, b=f['beta'][i], lo=f['ci_lo'][i], hi=f['ci_hi'][i]) for i, p in enumerate(PATS)],
                                 within_r2=r2(PATS + ['total', 'run_evenness']))
    CI = list(COV.values())
    fac['coverage_vs_amount'] = [dict(model=nm, within_r2=r2(cols)) for nm, cols in (('coverage indicators + total', CI + ['total']),
                                                                                     ('windows per pattern + total', PATS + ['total']),
                                                                                     ('both', CI + PATS + ['total']))]
    f = fit(Lw, cols=CI + ['total'])
    fac['coverage_coef'] = [dict(item=c, b=f['beta'][i], lo=f['ci_lo'][i], hi=f['ci_hi'][i], p=f['p'][i],
                                 varies_targets=int((Lw.groupby('target')[c].std().fillna(0) > 0).sum())) for i, c in enumerate(CI)]
    fac['k_t'] = {}
    for nm, cols in (('k_t + total', ['k_t', 'total']), ('k_t + windows + total', ['k_t'] + PATS + ['total']), ('sc_t + total', ['sc_t', 'total']),
                     ('sc_t + k_t + total', ['sc_t', 'k_t', 'total'])):
        f = fit(Lw, cols=cols)
        fac['k_t'][nm] = {c: dict(b=f['beta'][i], lo=f['ci_lo'][i], hi=f['ci_hi'][i], p=f['p'][i]) for i, c in enumerate(cols) if c in ('k_t', 'sc_t')}
    fac['k_t_dist'] = {str(k): int(v) for k, v in Lw.k_t.value_counts().sort_index().items()}
    fac['sc_t_dist'] = {str(k): int(v) for k, v in Lw.sc_t.value_counts().sort_index().items()}
    Lw['sh_even'] = [SE.get((a, b, 'shared'), (0, None))[1] for a, b in zip(Lw.run, Lw.target)]
    Le = Lw[Lw.sh_even.notna()].copy()
    Le['sh_even'] = Le.sh_even.astype(float) * 10
    f = fit(Le, cols=['shared', 'sh_even', 'total'])
    fac['shared_evenness'] = dict(b=f['beta'][1], lo=f['ci_lo'][1], hi=f['ci_hi'][1], p=f['p'][1], shared=dict(b=f['beta'][0], lo=f['ci_lo'][0], hi=f['ci_hi'][0]),
                                  mean=float(Le.sh_even.mean() / 10), sd_within=float((Le.sh_even - Le.groupby('target').sh_even.transform('mean')).std() / 10), rows=len(Le))
    json.dump(dict(ready=True, set=SET, clusters=int(L.pair.nunique()), models_n=len(pil), exploratory=True, runs=done, factors=fac, models=A.astype(object).where(A.notna(), None).to_dict('records'), patterns=pat, cells=cel,
                   sources=S.astype(object).where(S.notna(), None).to_dict('records')), open(os.path.join(TD, PFX + 'rank.json'), 'w'), indent=1)
    pd.set_option('display.width', 250)
    print('== F', json.dumps(fac, indent=0)[:3000])
    print(ov[['model', 'data_ratio', 'delta', 'compositions', 'max_share', 'gini', 'effective_n', 'evenness']].round(3).to_string(index=False))
    print('== A overall')
    print(A[A.pattern == 'all'].sort_values(['N', 'delta'], ascending=[True, False])[['model', 'data_ratio', 'delta', 'lo', 'hi', 'rank_in_N']].round(3).to_string(index=False))
    print('== A cells (supported), delta by model')
    q = A[A.supported & (A.pattern != 'all')].pivot_table(index=['pattern', 'cell'], columns='model', values='delta').round(3)
    print(q.to_string())
    print('== A cells shared windows (k) by model')
    print(A[A.supported & (A.pattern != 'all')].pivot_table(index=['pattern', 'cell'], columns='model', values='shared_k').round(2).to_string())
    print('== B patterns', [(z['pattern'], round(z['gamma'], 3)) for z in pat])
    print('== B sources (supported)')
    print(S[S.supported][['source', 'pattern', 'targets', 'events', 'in_sets', 'out_sets', 'windows_k', 'gamma', 'lo', 'hi', 'p_bh', 'effect_full_source']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
