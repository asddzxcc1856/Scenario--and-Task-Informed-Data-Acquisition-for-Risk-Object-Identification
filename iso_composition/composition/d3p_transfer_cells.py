"""Phase 2A transfer, broken down inside each shared pattern (user 11-19: "把D1 D2 D3 D1+D2 D1+D3 D2+D3再去細分內部的所有情況").
EXPLORATORY like d3p_transfer.py (same runs, outcome, exposure; worded as learned transfer ability).

Cell = (pattern M, shared value(s) v), e.g. D1 = Bicyclist, D1+D3 = (Truck, Y-junction).  For a target t the shared values on M are t's
own values, so a cell holds the targets with value v on M, and x_cell[r,t] = run r's windows (per 1k) from sources sharing exactly M with t.
Per cell, on its targets only (target fixed effects, standard errors clustered by training set, t with clusters-1 df):
  simple    y ~ x_cell + total                       gamma = gain of these windows over the same amount of unrelated windows
  adjusted  y ~ x_cell + x_other_shared + total      also holds the target's windows of the other 5 patterns fixed
BH over all estimable cells (simple).  supported = >= 2 targets, >= 3 test events, within-target exposure sd >= 100 windows (else a
slope is extrapolated from a few dozen windows of variation and is not read).  Not estimable: x_cell constant across runs within every target of the cell.
Source level: per cell, every source composition that feeds it with its windows range over runs (who is behind the cell).
    python d3p_transfer_cells.py   -> out/d3h/transfer/phase2a_cells.json, phase2a_cells.csv"""
import json
import os

import numpy as np
import pandas as pd

from d3p_transfer import PFX, SET, build, not_ready, ready
from d3t_analyze import PATS, LEAK, TD, bh, fit

IDX = {'D1': (0,), 'D2': (1,), 'D3': (2,), 'D1+D2': (0, 1), 'D1+D3': (0, 2), 'D2+D3': (1, 2)}


def main():
    HO, runs, U, X, L, w_of = build()
    if not ready(L):
        return not_ready(L, 'cells.json')
    if SET == 'd3t':
        L = L[L.pair.isin(L.groupby('pair').run.nunique().loc[lambda s: s == 2].index)]
    L['pair'] = L['pair'].astype(str)
    rows, src = [], {}
    for m in PATS:
        vals = sorted({tuple(t.split('|')[k] for k in IDX[m]) for t in HO})
        for v in vals:
            tg = [t for t in HO if tuple(t.split('|')[k] for k in IDX[m]) == v]
            g = L[L.target.isin(tg)].copy()
            g['x'] = g[m]
            g['other'] = g[[p for p in PATS if p != m]].sum(axis=1)
            sd = (g.x - g.groupby('target').x.transform('mean')).std()
            row = dict(pattern=m, value=' · '.join(v), targets=len(tg), events=int(sum(w_of.get(t, 0) for t in tg)),
                       target_list=tg, x_mean=float(g.x.mean()), x_within_sd=float(sd), leak_target=LEAK in tg,
                       estimable=bool(sd > 1e-9) and g.pair.nunique() >= 4 and not (m == 'D1' and v == ('Fire truck',)))
            if row['estimable']:
                for nm, cols in (('simple', ['x', 'total']), ('adjusted', ['x', 'other', 'total'])):
                    f = fit(g, cols=cols)
                    row.update({nm + '_' + k: f[k][0] for k in ('beta', 'ci_lo', 'ci_hi', 'p')})
            rows.append(row)
            u = U[U.target.isin(tg) & (U.pattern == m)]
            src['%s = %s' % (m, row['value'])] = [] if u.empty else (u.groupby(['source', 'run']).x.max().unstack(fill_value=0).T.reindex(L.run.unique(), fill_value=0)
                                                  .agg(['min', 'max', 'mean']).T.round(3).sort_values('mean', ascending=False).reset_index().to_dict('records'))
    R = pd.DataFrame(rows)
    for nm in ('simple', 'adjusted'):
        for k in ('beta', 'ci_lo', 'ci_hi', 'p'):
            if nm + '_' + k not in R:
                R[nm + '_' + k] = np.nan
    R['supported'] = R.estimable & (R.targets >= 2) & (R.events >= 3) & (R.x_within_sd >= 0.1)
    R['typical_effect'] = R.simple_beta * R.x_within_sd
    est = R.estimable & R.simple_p.notna()
    R.loc[est, 'simple_p_bh'] = bh(R.loc[est, 'simple_p'].tolist())
    R.drop(columns='target_list').to_csv(os.path.join(TD, PFX + 'cells.csv'), index=False)
    json.dump(dict(ready=True, set=SET, exploratory=True, runs=sorted(L.run.unique()), clusters=int(L.pair.nunique()), cells=R.astype(object).where(R.notna(), None).to_dict('records'), sources=src),
              open(os.path.join(TD, PFX + 'cells.json'), 'w'), indent=1, default=lambda o: None if isinstance(o, float) and np.isnan(o) else o)
    pd.set_option('display.width', 250)
    q = R[R.supported][['pattern', 'value', 'targets', 'events', 'x_within_sd', 'typical_effect', 'simple_beta', 'simple_ci_lo', 'simple_ci_hi', 'simple_p_bh',
           'adjusted_beta', 'adjusted_ci_lo', 'adjusted_ci_hi']]
    print(q.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
