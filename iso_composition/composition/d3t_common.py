"""Common transfer phenomenon per sharing pattern (user 11-23: one table saying under which D1-D3 dimension / combination the learned
transfer ability shows up, shared by the targets; no need to talk about data amounts).  Exploratory, D3T runs with a finished dump.

Per pattern M (training compositions that share exactly the dimensions in M with the held-out target):
  pooled     from results.json (pre-registered H1 fit): direction and BH p, macro / event-weighted / without the leak target
  effect     typical within-target change of Risk-IoU = beta_M x mean within-target SD of x_M (how much Risk-IoU moves between the D3T
             models for one target because of this kind of shared data; Risk-IoU units)
  targets    per target, OLS over the runs of y on all six x_M -> share of targets with a positive coefficient (how common the phenomenon is
             across targets), sign test p
  values     sub-items (pattern M, shared value v) from d3t_rank.json cells with BH p < 0.05 (which concrete types / behaviours / junctions)
    python d3t_common.py   -> out/d3h/transfer/d3t_common.json"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

import d3t_analyze as A

TD = A.TD
EX = {'D1': 'Truck｜Right｜T-junction', 'D2': 'Adult｜Left｜T-junction', 'D3': 'Bicyclist｜Right｜Crossroad',
      'D1+D2': 'Truck｜Left｜T-junction', 'D1+D3': 'Truck｜Right｜Crossroad', 'D2+D3': 'Adult｜Left｜Crossroad'}
MEANING = {'D1': '只有類型相同', 'D2': '只有行為相同', 'D3': '只有路口相同', 'D1+D2': '類型＋行為相同', 'D1+D3': '類型＋路口相同', 'D2+D3': '行為＋路口相同'}


def table():
    D = json.load(open(os.path.join(TD, 'design.json')))
    tg = pd.read_csv(os.path.join(TD, 'targets.csv'))
    X = []
    for r in D['runs']:
        used = {tuple(c.split('|')): x for c, x in r['used_compositions'].items()}
        for t in tg.target:
            tt = tuple(t.split('|'))
            row = dict(run=r['name'], pair=r['pair'], target=t, **{p: 0.0 for p in A.PATS})
            for c, x in used.items():
                m = A.shared(c, tt)
                if m:
                    row[m] += x / 1000
            X.append(row)
    X = pd.DataFrame(X)
    rec = pd.read_parquet(os.path.join(A.OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].copy()
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    T = rec[rec.c.isin(set(X.target))][['variant', 'obj', 'event', 'c']]
    return X.merge(A.outcomes(D['runs'], T), on=['run', 'target'])


def main():
    R = json.load(open(os.path.join(TD, 'results.json')))
    K = json.load(open(os.path.join(TD, 'd3t_rank.json')))
    L = table()
    sd = {p: float(L.groupby('target')[p].std().mean()) for p in A.PATS}
    sign = {p: [] for p in A.PATS}
    for t, g in L.groupby('target'):
        Z = g[A.PATS].to_numpy(float)
        keep = Z.std(0) > 0
        b = np.linalg.lstsq(np.c_[np.ones(len(g)), Z[:, keep]], g.y.to_numpy(), rcond=None)[0][1:]
        for p, bb in zip([p for p, k in zip(A.PATS, keep) if k], b):
            sign[p].append(float(bb))
    m, ew, nl = R['main']['macro'], R['main']['event_weighted'], R['sensitivity_no_leak_target']['macro']
    rows = []
    for i, p in enumerate(A.PATS):
        s = np.array(sign[p])
        pos = int((s > 0).sum())
        sig = lambda f: f['p_bh'][i] is not None and f['p_bh'][i] < .05 and f['beta'][i] > 0
        cells = [dict(value=c['value'], targets=c['targets'], events=c['events'], effect=c.get('typical_effect'), p_bh=c['simple_p_bh'], beta=c['simple_beta'])
                 for c in K['cells'] if c['pattern'] == p and c.get('simple_p_bh') is not None and c['simple_p_bh'] < .05]
        rows.append(dict(pattern=p, meaning=MEANING[p], example=EX[p], effect=float(m['beta'][i] * sd[p]),
                         effect_lo=float(m['ci_lo'][i] * sd[p]), effect_hi=float(m['ci_hi'][i] * sd[p]), p_bh=m['p_bh'][i],
                         macro_sig=sig(m), event_sig=ew['p'][i] < .05 and ew['beta'][i] > 0, noleak_sig=nl['p_bh'][i] < .05 and nl['beta'][i] > 0,
                         event_effect=float(ew['beta'][i] * sd[p]), noleak_effect=float(nl['beta'][i] * sd[p]),
                         targets=len(s), targets_pos=pos, sign_p=float(stats.binomtest(pos, len(s), .5).pvalue) if len(s) and hasattr(stats, 'binomtest') else float(stats.binom_test(pos, len(s), .5)),
                         cells=sorted(cells, key=lambda c: -(c['beta'] or 0))))
    out = dict(runs=R['runs_done'], runs_total=R['runs_total'], pairs=R['pairs_complete'], rows=rows)
    json.dump(out, open(os.path.join(TD, 'd3t_common.json'), 'w'), indent=1)
    for r in rows:
        print('%-6s effect %+.3f [%+.3f,%+.3f] pBH %.4f  ev %s noleak %s  targets+ %d/%d (p %.3f)  cells %s' % (
            r['pattern'], r['effect'], r['effect_lo'], r['effect_hi'], r['p_bh'], r['event_sig'], r['noleak_sig'], r['targets_pos'], r['targets'], r['sign_p'], [c['value'] for c in r['cells']]))


if __name__ == '__main__':
    main()
