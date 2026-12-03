"""Transfer experiment (user 11-17: "幫我安排但是要先給我看可以transfer的所有組合列表它們所對照的訓練組合和測試組合"), design only -- nothing
is trained or queued here.

Targets  = the fixed 28 held-out compositions (never trained by any run; test = their test-split events, BPT_test).
Sources  = the 64 scope compositions (training split).  A (source, target) pair can transfer when they share >= 1 dimension;
           pattern M = the shared set: D1 / D2 / D3 (one shared) or D1+D2 / D1+D3 / D2+D3 (two shared); 3 shared cannot happen (target
           held out).
Random-subset (exposure) design, replacing single-source E1/E2 (infeasible: median composition 136 windows):
  40 runs = 20 fold-over pairs: run 2i picks a random half (32) of the 64 sources, run 2i+1 the other half, so every source is in
  exactly 20 runs; eligible variants = training variants whose risk objects all belong to the selected half (mixed rule as d3);
  shuffled (seeded) and taken while the total stays <= the budget B, so every run has ~B risk windows.
  Per (run, target): windows of the run from sources of each pattern M -> regress held-out Risk-IoU on them (target fixed effects).
    python d3_transfer.py   -> out/d3h/transfer/{pairs.csv, targets.csv, design.json}"""
import itertools
import json
import os
import random

import numpy as np
import pandas as pd

from bpt_space import where_map
from diversity import OUT

D3 = os.path.join(OUT, 'd3h')
TD = os.path.join(D3, 'transfer')
RUNS, BUDGET, SEED0 = 40, 6000, 70000
CAP = int(os.environ.get('D3T_CAP', 750))   # max risk windows per composition in a run (0 = none; 750 chosen 11-17: max share 13 %); user 11-17: no composition may dominate
PATS = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]
PN = {p: '+'.join('D%d' % (k + 1) for k in p) for p in PATS}
NI_WIN, REF_WIN, REF_H = 10974, 12769, 5.1


def shared(a, b):
    return tuple(k for k in range(3) if a[k] == b[k])


def main():
    os.makedirs(TD, exist_ok=True)
    S = json.load(open(os.path.join(D3, 'summary.json')))
    cfg = json.load(open(os.path.join(D3, 'sampling_config.json')))
    scope = [tuple(c.split('|')) for c in cfg['scope']]
    HO = [tuple(c.split('|')) for c in S['holdout']['fixed']]
    d = pd.read_parquet(os.path.join(OUT, 'bpt', 'records.parquet'))
    d['c'] = list(zip(d.type, d.behaviour, d.junction))
    tr, te = d[d.cs_split == 'train'], d[d.cs_split == 'test']
    w = where_map()
    tv = tr.groupby('variant').agg(cs=('c', lambda x: frozenset(x)), event=('event', 'first'))
    tv = tv[tv.cs.apply(lambda q: q <= set(scope))]
    tv['win'] = [len(os.listdir(os.path.join(w[v], 'rgb_front'))) - 2 for v in tv.index]
    sw = {c: int(tv[tv.cs == frozenset([c])].win.sum()) for c in scope}
    se = {c: int(tv[tv.cs.apply(lambda q: c in q)].event.nunique()) for c in scope}
    tev = te.groupby('c').event.nunique().to_dict()
    trec = te.groupby('c').size().to_dict()
    # every transferable (source, target) pair
    pairs = []
    for t in HO:
        for s in scope:
            m = shared(s, t)
            if m:
                pairs.append(dict(target='|'.join(t), source='|'.join(s), pattern=PN[m], n_shared=len(m),
                                  shared_values=' · '.join(t[k] for k in m), source_windows=sw[s], source_events=se[s],
                                  target_test_events=int(tev.get(t, 0)), target_test_records=int(trec.get(t, 0))))
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(os.path.join(TD, 'pairs.csv'), index=False)
    # fold-over random halves, budget-capped
    runs = []
    for i in range(RUNS // 2):
        rng = random.Random(SEED0 + i)
        half = set(rng.sample(scope, len(scope) // 2))
        for j, sel in enumerate((half, set(scope) - half)):
            el = tv[tv.cs.apply(lambda q: q <= sel)]
            order = list(el.index)
            random.Random(SEED0 + 1000 + 2 * i + j).shuffle(order)
            used, tot, per = [], 0, {}
            for v in order:
                c1 = next(iter(el.cs[v])) if len(el.cs[v]) == 1 else None
                if CAP and c1 is not None and per.get(c1, 0) + el.win[v] > CAP:
                    continue
                if tot + el.win[v] <= BUDGET:
                    used.append(v)
                    tot += int(el.win[v])
                    if c1 is not None:
                        per[c1] = per.get(c1, 0) + int(el.win[v])
            u = tv.loc[used]
            cw = {}
            for v, r in u.iterrows():
                for c in r.cs:
                    cw[c] = cw.get(c, 0) + (r.win if len(r.cs) == 1 else 0)
            runs.append(dict(name='D3T_r%02d' % (2 * i + j), pair=i, selected=sorted('|'.join(c) for c in sel), eligible_windows=int(el.win.sum()),
                             risk_windows=tot, variants=sorted(used), events=int(u.event.nunique()),
                             used_compositions={'|'.join(c): int(x) for c, x in sorted(cw.items())}))
    # exposure features per (run, target, pattern) and balance
    X = []
    for r in runs:
        used = {tuple(c.split('|')): x for c, x in r['used_compositions'].items()}
        tp = {(i, c[i], j, c[j]) for c in used for i, j in itertools.combinations(range(3), 2)}
        for t in HO:
            row = dict(run=r['name'], target='|'.join(t), k=sum((i, t[i], j, t[j]) in tp for i, j in itertools.combinations(range(3), 2)))
            for p in PATS:
                row[PN[p]] = sum(x for c, x in used.items() if shared(c, t) == p)
            X.append(row)
    X = pd.DataFrame(X)
    cols = [PN[p] for p in PATS]
    est = {c: int((X.groupby('target')[c].std() > 0).sum()) for c in cols}
    dm = X[cols] - X.groupby('target')[cols].transform('mean')          # within-target variation, what the target-FE regression uses
    corr = dm.corr().round(2)
    tg = []
    for t in HO:
        q = pairs[pairs.target == '|'.join(t)]
        row = dict(target='|'.join(t), test_events=int(tev.get(t, 0)), test_records=int(trec.get(t, 0)), sources=len(q))
        for p in PATS:
            g = q[q.pattern == PN[p]]
            row['n_' + PN[p]] = len(g)
            row['w_' + PN[p]] = int(g.source_windows.sum())
        row['k_dist'] = X[X.target == '|'.join(t)].k.value_counts().sort_index().to_dict()
        tg.append(row)
    tg = pd.DataFrame(tg)
    tg.to_csv(os.path.join(TD, 'targets.csv'), index=False)
    hours = REF_H * BUDGET / REF_WIN
    json.dump(dict(runs_n=RUNS, budget=BUDGET, cap=CAP, max_comp_share=[round(max(r['used_compositions'].values()) / r['risk_windows'], 3) for r in runs], scope=len(scope), targets=len(HO), pairs=len(pairs),
                   pairs_by_pattern=pairs.pattern.value_counts().reindex(cols).fillna(0).astype(int).to_dict(),
                   min_eligible=int(min(r['eligible_windows'] for r in runs)), risk_windows=[r['risk_windows'] for r in runs],
                   hours_no_ni=round(hours, 2), hours_with_ni=round(REF_H * (BUDGET + NI_WIN) / REF_WIN, 2),
                   estimable_targets=est, within_target_corr=corr.to_dict(),
                   source_inclusion=sorted({sum('|'.join(c) in r['selected'] for r in runs) for c in scope}),
                   runs=runs), open(os.path.join(TD, 'design.json'), 'w'))
    print('pairs %d by pattern %s' % (len(pairs), pairs.pattern.value_counts().reindex(cols).to_dict()))
    print('max composition share per run: median %.2f max %.2f' % (np.median([max(r['used_compositions'].values()) / r['risk_windows'] for r in runs]), max(max(r['used_compositions'].values()) / r['risk_windows'] for r in runs)))
    print('eligible windows min %d, used %d-%d, events %d-%d' % (min(r['eligible_windows'] for r in runs), min(r['risk_windows'] for r in runs),
          max(r['risk_windows'] for r in runs), min(r['events'] for r in runs), max(r['events'] for r in runs)))
    print('targets with exposure variation per pattern', est)
    print(corr.to_string())
    print('k (run x target):', X.k.value_counts().sort_index().to_dict())
    print('hours per run: %.1f without NI, %.1f with NI' % (hours, REF_H * (BUDGET + NI_WIN) / REF_WIN))


if __name__ == '__main__':
    main()
