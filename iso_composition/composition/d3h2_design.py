"""H2 first model (user 11-23: "queue one H2 model as the next training so I don't have to wait for all Random32 runs").
DEVIATION from the pre-registered H2 plan (which waits for H1 on all 40 runs): S* is chosen from the PROVISIONAL H1 main model fitted on
the Random32 (D3T) runs finished now; the fit, the run list and the composition values are frozen in h2_design.json before training.

Selection  value(c) = sum_t sum_M beta_M [shared(c, t) = M] / 28   (d3t_rq composition value; beta = within-target OLS on all finished runs)
           S* = the 32 scope compositions with the highest value -> same size as every Random32 run (32 of 64)
Windows    exactly the Random32 rule (d3_transfer.py): eligible = training variants whose risk objects all belong to S*, seeded shuffle,
           per-composition cap 750, total <= 6,000; + the same 541 non-interactive variants (d3t_materialize)
Success    (pre-registered) held-out macro Risk-IoU above the 90th percentile of the 40 Random32 runs
Replicates (user 11-23: results by noon 11-24): --rep NAME SEED keeps the FROZEN S* of h2_design.json, only the variant shuffle differs
    python d3h2_design.py [--materialize]   -> out/d3h/transfer/h2_design.json, subset_probe_mcr/D3H2_S01/train
    python d3h2_design.py --rep D3H2_S02 90001 --materialize   -> out/d3h/transfer/h2_design_D3H2_S02.json"""
import json
import os
import random
import sys

import numpy as np
import pandas as pd

import d3_transfer as DT
import d3t_analyze as A
import d3t_common as CM
import d3t_rq as RQ
from bpt_space import where_map
from div_subsets import R as ROOT

NAME, SEED = 'D3H2_S01', 90000


def main():
    global NAME, SEED
    rep = '--rep' in sys.argv
    if rep:
        i = sys.argv.index('--rep')
        NAME, SEED = sys.argv[i + 1], int(sys.argv[i + 2])
    L = CM.table().dropna(subset=['y'])
    runs = sorted(L.run.unique())
    b = RQ.beta_within(L, A.PATS)
    D = json.load(open(os.path.join(A.TD, 'design.json')))
    tg = [tuple(t.split('|')) for t in pd.read_csv(os.path.join(A.TD, 'targets.csv')).target]
    cfg = json.load(open(os.path.join(DT.D3, 'sampling_config.json')))
    scope = [tuple(c.split('|')) for c in cfg['scope']]
    val = {}
    for c in scope:
        v = np.zeros(len(A.PATS))
        for t in tg:
            m = A.shared(c, t)
            if m:
                v[A.PATS.index(m)] += 1
        val[c] = float(v @ b / len(tg))
    sel = set(sorted(scope, key=lambda c: -val[c])[:32])
    if rep:   # frozen selection of the first H2 model
        H0 = json.load(open(os.path.join(A.TD, 'h2_design.json')))
        sel = {tuple(c.split('|')) for c in H0['run']['selected']}
        b = np.array([H0['beta'][p] for p in A.PATS])
        runs = H0['fitted_on']
    # identical window rule to d3_transfer.py
    d = pd.read_parquet(os.path.join(A.OUT, 'bpt', 'records.parquet'))
    d['c'] = list(zip(d.type, d.behaviour, d.junction))
    tr = d[d.cs_split == 'train']
    w = where_map()
    tv = tr.groupby('variant').agg(cs=('c', lambda x: frozenset(x)), event=('event', 'first'))
    tv = tv[tv.cs.apply(lambda q: q <= set(scope))]
    el = tv[tv.cs.apply(lambda q: q <= sel)].copy()
    el['win'] = [len(os.listdir(os.path.join(w[v], 'rgb_front'))) - 2 for v in el.index]
    order = list(el.index)
    random.Random(SEED).shuffle(order)
    used, tot, per = [], 0, {}
    for v in order:
        c1 = next(iter(el.cs[v])) if len(el.cs[v]) == 1 else None
        if DT.CAP and c1 is not None and per.get(c1, 0) + el.win[v] > DT.CAP:
            continue
        if tot + el.win[v] <= DT.BUDGET:
            used.append(v)
            tot += int(el.win[v])
            if c1 is not None:
                per[c1] = per.get(c1, 0) + int(el.win[v])
    u = el.loc[used]
    cw = {}
    for v, r in u.iterrows():
        for c in r.cs:
            cw[c] = cw.get(c, 0) + (r.win if len(r.cs) == 1 else 0)
    run = dict(name=NAME, selected=sorted('|'.join(c) for c in sel), eligible_windows=int(el.win.sum()), risk_windows=tot, variants=sorted(used),
               events=int(u.event.nunique()), used_compositions={'|'.join(c): int(x) for c, x in sorted(cw.items())})
    # predicted score vs the Random32 runs (same score as d3t_rq 'model' selector, full-data beta)
    def score(uc):
        uc = {tuple(c.split('|')): x / 1000 for c, x in uc.items() if x > 0}
        X = np.array([[sum(x for c, x in uc.items() if A.shared(c, t) == p) for p in A.PATS] for t in tg])
        k = np.mean([sum(any(c[i] == t[i] and c[j] == t[j] for c in uc) for i, j in RQ.PAIRS) for t in tg])
        return float((X @ b).mean()), float(k)
    s_h2, k_h2 = score(run['used_compositions'])
    s_r = {r['name']: score(r['used_compositions']) for r in D['runs']}
    out = dict(registered=pd.Timestamp.now().strftime('%Y-%m-%d %H:%M'), note=__doc__.split('\n')[1:3], fitted_on=runs, beta=dict(zip(A.PATS, b.tolist())),
               value={'|'.join(c): val[c] for c in sorted(scope, key=lambda c: -val[c])}, success='held-out macro > 90th percentile of the 40 Random32 runs',
               predicted=dict(h2=s_h2, h2_k=k_h2, random32_max=max(s for s, _ in s_r.values()), random32_mean=float(np.mean([s for s, _ in s_r.values()])),
                              random32_k_mean=float(np.mean([k for _, k in s_r.values()])), random32_k_max=max(k for _, k in s_r.values())),
               run=run)
    out['seed'] = SEED
    json.dump(out, open(os.path.join(A.TD, 'h2_design_%s.json' % NAME if rep else 'h2_design.json'), 'w'), ensure_ascii=False, indent=1)
    print('fitted on %d runs, beta %s' % (len(runs), np.round(b, 4)))
    print('S* %d comps, %d variants, %d windows (eligible %d), %d events, max comp share %.2f' % (len(sel), len(used), tot, run['eligible_windows'], run['events'],
                                                                                              max(cw.values()) / tot))
    print('predicted score H2 %.4f vs Random32 mean %.4f max %.4f;  k_t mean H2 %.2f vs Random32 mean %.2f max %.2f' % (
        s_h2, out['predicted']['random32_mean'], out['predicted']['random32_max'], k_h2, out['predicted']['random32_k_mean'], out['predicted']['random32_k_max']))
    if '--materialize' in sys.argv:
        risk = set(d.variant)
        a = os.path.join(ROOT, 'BPT_A_full', 'train')
        ni = sorted(k for k in os.listdir(a) if k not in risk)
        dst = os.path.join(ROOT, NAME, 'train')
        os.makedirs(dst, exist_ok=True)
        for k in run['variants']:
            if not os.path.lexists(os.path.join(dst, k)):
                os.symlink(w[k], os.path.join(dst, k))
        for k in ni:
            if not os.path.lexists(os.path.join(dst, k)):
                os.symlink(os.path.realpath(os.path.join(a, k)), os.path.join(dst, k))
        print('%s: %d risk + %d non-interactive variants -> %s' % (NAME, len(run['variants']), len(ni), dst))


if __name__ == '__main__':
    main()
