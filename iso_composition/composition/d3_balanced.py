"""Balanced selection (user 11-24: "if we also want the current test set to be good, can we re-evaluate the transfer ability?").
Transfer-32 chose S* only for the 28 held-out targets, so the 22 scope test compositions (incl. all 13 static) got no data.
Here the outcome model covers ALL 50 interactive test compositions:
    y[run, t] = a_t + sum_M beta_M f(windows sharing pattern M with t) + beta_SELF f(windows of t itself)      (within-target, Random32 runs)
    f = windows/1000 (linear, as H2) or log1p(windows/100) (dose response is logarithmic)
Validation: predict the two Transfer-32 runs and the three Full-64 runs (never used in the fit) per target, compare macro scores.
Selection: value_lambda(c) = lambda * mean_{t in held-out} gain(c, t) + (1 - lambda) * mean_{t in scope test} gain(c, t);  top 32 of 64,
           windows with the exact Random32 / H2 rule (cap 750, budget 6,000).  Nothing is trained here.
    python d3_balanced.py   -> out/d3h/transfer/balanced.json"""
import json
import os
import random

import numpy as np
import pandas as pd

import d3_transfer as DT
import d3t_analyze as A
from bpt_space import where_map

SELF = 'D1+D2+D3'
COLS = A.PATS + [SELF]


def feats(used, t, f):
    row = {p: 0.0 for p in COLS}
    for c, x in used.items():
        m = A.shared(c, t)
        if m:
            row[m] += x
    return {p: f(v) for p, v in row.items()}


def main():
    D = json.load(open(os.path.join(A.TD, 'design.json')))
    HO = list(pd.read_csv(os.path.join(A.TD, 'targets.csv')).target)
    cfg = json.load(open(os.path.join(DT.D3, 'sampling_config.json')))
    scope = [tuple(c.split('|')) for c in cfg['scope']]
    rec = pd.read_parquet(os.path.join(A.OUT, 'bpt', 'records.parquet'))
    te = rec[rec.cs_split == 'test'].copy()
    te['c'] = te.type + '|' + te.behaviour + '|' + te.junction
    T = te[['variant', 'obj', 'event', 'c']]
    tests = sorted(T.c.unique())
    ins = [t for t in tests if t not in HO]
    static = {t for t in tests if '|Static|' in t}
    hd = [json.load(open(os.path.join(A.TD, 'h2_design.json')))] + [json.load(open(os.path.join(A.TD, 'h2_design_D3H2_S02.json')))]
    groups = {'Random32': [(r['name'], r['used_compositions']) for r in D['runs']],
              'Transfer-32': [(h['run']['name'], h['run']['used_compositions']) for h in hd]}
    Y = A.outcomes([dict(name=n) for g in groups.values() for n, _ in g] + [dict(name=n) for n in ('D3_FULL_N64', 'D3_FULL_N64_t1', 'D3_FULL_N64_t2')], T)
    out = {'n_tests': len(tests), 'n_held_out': len(HO), 'n_scope_test': len(ins), 'n_static': len(static)}
    fs = {'linear': lambda w: w / 1000, 'log': lambda w: np.log1p(w / 100)}
    for fname, f in fs.items():
        rows = []
        for g, runs in groups.items():
            for n, u in runs:
                uu = {tuple(c.split('|')): x for c, x in u.items()}
                for t in tests:
                    rows.append(dict(group=g, run=n, target=t, **feats(uu, tuple(t.split('|')), f)))
        X = pd.DataFrame(rows).merge(Y, on=['run', 'target'])
        L = X[X.group == 'Random32']
        dm = lambda d, v: v - d.groupby('target')[v.name].transform('mean')
        Z = np.column_stack([dm(L, L[c]) for c in COLS])
        b = np.linalg.lstsq(Z, dm(L, L.y).to_numpy(), rcond=None)[0]
        mu = L.groupby('target')[COLS + ['y']].mean()
        pred = lambda d: mu.loc[d.target, 'y'].to_numpy() + (d[COLS].to_numpy() - mu.loc[d.target, COLS].to_numpy()) @ b
        res = {'beta': dict(zip(COLS, b.tolist())), 'check': {}}
        P = X[X.group == 'Transfer-32'].copy()
        P['p'] = pred(P)
        for nm, sub in (('held_out', HO), ('scope_test', ins), ('static', static), ('all', tests)):
            q = P[P.target.isin(sub)]
            res['check'][nm] = dict(actual=float(q.groupby('run').y.mean().mean()), predicted=float(q.groupby('run').p.mean().mean()))
        out[fname] = res
    # selection with the log model (better calibrated, see check), lambda sweep
    b = np.array([out['log']['beta'][c] for c in COLS])
    gain = lambda c, t, w: float(b[COLS.index(A.shared(c, t))] * np.log1p(w / 100)) if A.shared(c, t) else 0.0
    d = rec.copy()
    d['c'] = list(zip(d.type, d.behaviour, d.junction))
    tr = d[d.cs_split == 'train']
    w = where_map()
    tv = tr.groupby('variant').agg(cs=('c', lambda x: frozenset(x)), event=('event', 'first'))
    tv = tv[tv.cs.apply(lambda q: q <= set(scope))]
    tv['win'] = [len(os.listdir(os.path.join(w[v], 'rgb_front'))) - 2 for v in tv.index]
    avail = {}
    for v, r in tv.iterrows():
        if len(r.cs) == 1:
            c = next(iter(r.cs))
            avail[c] = avail.get(c, 0) + int(r.win)

    def windows(sel, seed=90000):
        el = tv[tv.cs.apply(lambda q: q <= sel)]
        order = list(el.index)
        random.Random(seed).shuffle(order)
        tot, per = 0, {}
        for v in order:
            c1 = next(iter(el.cs[v])) if len(el.cs[v]) == 1 else None
            if DT.CAP and c1 is not None and per.get(c1, 0) + el.win[v] > DT.CAP:
                continue
            if tot + el.win[v] <= DT.BUDGET:
                tot += int(el.win[v])
                if c1 is not None:
                    per[c1] = per.get(c1, 0) + int(el.win[v])
        return per

    def predict(per):
        uu = {c: x for c, x in per.items()}
        r = {}
        for nm, sub in (('held_out', HO), ('scope_test', ins), ('static', sorted(static)), ('all', tests)):
            v = []
            for t in sub:
                ft = feats(uu, tuple(t.split('|')), lambda x: np.log1p(x / 100))
                v.append(mu.loc[t, 'y'] + (np.array([ft[c] for c in COLS]) - mu.loc[t, COLS].to_numpy()) @ b)
            r[nm] = float(np.mean(v))
        return r

    # rebuild mu for the log model
    rows = []
    for n, u in groups['Random32']:
        uu = {tuple(c.split('|')): x for c, x in u.items()}
        for t in tests:
            rows.append(dict(run=n, target=t, **feats(uu, tuple(t.split('|')), fs['log'])))
    mu = pd.DataFrame(rows).merge(Y, on=['run', 'target']).groupby('target')[COLS + ['y']].mean()
    out['transfer32_pred'] = predict({tuple(c.split('|')): x for c, x in hd[0]['run']['used_compositions'].items()})
    rp = [predict({tuple(c.split('|')): x for c, x in u.items()}) for _, u in groups['Random32']]
    out['random32_pred_mean'] = {k: float(np.mean([r[k] for r in rp])) for k in rp[0]}
    out['random32_pred_p90'] = {k: float(np.percentile([r[k] for r in rp], 90)) for k in rp[0]}
    sweep = []
    for lam in (1.0, .75, .5, .25, 0.0):
        ref = 187.5   # typical windows per composition (6000 / 32)
        val = {c: lam * np.mean([gain(c, tuple(t.split('|')), min(avail.get(c, 0), ref)) for t in HO]) +
               (1 - lam) * np.mean([gain(c, tuple(t.split('|')), min(avail.get(c, 0), ref)) for t in ins]) for c in scope}
        sel = set(sorted(scope, key=lambda c: -val[c])[:32])
        per = windows(sel)
        p = predict(per)
        sweep.append(dict(lam=lam, selected=sorted('|'.join(c) for c in sel), n_static=sum('Static' in c[1] for c in sel),
                          overlap_transfer32=len({'|'.join(c) for c in sel} & set(hd[0]['run']['selected'])), windows=int(sum(per.values())), pred=p))
    out['sweep'] = sweep
    # swap: drop the k lowest-value Transfer-32 compositions, add the k best static scope compositions capped at s windows each,
    # rescale the kept compositions so the total stays 6,000 (same budget as every run)
    t32 = {tuple(c.split('|')): x for c, x in hd[0]['run']['used_compositions'].items()}
    v32 = hd[0]['value']
    st = sorted([c for c in scope if 'Static' in c[1]], key=lambda c: -np.mean([gain(c, tuple(t.split('|')), 150) for t in ins]))
    swap = []
    for k in (0, 4, 8, 13):
        for s in (75, 150, 300):
            keep = sorted(t32, key=lambda c: -v32['|'.join(c)])[:32 - k]
            add = {c: min(avail.get(c, 0), s) for c in st[:k]}
            rest = 6000 - sum(add.values())
            tot = sum(t32[c] for c in keep)
            per = {**{c: t32[c] * rest / tot for c in keep}, **add}
            swap.append(dict(k=k, static_windows=s, added=['|'.join(c) for c in st[:k]], pred=predict(per)))
            if k == 0:
                break
    out['swap'] = swap
    for s in swap:
        print('swap k %2d s %3d' % (s['k'], s['static_windows']), {k: round(v, 3) for k, v in s['pred'].items()})
    json.dump(out, open(os.path.join(A.TD, 'balanced.json'), 'w'), ensure_ascii=False, indent=1)
    for k in ('linear', 'log'):
        print(k, {c: round(v, 4) for c, v in out[k]['beta'].items()})
        print('  Transfer-32 check', {n: (round(v['actual'], 3), round(v['predicted'], 3)) for n, v in out[k]['check'].items()})
    print('Random32 pred mean', {k: round(v, 3) for k, v in out['random32_pred_mean'].items()}, 'p90', {k: round(v, 3) for k, v in out['random32_pred_p90'].items()})
    print('Transfer-32 pred', {k: round(v, 3) for k, v in out['transfer32_pred'].items()})
    for s in sweep:
        print('lam %.2f static %d overlapT32 %d win %d' % (s['lam'], s['n_static'], s['overlap_transfer32'], s['windows']), {k: round(v, 3) for k, v in s['pred'].items()})


if __name__ == '__main__':
    main()
