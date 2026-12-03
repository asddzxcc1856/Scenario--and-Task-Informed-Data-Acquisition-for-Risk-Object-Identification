"""Is scenario-composition diversity a problem worth fixing?  (user 2026-11-01: prove the problem before choosing a diversity measure)

Works on one capability iteration (out/cap/<it>/records.csv: every scenario x risk object of the dataset with its ISO 34504 values,
split, independent event id, and Risk-IoU where the model was evaluated).

H1  (A) training composition distribution: how many distinct compositions, how evenly the training data spreads over them
        (effective number = exp(Shannon entropy)), long tail, and t-way coverage (share of rule-valid value t-tuples that occur in
        training, t = 1..3).
H2  (B) composition-level performance on the test split: for every test record, how many training EVENTS share its values
        (t = 1: the rarest single value, t = 2: the rarest value pair, t = 3: the rarest triple) and its exact core / full composition.
        Risk-IoU per support bin with event-bootstrap 95 % intervals; a regression that asks whether pair / triple / composition
        support explains Risk-IoU beyond single-value support (factor coverage vs composition); and a heterogeneity test: do
        compositions with the SAME training support still differ in Risk-IoU more than chance (event-level permutation)?
Counts are training events (independent recordings), never records: one event has several weather / variant records.

    python diversity.py --it rb__r2x_tyF463last_gt  ->  out/div/<it>.json
"""
import argparse
import itertools
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

import rules as R

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
R.load_ugen(os.path.join(OUT, 'values.csv'))
CORE = ('risk|Dynamic entity > Road user type', 'risk|Dynamic entity > State or initial state > (Initial) direction',
        'risk|Dynamic entity > Lateral action', 'ego|Dynamic entity > Lateral action', 'scene|Scenery > Junctions')
BINS = [(0, 0), (1, 2), (3, 9), (10, 29), (30, 10 ** 9)]
NB = 2000


def short(v):
    return v.split(' > ')[-1]


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(float(o)) else round(float(o), 4)
    if isinstance(o, np.integer):
        return int(o)
    return o


def load(it):
    d = pd.read_csv(os.path.join(OUT, 'cap', it, 'records.csv'))
    vals = []
    for ids in d.ids:
        m = defaultdict(list)
        for x in ids.split('\t'):
            dm, v = x.split('=', 1)
            m[dm].append(v)
        vals.append({k: tuple(sorted(v)) for k, v in m.items()})
    d['v'] = vals
    return d


def comp(v, dims):
    return tuple(' + '.join(short(x) for x in v.get(k, ())) or '—' for k in dims)


def boot_mean(y, ev, seed=0):
    """mean with a 95 % interval from resampling events (records of one event move together)"""
    y, ev = np.asarray(y, float), np.asarray(ev)
    if len(y) == 0:
        return [np.nan, np.nan, np.nan]
    u, inv = np.unique(ev, return_inverse=True)
    s, c = np.bincount(inv, y), np.bincount(inv)
    rng = np.random.default_rng(seed)
    b = []
    for _ in range(NB):
        i = rng.integers(0, len(u), len(u))
        b.append(s[i].sum() / c[i].sum())
    return [y.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)]


def distribution(tr, dims):
    """record-weighted distribution of compositions over the training split + event counts"""
    rc, ec = Counter(), defaultdict(set)
    for v, e in zip(tr.v, tr.event):
        c = comp(v, dims)
        rc[c] += 1
        ec[c].add(e)
    n = sum(rc.values())
    p = np.array(sorted(rc.values(), reverse=True), float) / n
    h = -(p * np.log(p)).sum()
    ev = sorted((len(s) for s in ec.values()), reverse=True)
    k = len(rc)
    return dict(records=n, events=int(tr.event.nunique()), unique=k, eff=float(np.exp(h)), evenness=float(np.exp(h) / k) if k else np.nan,
                top10pct_share=float(p[:max(1, int(math.ceil(k * 0.1)))].sum()), single_event=sum(1 for x in ev if x == 1),
                rank_records=[int(x) for x in sorted(rc.values(), reverse=True)], rank_events=ev,
                top=[dict(c=list(c), records=r, events=len(ec[c])) for c, r in rc.most_common(15)])


def tuples(v, dims, t):
    items = [(k, x) for k in dims if k in v for x in v[k]]
    return [c for c in itertools.combinations(items, t) if len({a[0] for a in c}) == t]


def coverage(d, dims, tr_events_of, t):
    """share of rule-valid cross-dimension value t-tuples (values seen anywhere in the dataset) that training covers"""
    vals = defaultdict(set)
    for v in d.v:
        for k in dims:
            for x in v.get(k, ()):
                vals[k].add(x)
    total = valid = cov = cov_te = te_only = 0
    test_t = set()
    for v in d.v[d.split == 'test']:
        test_t.update(tuples(v, dims, t))
    for ks in itertools.combinations([k for k in dims if vals[k]], t):
        for xs in itertools.product(*[sorted(vals[k]) for k in ks]):
            total += 1
            if R.violations(dict(zip(ks, xs))):
                continue
            valid += 1
            key = tuple(zip(ks, xs))
            if tr_events_of.get(key):
                cov += 1
            elif key in test_t:
                te_only += 1
    return dict(t=t, all=total, valid=valid, train=cov, test_only=te_only, never=valid - cov - te_only)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--it', required=True)
    a = ap.parse_args()
    reg = {r['id']: r for r in json.load(open(os.path.join(OUT, 'cap', 'iterations.json')))}
    d = load(a.it)
    d = d[d.split.isin(['train', 'test'])].reset_index(drop=True)
    # dimensions that vary inside this dataset (a constant dimension cannot make compositions differ)
    seen = defaultdict(set)
    for v in d.v:
        for k, x in v.items():
            seen[k].add(x)
    dims = sorted(k for k in seen if len(seen[k]) > 1 or sum(1 for v in d.v if k in v) < len(d))
    dims = [k for k in dims if sum(1 for v in d.v if k in v) >= 10]
    core = [k for k in CORE if k in dims]
    tr, te = d[d.split == 'train'], d[d.split == 'test']

    # training support: events per value t-tuple (t = 1..3), per core / full composition
    sup = {t: defaultdict(set) for t in (1, 2, 3)}
    for v, e in zip(tr.v, tr.event):
        for t in (1, 2, 3):
            for c in tuples(v, dims, t):
                sup[t][c].add(e)
    sup = {t: {k: len(s) for k, s in m.items()} for t, m in sup.items()}
    ce, fe = defaultdict(set), defaultdict(set)
    for v, e in zip(tr.v, tr.event):
        ce[comp(v, core)].add(e)
        fe[comp(v, dims)].add(e)

    A = dict(core=distribution(tr, core), full=distribution(tr, dims),
             coverage=[coverage(d, dims, sup[t], t) for t in (1, 2, 3)],
             core_test=dict(unique=len({comp(v, core) for v in te.v}),
                            unseen=len({comp(v, core) for v in te.v} - set(ce)),
                            unseen_records=int(sum(1 for v in te.v if comp(v, core) not in ce))))

    # ---- B: per test record ----
    rows = []
    for _, r in te.iterrows():
        if not np.isfinite(r.riou):
            continue
        s = {t: [sup[t].get(c, 0) for c in tuples(r.v, dims, t)] for t in (1, 2, 3)}
        rows.append(dict(riou=r.riou, event=r.event, variant=r.variant, obj=int(r.obj),
                         s1=min(s[1]) if s[1] else 0, s2=min(s[2]) if s[2] else 0, s3=min(s[3]) if s[3] else 0,
                         z2=sum(1 for x in s[2] if x == 0), z3=sum(1 for x in s[3] if x == 0),
                         core=comp(r.v, core), score=len(ce.get(comp(r.v, core), ())), sfull=len(fe.get(comp(r.v, dims), ()))))
    B = pd.DataFrame(rows)

    def binned(col):
        out = []
        for lo, hi in BINS:
            m = (B[col] >= lo) & (B[col] <= hi)
            if m.sum():
                mu, l, h = boot_mean(B.riou[m], B.event[m])
                out.append(dict(lo=lo, hi=hi if hi < 10 ** 9 else None, records=int(m.sum()), events=int(B.event[m].nunique()),
                                riou=mu, ci=[l, h], poor=float((B.riou[m] < 0.3).mean())))
        return out

    bins = {c: binned(c) for c in ('s1', 's2', 's3', 'score', 'sfull')}

    # [11-02] single-value support x pair support grid: does pair support still matter at the SAME single-value support?
    grid = []
    for i, (a1, b1) in enumerate(BINS):
        for j, (a2, b2) in enumerate(BINS):
            m = (B.s1 >= a1) & (B.s1 <= b1) & (B.s2 >= a2) & (B.s2 <= b2)
            if m.sum():
                mu, l, h = boot_mean(B.riou[m], B.event[m])
                grid.append(dict(i=i, j=j, records=int(m.sum()), events=int(B.event[m].nunique()), riou=mu, ci=[l, h]))

    # regression: Risk-IoU ~ log support at t = 1, 2, 3, core composition; R^2 increments; event-cluster bootstrap for coefficients
    X = np.log1p(B[['s1', 's2', 's3', 'score']].values.astype(float))
    y = B.riou.values
    ev = B.event.values

    def fit(cols, idx=None):
        Xi = X[:, cols] if idx is None else X[idx][:, cols]
        yi = y if idx is None else y[idx]
        Xi = np.c_[np.ones(len(yi)), Xi]
        beta, *_ = np.linalg.lstsq(Xi, yi, rcond=None)
        r2 = 1 - ((yi - Xi @ beta) ** 2).sum() / ((yi - yi.mean()) ** 2).sum()
        return beta, r2

    u = np.unique(ev)
    byev = {e: np.where(ev == e)[0] for e in u}
    rng = np.random.default_rng(1)
    models = {'t1': [0], 't1+t2': [0, 1], 't1+t2+t3': [0, 1, 2], 't1+core': [0, 3], 'all': [0, 1, 2, 3]}
    reg_out = {}
    boots = {k: [] for k in models}
    for _ in range(1000):
        idx = np.concatenate([byev[e] for e in rng.choice(u, len(u))])
        for k, cols in models.items():
            b, r2 = fit(cols, idx)
            boots[k].append(list(b[1:]) + [r2])
    names = ['s1', 's2', 's3', 'core']
    for k, cols in models.items():
        b, r2 = fit(cols)
        bb = np.array(boots[k])
        reg_out[k] = dict(r2=r2, r2_ci=list(np.percentile(bb[:, -1], [2.5, 97.5])),
                          coef={names[c]: dict(b=b[i + 1], ci=list(np.percentile(bb[:, i], [2.5, 97.5]))) for i, c in enumerate(cols)})
    # increment of t2/t3/core over t1, bootstrapped as a paired difference
    inc = {}
    for k in ('t1+t2', 't1+t2+t3', 't1+core', 'all'):
        diff = np.array(boots[k])[:, -1] - np.array(boots['t1'])[:, -1]
        inc[k] = dict(d=reg_out[k]['r2'] - reg_out['t1']['r2'], ci=list(np.percentile(diff, [2.5, 97.5])))

    # matched comparison: records whose every single value is well covered (s1 >= 30 events) -- pair support 0-9 vs >= 10
    mt = B[B.s1 >= 30]
    matched = []
    for lab, m in (('pair support < 10', mt.s2 < 10), ('pair support >= 10', mt.s2 >= 10)):
        if m.sum():
            mu, l, h = boot_mean(mt.riou[m], mt.event[m])
            matched.append(dict(label=lab, records=int(m.sum()), events=int(mt.event[m].nunique()), riou=mu, ci=[l, h]))

    # heterogeneity: inside one core-support bin, do compositions differ more than chance?  statistic = event-weighted
    # between-composition variance of mean Risk-IoU; null = shuffle the composition label among the bin's EVENTS
    def between(df):
        g = df.groupby('core').riou.agg(['mean', 'size'])
        return float(((g['mean'] - df.riou.mean()) ** 2 * g['size']).sum() / len(df))

    het = []
    for lo, hi in BINS:
        sub = B[(B.score >= lo) & (B.score <= hi)]
        if sub.core.nunique() < 3:
            continue
        # unit = one event's records of one composition (an event with two risk objects can hold two compositions)
        unit = list(zip(sub.event, sub.core))
        units = sorted(set(unit), key=str)
        lab = [c for _, c in units]
        pos = {u: i for i, u in enumerate(units)}
        ui = np.array([pos[u] for u in unit])
        obs = between(sub)
        null = []
        for _ in range(1000):
            pl = rng.permutation(len(lab))
            null.append(between(sub.assign(core=[lab[pl[i]] for i in ui])))
        g = sub.groupby('core').agg(riou=('riou', 'mean'), events=('event', 'nunique'), records=('riou', 'size'))
        het.append(dict(lo=lo, hi=hi if hi < 10 ** 9 else None, comps=int(sub.core.nunique()), events=int(sub.event.nunique()),
                        stat=obs, p=float((np.array(null) >= obs).mean()), spread=[float(g.riou.min()), float(g.riou.max())]))

    # composition table (core level): training events / records and test Risk-IoU per core composition, with training-split Risk-IoU
    trr = tr[np.isfinite(tr.riou)]
    tr_riou = defaultdict(list)
    for v, x in zip(trr.v, trr.riou):
        tr_riou[comp(v, core)].append(x)
    tab = []
    for c, g in B.groupby('core'):
        mu, l, h = boot_mean(g.riou, g.event)
        tab.append(dict(c=list(c), tr_events=len(ce.get(c, ())), tr_records=int(sum(1 for v in tr.v if comp(v, core) == c)),
                        te_records=len(g), te_events=int(g.event.nunique()), riou=mu, ci=[l, h],
                        tr_riou=float(np.mean(tr_riou[c])) if tr_riou.get(c) else None, tr_eval=len(tr_riou.get(c, ())),
                        ex=dict(variant=g.sort_values('riou').variant.iloc[0], obj=int(g.sort_values('riou').obj.iloc[0]))))
    tab.sort(key=lambda x: (-x['tr_events'], x['riou']))

    info = reg.get(a.it, {})
    res = dict(it=a.it, ds=info.get('ds', a.it.split('__')[0]), model=info.get('model'), label=info.get('label'), time=info.get('time'),
               arm='A' if a.it.startswith('rb__') else 'Anat', n_bins=len(BINS),
               dims=dims, core=core, A=A,
               B=dict(records=len(B), events=int(B.event.nunique()), riou=boot_mean(B.riou, B.event), bins=bins,
                      reg=reg_out, inc=inc, grid=grid, matched=matched, het=het, comps=tab,
                      scatter=[[int(r.s1), int(r.s2), int(r.s3), int(r.score), float(r.riou), int(r.z2), int(r.z3)]
                               for r in B.itertuples()]))
    os.makedirs(os.path.join(OUT, 'div'), exist_ok=True)
    json.dump(clean(res), open(os.path.join(OUT, 'div', a.it + '.json'), 'w'), ensure_ascii=False)
    print(json.dumps(clean(dict(A={k: (v if k == 'coverage' or k == 'core_test' else {x: v[x] for x in ('records', 'events', 'unique', 'eff', 'evenness', 'top10pct_share', 'single_event')}) for k, v in A.items()},
                                riou=res['B']['riou'], bins=bins, inc=inc, reg={k: v['r2'] for k, v in reg_out.items()},
                                coef=reg_out['all']['coef'], matched=matched, het=het)), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
