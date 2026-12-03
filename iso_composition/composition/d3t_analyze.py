"""Transfer experiment analysis, H1 (pre-registered: out/d3h/transfer/preregistration.json, locked 11-17 before any D3T run).
Results are worded as transfer ability learned from source compositions -- no invariant-feature claim (user 11-17).

y[r,t]   Risk-IoU of held-out target t in run r (record -> event mean -> target mean), dumps rows_detd3_D3T_rNN_test
x_M[r,t] run r's risk windows (per 1,000) from sources sharing exactly pattern M with t (design.json used_compositions)
main     y = alpha_t + sum_M beta_M x_M (within-target OLS / WLS), standard errors clustered by pair_id (CR1)
  H1 exists       some beta_M > 0 with BH-adjusted p < 0.05 (macro)
  H1 repeatable   100 splits of the 20 pairs into 10/10, median Pearson r of the two coefficient vectors >= 0.5
  H1 predictable  leave-one-target-out Spearman rho over the 40 runs, median > 0 and bootstrap CI over targets excludes 0;
                  leave-pair-out RMSE ratio vs the target-mean baseline < 1
Runs without a finished dump are skipped; the H1 decisions need all 40 (marked provisional before that).
per_run (11-19, descriptive only, for the /iso/d3t page): held-out macro Risk-IoU of every finished run and per target, next to P_full.
    python d3t_analyze.py          -> out/d3h/transfer/results.json
    python d3t_analyze.py --dry    synthetic outcome (known beta) to check the pipeline; writes results_dry.json"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from capability import P1
from diversity import OUT

TD = os.path.join(OUT, 'd3h', 'transfer')
PATS = ['D1', 'D2', 'D3', 'D1+D2', 'D1+D3', 'D2+D3']
LEAK = 'Passenger car|Following lane|No junction, unspecified'
NOT_EST = {('Fire truck|Left|Crossroad', 'D1')}


def shared(a, b):
    return '+'.join('D%d' % (k + 1) for k in range(3) if a[k] == b[k])


def outcomes(runs, T):
    """per (run, target): event-mean Risk-IoU; None where the dump is not finished"""
    rows = []
    for r in runs:
        d = os.path.join(P1, 'rows_detd3_%s_test' % r['name'])
        if not os.path.exists(os.path.join(d, 'done')):
            continue
        x = pd.concat([pd.read_parquet(f, columns=['variant', 'obj_id', 'risk', 'risk_iou']) for f in sorted(glob.glob(os.path.join(d, 'chunk_*.parquet')))])
        s = x[x.risk == 1].groupby(['variant', 'obj_id']).risk_iou.mean().reset_index().rename(columns={'obj_id': 'obj', 'risk_iou': 'riou'})
        t = T.merge(s, on=['variant', 'obj']).dropna(subset=['riou'])
        for c, g in t.groupby('c'):
            rows.append(dict(run=r['name'], target=c, y=float(g.groupby('event').riou.mean().mean())))
    return pd.DataFrame(rows)


def fit(L, w=None, cols=PATS):
    """within-target (W)LS with pair-clustered CR1 standard errors -> beta, se, p"""
    X = L[cols].to_numpy(float)
    y = L.y.to_numpy(float)
    w = np.ones(len(L)) if w is None else w
    gm = lambda a: a - pd.DataFrame(a).groupby(L.target.values).transform(lambda v: np.average(v, weights=w[v.index])).to_numpy()
    Xd, yd = gm(X), gm(y.reshape(-1, 1)).ravel()
    keep = Xd.std(axis=0) > 0
    Xd = Xd[:, keep]
    sw = np.sqrt(w)
    A = Xd * sw[:, None]
    XtX = np.linalg.pinv(A.T @ A)
    b = XtX @ A.T @ (yd * sw)
    u = (yd - Xd @ b) * sw
    G = L.pair.values
    meat = sum(np.outer(A[G == g].T @ u[G == g], A[G == g].T @ u[G == g]) for g in np.unique(G))
    ng, n, k = len(np.unique(G)), len(y), Xd.shape[1] + L.target.nunique()
    V = XtX @ meat @ XtX * ng / (ng - 1) * (n - 1) / (n - k)
    se = np.sqrt(np.diag(V))
    p = 2 * stats.t.sf(np.abs(b / se), ng - 1)
    full = lambda v: [float(v[list(np.where(keep)[0]).index(i)]) if keep[i] else None for i in range(len(cols))]
    return dict(beta=full(b), se=full(se), p=full(p), ci_lo=full(b - stats.t.ppf(.975, ng - 1) * se), ci_hi=full(b + stats.t.ppf(.975, ng - 1) * se))


def bh(p):
    p = np.array([1.0 if v is None else v for v in p])
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out.tolist()


def h1(L, w_of):
    res = {}
    for nm, w in (('macro', None), ('event_weighted', L.target.map(w_of).to_numpy(float))):
        m = fit(L, w)
        m['p_bh'] = bh(m['p'])
        res[nm] = m
    Li = L.copy()
    for a, b_ in (('D1', 'D2'), ('D1', 'D3'), ('D2', 'D3')):
        Li[a + 'x' + b_] = Li[a] * Li[b_]
    res['interaction'] = dict(cols=PATS + ['D1xD2', 'D1xD3', 'D2xD3'], **fit(Li, cols=PATS + ['D1xD2', 'D1xD3', 'D2xD3']))
    mb = res['macro']
    res['exists'] = any(b is not None and b > 0 and q < 0.05 for b, q in zip(mb['beta'], mb['p_bh']))
    # repeatable: split-half over pairs
    pairs = sorted(L.pair.unique())
    rng = np.random.default_rng(0)
    rs = []
    for _ in range(100):
        h = set(rng.choice(pairs, len(pairs) // 2, replace=False))
        b1, b2 = fit(L[L.pair.isin(h)])['beta'], fit(L[~L.pair.isin(h)])['beta']
        ok = [i for i in range(len(PATS)) if b1[i] is not None and b2[i] is not None]
        rs.append(float(np.corrcoef([b1[i] for i in ok], [b2[i] for i in ok])[0, 1]))
    res['split_half_r'] = dict(median=float(np.median(rs)), p10=float(np.percentile(rs, 10)), p90=float(np.percentile(rs, 90)))
    res['repeatable'] = res['split_half_r']['median'] >= 0.5
    # predictable: leave-one-target-out ranking of runs, leave-pair-out RMSE
    rho = {}
    for t in sorted(L.target.unique()):
        b = fit(L[L.target != t])['beta']
        g = L[L.target == t]
        pr = sum((b[i] or 0) * g[c].to_numpy() for i, c in enumerate(PATS))
        rho[t] = float(stats.spearmanr(pr, g.y).correlation) if np.std(pr) > 0 and g.y.std() > 0 else None
    rv = np.array([v for v in rho.values() if v is not None])
    bs = [np.median(rng.choice(rv, len(rv))) for _ in range(2000)]
    se_m, se_b = [], []
    for pid in pairs:
        tr, te = L[L.pair != pid], L[L.pair == pid]
        b = fit(tr)['beta']
        a = tr.groupby('target').apply(lambda g: g.y.mean() - sum((b[i] or 0) * g[c].mean() for i, c in enumerate(PATS)))
        pr = te.target.map(a) + sum((b[i] or 0) * te[c] for i, c in enumerate(PATS))
        se_m += list((te.y - pr) ** 2)
        se_b += list((te.y - te.target.map(tr.groupby('target').y.mean())) ** 2)
    res['loto'] = dict(per_target=rho, median_rho=float(np.median(rv)), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    res['lpo'] = dict(rmse_model=float(np.sqrt(np.mean(se_m))), rmse_baseline=float(np.sqrt(np.mean(se_b))), ratio=float(np.sqrt(np.mean(se_m) / np.mean(se_b))))
    res['predictable'] = res['loto']['median_rho'] > 0 and res['loto']['ci'][0] > 0 and res['lpo']['ratio'] < 1
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()
    D = json.load(open(os.path.join(TD, 'design.json')))
    tg = pd.read_csv(os.path.join(TD, 'targets.csv'))
    w_of = dict(zip(tg.target, tg.test_events))
    targets = [tuple(t.split('|')) for t in tg.target]
    X = []
    for r in D['runs']:
        used = {tuple(c.split('|')): x for c, x in r['used_compositions'].items()}
        for t in targets:
            row = dict(run=r['name'], pair=r['pair'], target='|'.join(t), **{p: 0.0 for p in PATS})
            for c, x in used.items():
                m = shared(c, t)
                if m:
                    row[m] += x / 1000
            X.append(row)
    X = pd.DataFrame(X)
    if a.dry:
        rng = np.random.default_rng(1)
        tb = dict(zip(PATS, [0.02, 0.0, 0.005, 0.04, 0.03, 0.01]))
        X['y'] = X.target.map({t: rng.normal(0.25, 0.08) for t in X.target.unique()}) + sum(tb[p] * X[p] for p in PATS) + rng.normal(0, 0.05, len(X))
        L, done = X, len(D['runs'])
    else:
        rec = pd.read_parquet(os.path.join(OUT, 'bpt', 'records.parquet'))
        rec = rec[rec.cs_split == 'test'].copy()
        rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
        T = rec[rec.c.isin(set(X.target))][['variant', 'obj', 'event', 'c']]
        Y = outcomes(D['runs'], T)
        done = Y.run.nunique() if len(Y) else 0
        L = X.merge(Y, on=['run', 'target']) if len(Y) else None
    out = dict(prereg=json.load(open(os.path.join(TD, 'preregistration.json'))), runs_done=int(done), runs_total=len(D['runs']),
               provisional=done < len(D['runs']), patterns=PATS, not_estimable=[list(x) for x in NOT_EST], dry=a.dry,
               pairs_complete=int((L.groupby('pair').run.nunique() == 2).sum()) if L is not None else 0)
    if L is not None:
        pf = json.load(open(os.path.join(OUT, 'd3h', 'results.json'))).get('full', {}).get('P_full')
        out['per_run'] = dict(P_full=pf, runs=[dict(run=r, pair=int(g.pair.iloc[0]), macro=float(g.y.mean()), targets=int(len(g)),
                                                     delta=float(g.y.mean() - pf) if pf else None, y={t: float(v) for t, v in zip(g.target, g.y)})
                                                for r, g in L.groupby('run')])
    if L is not None and L.pair.nunique() >= 4:
        out['main'] = h1(L, w_of)
        out['sensitivity_no_leak_target'] = h1(L[L.target != LEAK], w_of)
        out['per_target_events'] = w_of
    json.dump(out, open(os.path.join(TD, 'results_dry.json' if a.dry else 'results.json'), 'w'), indent=1)
    if 'main' in out:
        m = out['main']
        print('runs %d/%d%s' % (done, len(D['runs']), ' (provisional)' if out['provisional'] else ''))
        for i, p in enumerate(PATS):
            b = m['macro']
            print('%-6s beta %+.4f [%+.4f, %+.4f] p_BH %.3g' % (p, b['beta'][i], b['ci_lo'][i], b['ci_hi'][i], b['p_bh'][i]))
        print('exists %s | split-half r median %.2f -> repeatable %s | LOTO rho median %.2f CI %s, LPO ratio %.3f -> predictable %s'
              % (m['exists'], m['split_half_r']['median'], m['repeatable'], m['loto']['median_rho'], np.round(m['loto']['ci'], 2), m['lpo']['ratio'], m['predictable']))
    else:
        print('runs done %d: not enough finished pairs yet' % done)


if __name__ == '__main__':
    main()
