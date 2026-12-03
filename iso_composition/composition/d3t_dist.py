"""Which training-data DISTRIBUTION generalizes better (user 11-24: look at the distribution of the selected data to judge what kind of selection
is better, i.e. find a distribution instead of collecting everything).  Exploratory, Random32 (D3T) runs + the H2 runs, outcome = held-out macro
Risk-IoU over the 28 never-trained compositions.

A  run level   distribution features of each run's 6,000 risk windows (marginal shares of D1 type / D2 behaviour / D3 junction values, share on
               target types, static objects, pedestrians, evenness, target value / pair coverage) -> Spearman with held-out macro over the
               Random32 runs (they vary at random, so each feature is an exposure of a randomized design; features are correlated with each other),
               BH over features; H2 values shown next to the Random32 range
B  per value   share of each D1 / D2 / D3 value -> Spearman with held-out macro (which concrete types / behaviours / junctions help)
C  dose        per (run, target): windows sharing the target's object type (any pattern with D1) -> within-target Risk-IoU; binned + log fit
               -> how many such windows per target before the gain flattens (how much is enough)
D  recipe      a two-feature linear model (share on target types, target pairs seen) fitted leave-pair-out on Random32; its ranking of the
               Random32 runs and its prediction for H2
    python d3t_dist.py   -> out/d3h/transfer/dist.json"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

import d3t_analyze as A
import d3t_common as CM
import d3t_rq as RQ

TD = A.TD
rng = np.random.default_rng(0)
PED = {'Adult', 'Child'}


def dist_feats(uc, tg):
    uc = {tuple(c.split('|')): x for c, x in uc.items() if x > 0}
    tot = sum(uc.values())
    ttypes, tbeh, tjun = {t[0] for t in tg}, {t[1] for t in tg}, {t[2] for t in tg}
    f = {}
    for j, nm in enumerate(['D1', 'D2', 'D3']):
        m = {}
        for c, x in uc.items():
            m[c[j]] = m.get(c[j], 0) + x / tot
        for v, s in m.items():
            f['%s=%s' % (nm, v)] = s
        p = np.array(list(m.values()))
        f['%s values' % nm] = len(m)
        f['%s evenness' % nm] = float(np.exp(-(p * np.log(p)).sum()) / len(p)) if len(p) > 1 else 1.0
    f['share target types'] = sum(x for c, x in uc.items() if c[0] in ttypes) / tot
    f['share target behaviours'] = sum(x for c, x in uc.items() if c[1] in tbeh) / tot
    f['share target junctions'] = sum(x for c, x in uc.items() if c[2] in tjun) / tot
    f['share static'] = sum(x for c, x in uc.items() if c[1] == 'Static') / tot
    f['share pedestrians'] = sum(x for c, x in uc.items() if c[0] in PED) / tot
    f['compositions evenness'] = float(np.exp(-sum(x / tot * np.log(x / tot) for x in uc.values())) / len(uc))
    f['target pairs seen'] = float(np.mean([sum(any(c[i] == t[i] and c[j] == t[j] for c in uc) for i, j in RQ.PAIRS) for t in tg]))
    f['target values seen'] = float(np.mean([sum(any(c[j] == t[j] for c in uc) for j in range(3)) for t in tg]))
    up = {(i, t[i], j, t[j]) for t in tg for i, j in RQ.PAIRS}
    f['distinct target pairs covered'] = sum(any(c[i] == v and c[j] == w for c in uc) for i, v, j, w in up) / len(up)
    X = np.array([[sum(x for c, x in uc.items() if A.shared(c, t) == p) / 1000 for p in A.PATS] for t in tg])
    f['windows sharing type per target (k)'] = float(X[:, [0, 3, 4]].sum(1).mean())
    f['windows sharing type+junction per target (k)'] = float(X[:, 4].mean())
    f['windows sharing nothing (k)'] = float(np.mean([sum(x for c, x in uc.items() if not A.shared(c, t)) / 1000 for t in tg]))
    return f


def main():
    D = json.load(open(os.path.join(TD, 'design.json')))
    tgdf = pd.read_csv(os.path.join(TD, 'targets.csv'))
    tg = [tuple(t.split('|')) for t in tgdf.target]
    L = CM.table().dropna(subset=['y'])
    runs = sorted(L.run.unique())
    y = L.groupby('run').y.mean()
    pair = L.drop_duplicates('run').set_index('run').pair
    F = pd.DataFrame({r['name']: dist_feats(r['used_compositions'], tg) for r in D['runs'] if r['name'] in runs}).T.fillna(0.0)
    rec = pd.read_parquet(os.path.join(A.OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].copy()
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    T = rec[rec.c.isin(set(tgdf.target))][['variant', 'obj', 'event', 'c']]
    H2D = [json.load(open(os.path.join(TD, 'h2_design.json')))] + [json.load(open(f)) for f in sorted(glob.glob(os.path.join(TD, 'h2_design_*.json')))]
    FH, yh = {}, {}
    for hd in H2D:
        o = A.outcomes([dict(name=hd['run']['name'])], T)
        if len(o):
            FH[hd['run']['name']] = dist_feats(hd['run']['used_compositions'], tg)
            yh[hd['run']['name']] = float(o.y.mean())
    FH = pd.DataFrame(FH).T.reindex(columns=F.columns).fillna(0.0)

    # ---- A / B: feature associations over Random32 runs (pair-cluster bootstrap CI) ----
    pairs = sorted(set(pair[runs]))
    def assoc(x):
        x = F.loc[runs, x].astype(float)
        if x.std() == 0:
            return None
        rho, p = stats.spearmanr(x, y[runs])
        bs = []
        for _ in range(2000):
            pk = rng.choice(pairs, len(pairs))
            idx = [r for q in pk for r in runs if pair[r] == q]
            if len(set(x[idx])) > 2:
                bs.append(stats.spearmanr(x[idx], y[idx]).correlation)
        return dict(rho=float(rho), p=float(p), ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                    r_mean=float(x.mean()), r_min=float(x.min()), r_max=float(x.max()), h2=float(FH[x.name].mean()) if len(FH) else None)
    agg = [c for c in F.columns if '=' not in c]
    val = [c for c in F.columns if '=' in c]
    A_ = {c: assoc(c) for c in agg}
    B_ = {c: assoc(c) for c in val}
    for G in (A_, B_):
        ks = [k for k, v in G.items() if v]
        for k, q in zip(ks, A.bh([G[k]['p'] for k in ks])):
            G[k]['q'] = q

    # ---- C: dose-response, windows sharing the target's type ----
    pt = []
    for r in D['runs']:
        if r['name'] not in runs:
            continue
        uc = {tuple(c.split('|')): x / 1000 for c, x in r['used_compositions'].items() if x > 0}
        for t in tg:
            pt.append(dict(run=r['name'], target='|'.join(t), x=sum(x for c, x in uc.items() if A.shared(c, t) and 'D1' in A.shared(c, t))))
    P = pd.DataFrame(pt).merge(L[['run', 'target', 'y']], on=['run', 'target'])
    P['yd'] = P.y - P.groupby('target').y.transform('mean')
    P['xd'] = P.x - P.groupby('target').x.transform('mean')
    edges = [0, .05, .25, .5, 1, 1.5, 2.5, 10]
    P['bin'] = pd.cut(P.x, edges, right=False)
    bins = []
    for bi, g in P.groupby('bin'):
        if len(g) >= 10:
            bs = [g.yd.sample(len(g), replace=True, random_state=i).mean() for i in range(500)]
            bins.append(dict(lo=float(bi.left), hi=float(bi.right), n=int(len(g)), targets=int(g.target.nunique()), x=float(g.x.mean()), d=float(g.yd.mean()),
                             ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]))
    # within-target fits: linear vs log(1 + x / 0.1)
    def wfit(z):
        zd = z - z.groupby(P.target).transform('mean')
        b = float((zd * P.yd).sum() / (zd ** 2).sum())
        r2 = 1 - ((P.yd - b * zd) ** 2).sum() / (P.yd ** 2).sum()
        return b, float(r2)
    b_lin, r2_lin = wfit(P.x)
    best = None
    for s in (.05, .1, .2, .3, .5, 1.0):
        b, r2 = wfit(np.log1p(P.x / s))
        if best is None or r2 > best[2]:
            best = (s, b, r2)
    s, b_log, r2_log = best
    # windows at which the log curve reaches 80 % / 90 % of its gain at the Random32 maximum and at the H2 level
    xmax = float(P.x.max())
    g = lambda x: b_log * np.log1p(x / s)
    sat = {q: float(s * (np.exp(q * np.log1p(xmax / s)) - 1)) for q in (.5, .8, .9)}
    dose = dict(bins=bins, linear=dict(b=b_lin, r2=r2_lin), log=dict(scale=s, b=b_log, r2=r2_log), x_max=xmax, sat=sat,
                h2_x=float(FH['windows sharing type per target (k)'].mean()) if len(FH) else None)

    # ---- D: two-feature recipe, leave-pair-out ----
    cols = ['share target types', 'target pairs seen']
    pred = {}
    for q in pairs:
        tr = [r for r in runs if pair[r] != q]
        Xt = np.c_[np.ones(len(tr)), F.loc[tr, cols].astype(float)]
        bb = np.linalg.lstsq(Xt, y[tr].values, rcond=None)[0]
        for r in [r for r in runs if pair[r] == q]:
            pred[r] = float(np.r_[1, F.loc[r, cols].astype(float)] @ bb)
    Xa = np.c_[np.ones(len(runs)), F.loc[runs, cols].astype(float)]
    ba = np.linalg.lstsq(Xa, y[runs].values, rcond=None)[0]
    rho_lpo = stats.spearmanr([pred[r] for r in runs], y[runs]).correlation
    recipe = dict(cols=cols, coef=ba.tolist(), rho_lpo=float(rho_lpo), r2_in=float(1 - ((y[runs].values - Xa @ ba) ** 2).sum() / ((y[runs] - y[runs].mean()) ** 2).sum()),
                  h2_pred={n: float(np.r_[1, FH.loc[n, cols].astype(float)] @ ba) for n in FH.index}, h2_actual=yh)
    # simple split: Random32 runs above vs below the median share on target types
    med = F.loc[runs, 'share target types'].median()
    hi_, lo_ = y[[r for r in runs if F.loc[r, 'share target types'] > med]], y[[r for r in runs if F.loc[r, 'share target types'] <= med]]
    recipe['split'] = dict(median=float(med), hi=float(hi_.mean()), lo=float(lo_.mean()), n_hi=len(hi_), n_lo=len(lo_), p=float(stats.mannwhitneyu(hi_, lo_).pvalue))
    # profiles (D1 shares) for the page: Random32 mean, best-5 Random32 runs, H2
    top5 = y[runs].sort_values(ascending=False).index[:5]
    prof = {}
    for nm in ('D1', 'D2', 'D3'):
        cs = [c for c in val if c.startswith(nm + '=')]
        prof[nm] = sorted([dict(value=c.split('=', 1)[1], random=float(F.loc[runs, c].mean()), top5=float(F.loc[top5, c].mean()), h2=float(FH[c].mean()) if len(FH) else None,
                                rho=B_[c]['rho'] if B_[c] else None, q=B_[c].get('q') if B_[c] else None, target=c.split('=', 1)[1] in {t[('D1', 'D2', 'D3').index(nm)] for t in tg})
                           for c in cs], key=lambda d: -d['random'])
    out = dict(runs=len(runs), h2_runs=list(FH.index), run_level=A_, per_value=B_, dose=dose, recipe=recipe, profile=prof,
               y={r: float(y[r]) for r in runs}, feats=F.loc[runs].astype(float).round(4).to_dict(orient='index'), h2_feats=FH.astype(float).round(4).to_dict(orient='index'))
    json.dump(RQ.clean(out), open(os.path.join(TD, 'dist.json'), 'w'), ensure_ascii=False)
    print('runs', len(runs))
    for k, v in sorted(A_.items(), key=lambda kv: -abs(kv[1]['rho']) if kv[1] else 0):
        if v:
            print('%-45s rho %+.2f [%+.2f,%+.2f] q %.3f  R32 %.3f [%.3f,%.3f]  H2 %.3f' % (k, v['rho'], v['ci'][0], v['ci'][1], v['q'], v['r_mean'], v['r_min'], v['r_max'], v['h2']))
    print('--- values (q<.2 or |rho|>.35)')
    for k, v in sorted(B_.items(), key=lambda kv: -(kv[1]['rho'] if kv[1] else 0)):
        if v and (v['q'] < .2 or abs(v['rho']) > .35):
            print('%-45s rho %+.2f q %.3f  R32 %.3f  H2 %.3f' % (k, v['rho'], v['q'], v['r_mean'], v['h2']))
    print('dose bins', [(b['lo'], b['hi'], b['n'], round(b['d'], 3)) for b in bins])
    print('dose lin b %.3f r2 %.4f | log scale %.2f b %.3f r2 %.4f | xmax %.2f sat %s | H2 x %.2f' % (b_lin, r2_lin, s, b_log, r2_log, xmax, {k: round(v, 2) for k, v in sat.items()}, dose['h2_x']))
    print('recipe', recipe)


if __name__ == '__main__':
    main()
