"""Who drives object Risk-IoU, per selection setting (user 11-28: "use R^2 to see, for the different baseline settings, how strongly each
is affected by the factors; D1 D2 D3 first, plus object size and the other features").
Unit       one test risk object (test root, 716 objects); Y = its Risk-IoU (mean over its scored frames) in ONE run.
Groups     D1 type, D2 behaviour, D3 junction (one-hot each), N nearness = size, pos_y, dist, I the other 10 image features of feat_img
           (object value = mean over its scored frames; features as standardised ranks).
R^2        two versions: 'adj' = in-sample OLS adjusted R^2 (descriptive: how much of this run's object-to-object variance lines up
           with the factor, corrected for its number of levels; default), 'cv' = ridge (lambda 20) cross-validated by event (basic
           scenario) groups, 10 folds (predictive: unseen scenarios; held-out scope has only 213 objects / 47 events / 5 types, so its
           one-hot CV values are unstable and can be < 0).
Shapley    every one of the 2^5 group subsets is fitted; a group's share = its average R^2 gain over all orders of adding groups (LMG);
           shares add up to the full-model R^2.  Extra: composition (D1 x D2 x D3 cell, one-hot) on top of D1+D2+D3 = interaction gain.
Scopes     all test objects, seen compositions, held-out compositions (per seed split).
Settings   method x version (base / iso / isoK); seeds summarised by mean and range; setting differences tested by permuting the run ->
           setting labels (F statistic of the share between settings vs between seeds, settings with >= 2 seeds).
    python sel_r2.py   -> out/sel/r2.json"""
import itertools
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import cc_run as C
import cc_status
import feat_img as FI
import sel_split as SS

OUT = os.path.join(SS.O, 'r2.json')
NEAR = ['size', 'pos_y', 'dist']
GROUPS = {'D1': ['type'], 'D2': ['behaviour'], 'D3': ['junction'], 'N': NEAR, 'I': [f for f in FI.FEATS if f not in NEAR]}
G = list(GROUPS)
SUBS = [s for k in range(len(G) + 1) for s in itertools.combinations(G, k)]


def design(o, cols):
    M = [np.ones(len(o))]
    for p in cols:
        if p in FI.FEATS:
            r = rankdata(o[p])
            M.append((r - r.mean()) / (r.std() or 1))
        else:
            M += [(o[p] == v).astype(float).values for v in sorted(o[p].unique())[1:]]
    return np.column_stack(M)


def adj_r2(M, y):
    b = np.linalg.lstsq(M, y, rcond=None)[0]
    r = 1 - ((y - M @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    p = np.linalg.matrix_rank(M) - 1
    return float(1 - (1 - r) * (len(y) - 1) / (len(y) - p - 1)) if p else 0.0


def cv_r2(M, y, f, ridge=20.0):
    pred = np.zeros(len(y))
    for k in np.unique(f):
        tr, te = f != k, f == k
        A = M[tr]
        R = ridge * np.eye(A.shape[1])
        R[0, 0] = 0
        pred[te] = M[te] @ np.linalg.solve(A.T @ A + R, A.T @ y[tr])
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def shapley(r2):
    """r2: {frozenset subset: R^2} -> {group: LMG share}"""
    n, out = len(G), {}
    from math import factorial
    for g in G:
        s = 0.0
        for sub in SUBS:
            if g in sub:
                continue
            w = factorial(len(sub)) * factorial(n - len(sub) - 1) / factorial(n)
            s += w * (r2[frozenset(sub) | {g}] - r2[frozenset(sub)])
        out[g] = s
    return out


def decompose(o, y, folds=10):
    u = np.unique(o.event.values)
    fid = dict(zip(u, np.random.default_rng(0).integers(0, folds, len(u))))
    f = np.array([fid[e] for e in o.event.values])
    mats = {g: design(o, GROUPS[g])[:, 1:] for g in G}
    Mc = np.column_stack([np.ones(len(o)), mats['D1'], mats['D2'], mats['D3'], design(o, ['c'])[:, 1:]])
    out = dict(n=int(len(o)), ne=int(len(u)))
    for name, fn in (('adj', lambda M: adj_r2(M, y)), ('cv', lambda M: cv_r2(M, y, f))):
        r2 = {frozenset(sub): fn(np.column_stack([np.ones(len(o))] + [mats[g] for g in sub])) for sub in SUBS}
        full = r2[frozenset(G)]
        out[name] = dict(full=full, shap=shapley(r2), single={g: r2[frozenset([g])] for g in G},
                         d123=r2[frozenset(['D1', 'D2', 'D3'])], d123c=fn(Mc), drop={g: full - r2[frozenset(G) - {g}] for g in G})
    return out


def main():
    met = json.load(open(os.path.join(SS.O, 'metrics.json')))
    keys = sorted(k[4:] for k in met)
    rec = pd.read_parquet(os.path.join(C.R.A.OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].copy()
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    rec['obj'] = rec.obj.astype(str)
    lab = rec.drop_duplicates(['variant', 'obj']).set_index(['variant', 'obj'])[['c', 'event', 'type', 'behaviour', 'junction']]
    Ys = []
    for k in keys:
        x = cc_status.rows('rows_cc_vj_SEL_%s_test' % k, ['variant', 'frame', 'obj_id', 'risk', 'risk_iou'])
        if x is None:
            continue
        x = x[x.risk == 1].rename(columns={'obj_id': 'obj'})
        x['obj'] = x.obj.astype(str)
        x['run'] = k
        Ys.append(x)
    X = pd.concat(Ys)
    F = pd.read_parquet(FI.CACHE).merge(X[['variant', 'frame', 'obj']].drop_duplicates(), on=['variant', 'frame', 'obj'])
    fo = F.groupby(['variant', 'obj'])[FI.FEATS].mean()
    yo = X.groupby(['variant', 'obj', 'run']).risk_iou.mean().unstack()
    o = yo.join(fo, how='inner').join(lab, how='inner').dropna(subset=FI.FEATS)
    runs = [k for k in keys if k in o.columns]
    HO = set(SS.SP['held_out'])                                   # one held-out composition set shared by all seeds

    res = {}
    for k in runs + ['mean']:
        y_all = o[runs].mean(1) if k == 'mean' else o[k]
        ok = y_all.notna().values
        res[k] = {}
        for sc in ('all', 'seen', 'heldout'):
            m = ok & (np.ones(len(o), bool) if sc == 'all' else o.c.isin(HO).values == (sc == 'heldout'))
            if m.sum() < 60:
                continue
            res[k][sc] = decompose(o[m], y_all.values[m])
            res[k][sc]['y'] = float(y_all.values[m].mean())
        print(k, ' '.join('%s full %.3f %s' % (sc, d['adj']['full'], ' '.join('%s %.3f' % (g, d['adj']['shap'][g]) for g in G))
                          for sc, d in res[k].items()))
    setting = {k: re.sub(r'_s\d$', '', k) for k in runs}
    test = {}
    rng = np.random.default_rng(0)
    for mt in ('adj', 'cv'):
        test[mt] = {}
        for sc in ('all', 'seen', 'heldout'):
            rr = [k for k in runs if sc in res[k] and sum(setting[j] == setting[k] and sc in res[j] for j in runs) >= 2]
            lab_ = np.array([setting[k] for k in rr])
            test[mt][sc] = {}
            for g in G + ['full']:
                v = np.array([res[k][sc][mt]['full'] if g == 'full' else res[k][sc][mt]['shap'][g] for k in rr])

                def Fst(l):
                    gm = pd.Series(v).groupby(l)
                    b = (gm.count() * (gm.mean() - v.mean()) ** 2).sum() / (gm.ngroups - 1)
                    w = ((v - gm.transform('mean').values) ** 2).sum() / (len(v) - gm.ngroups)
                    return b / w if w > 0 else np.inf
                f0 = Fst(lab_)
                perm = [Fst(rng.permutation(lab_)) for _ in range(2000)]
                test[mt][sc][g] = dict(F=float(f0), p=float((1 + sum(p >= f0 for p in perm)) / 2001), n_runs=len(rr),
                                       n_settings=int(len(set(lab_))))
    json.dump(dict(groups=G, group_cols=GROUPS, runs=runs, setting=setting, res=res, test=test, n_obj=int(len(o)),
                   n_ho_comp=len(HO)), open(OUT, 'w'))
    print('saved', OUT, 'objects', len(o))
    for mt in test:
        for sc, t in test[mt].items():
            print(mt, sc, ' '.join('%s F %.2f p %.3f' % (g, d['F'], d['p']) for g, d in t.items()))


if __name__ == '__main__':
    main()
