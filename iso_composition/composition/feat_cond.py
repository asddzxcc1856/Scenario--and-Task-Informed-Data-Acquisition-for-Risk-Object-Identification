"""Scenario Condition x Visual Characteristics x Risk Identification Performance (user 11-28 framework, /iso/vc).
Every condition group gets its OWN 13-feature analysis, not one pooled correlation.
Levels     L1 individual condition (one value of D1 type / D2 behaviour / D3 junction), L2 pairwise condition (D1xD2, D1xD3, D2xD3 value
           pairs), L3 full composition (D1xD2xD3), L4 overall.
Scopes     all test risk objects, seen compositions, held-out compositions (SS.SP held_out); training scope is left out (Risk-IoU ~0.99).
Unit       one test risk object; Y = its Risk-IoU averaged over the finished SEL runs (out/sel/metrics.json); features = feat_img v2 (mean over
           the object's scored frames).  13 features in 5 categories (Appearance, Spatial, Motion, Environment, Interaction).
Per group  (a) distribution: mean, median, sd, IQR, decile histogram on the overall deciles, profile = mean overall percentile - 0.5
           (b) association: Spearman(feature, Y), event (basic scenario) cluster bootstrap CI and p, BH-FDR within (scope, level); n >= 8
               objects from >= 3 events.  Scene-level features (brightness, visibility) are shared by all objects of a clip, so the
               bootstrap resamples whole events, never single objects.
           (c) explanatory contribution: OLS of Y on the 13 standardised ranks, R^2 split per feature by Shapley / LMG (all 2^13 subsets,
               from the rank correlation matrix), summed per category; n >= 40 (>= 3 objects per predictor).  Bootstrap CI for n >= 100.
Seen vs held-out  groups with >= 8 objects in both scopes: d = rho_seen - rho_heldout with independent event bootstraps.
Checks     overall feature rank correlations, VIF, pos_y vs dist, brightness vs visibility, flow vs uncompensated flow.
    python feat_cond.py   -> out/feat/cond.json"""
import itertools
import json
import os
from math import factorial

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import cc_run as C
import cc_status
import feat_img as FI
import sel_split as SS

OUT = os.path.join(FI.OUT, 'cond.json')
FE = FI.FEATS
CAT = {'Appearance': ['size', 'contrast', 'visible'], 'Spatial': ['pos_x', 'pos_y', 'dist'],
       'Motion': ['flow', 'flow_lat', 'traj', 'accel'], 'Environment': ['bright', 'visib'], 'Interaction': ['relvel']}
DIMS = {'D1': 'type', 'D2': 'behaviour', 'D3': 'junction'}
B = 300
NMIN, EMIN, NLMG, NCI = 8, 3, 40, 100
P = len(FE)


def load():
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
    F = pd.read_parquet(FI.CACHE)
    F = F[F.fver == FI.FVER].merge(X[['variant', 'frame', 'obj']].drop_duplicates(), on=['variant', 'frame', 'obj'])
    fo = F.groupby(['variant', 'obj'])[FE + ['flow_raw']].mean()
    yo = X.groupby(['variant', 'obj', 'run']).risk_iou.mean().unstack()
    o = yo.mean(1).rename('y').to_frame().join(fo, how='inner').join(lab, how='inner').dropna(subset=FE).reset_index()
    o['ho'] = o.c.isin(set(SS.SP['held_out']))
    return o, len(yo.columns)


def ranks(A):
    return np.apply_along_axis(rankdata, 0, A)


def spear_mat(Xr, yr):
    """Xr (n x p) ranks, yr (n) ranks -> Spearman per column (nan for constant columns)"""
    xc, yc = Xr - Xr.mean(0), yr - yr.mean()
    den = np.sqrt((xc ** 2).sum(0) * (yc ** 2).sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (xc * yc[:, None]).sum(0) / den, np.nan)


def boot_ix(ev, rng, b=B):
    u = np.unique(ev)
    pos = {e: np.flatnonzero(ev == e) for e in u}
    return [np.concatenate([pos[e] for e in rng.choice(u, len(u))]) for _ in range(b)]


SUBSETS = {k: np.array(list(itertools.combinations(range(P), k)), dtype=int).reshape(-1, k) for k in range(1, P + 1)}
MASKS = {k: (1 << S).sum(1) for k, S in SUBSETS.items()}
ALL = np.arange(1 << P)
PC = np.array([bin(m).count('1') for m in ALL])
WT = np.array([factorial(k) * factorial(P - k - 1) / factorial(P) if k < P else 0 for k in range(P + 1)])


def r2_all(R):
    """R ((p+1) x (p+1)) correlation matrix, last row/col = y -> R^2 of every feature subset, indexed by bitmask (batched solves)"""
    out = np.zeros(1 << P)
    for k in range(1, P + 1):
        S = SUBSETS[k]
        Rss = R[S[:, :, None], S[:, None, :]] + 1e-8 * np.eye(k)
        r = R[S, P]
        b = np.linalg.solve(Rss, r[..., None])[..., 0]
        out[MASKS[k]] = np.clip((b * r).sum(1), 0, 1)
    return out


def shapley(Xr, yr):
    keep = Xr.std(0) > 0
    Z = np.column_stack([np.where(keep, (Xr - Xr.mean(0)) / np.where(keep, Xr.std(0), 1), 0), (yr - yr.mean()) / (yr.std() or 1)])
    R = np.nan_to_num(np.corrcoef(Z, rowvar=False)) if yr.std() > 0 else np.eye(P + 1)
    np.fill_diagonal(R, 1)
    r2 = r2_all(R)
    phi = np.zeros(P)
    for j in range(P):
        m = ALL[(ALL >> j) & 1 == 0]
        phi[j] = (WT[PC[m]] * (r2[m | (1 << j)] - r2[m])).sum()
    full = float(r2[-1])
    n, p = len(yr), int(keep.sum())
    return phi, full, (1 - (1 - full) * (n - 1) / (n - p - 1)) if n - p - 1 > 0 else None


def bh(ps):
    ps = np.asarray(ps, float)
    q = np.full(len(ps), np.nan)
    ok = ~np.isnan(ps)
    if ok.any():
        v = ps[ok]
        o = np.argsort(v)
        r = v[o] * ok.sum() / (np.arange(ok.sum()) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        t = np.empty(ok.sum())
        t[o] = np.minimum(r, 1)
        q[ok] = t
    return q


def groups(o):
    g = [('L4', 'all', '全部', np.ones(len(o), bool))]
    for d, col in DIMS.items():
        for v in sorted(o[col].unique()):
            g.append(('L1', d + '=' + v, v, (o[col] == v).values))
    for (d1, c1), (d2, c2) in itertools.combinations(DIMS.items(), 2):
        for (v1, v2), h in o.groupby([c1, c2]):
            g.append(('L2', d1 + '×' + d2 + '=' + v1 + ' × ' + v2, v1 + ' × ' + v2, o.index.isin(h.index)))
    for v in sorted(o.c.unique()):
        g.append(('L3', 'c=' + v, v.replace('|', ' × '), (o.c == v).values))
    return g


def main():
    o, nruns = load()
    rng = np.random.default_rng(0)
    Xall = o[FE].values
    pct = ranks(Xall) / len(o)                                    # overall percentile of every object on every feature
    dec = np.quantile(Xall, np.linspace(0, 1, 11), axis=0)
    scopes = {'all': np.ones(len(o), bool), 'seen': ~o.ho.values, 'heldout': o.ho.values}
    G = groups(o)
    cells = {s: {} for s in scopes}
    boots = {s: {} for s in scopes}
    for s, sm in scopes.items():
        for lv, gid, name, gm in G:
            m = sm & gm
            n = int(m.sum())
            if n == 0:
                continue
            X, y, ev = Xall[m], o.y.values[m], o.event.values[m]
            c = dict(lv=lv, n=n, ne=int(len(np.unique(ev))), y=float(y.mean()), ysd=float(y.std()),
                     mean=X.mean(0).round(5).tolist(), med=np.median(X, 0).round(5).tolist(), sd=X.std(0).round(5).tolist(),
                     q1=np.quantile(X, .25, 0).round(5).tolist(), q3=np.quantile(X, .75, 0).round(5).tolist(),
                     prof=(pct[m].mean(0) - 0.5).round(4).tolist(),
                     hist=[np.histogram(X[:, j], bins=np.unique(dec[:, j]))[0].tolist() for j in range(P)])
            if n >= NMIN and c['ne'] >= EMIN:
                Xr, yr = ranks(X), rankdata(y)
                rho = spear_mat(Xr, yr)
                bs = np.array([spear_mat(ranks(X[ix]), rankdata(y[ix])) for ix in boot_ix(ev, rng)])
                with np.errstate(invalid='ignore'):
                    lo, hi = np.nanquantile(bs, .025, 0), np.nanquantile(bs, .975, 0)
                    p = np.minimum(1, 2 * np.minimum(np.nanmean(bs <= 0, 0), np.nanmean(bs >= 0, 0)))
                p = np.where(np.isnan(rho), np.nan, np.maximum(p, 1 / B))
                c.update(rho=np.round(rho, 4).tolist(), lo=np.round(lo, 4).tolist(), hi=np.round(hi, 4).tolist(), p=np.round(p, 5).tolist())
                boots[s][gid] = bs
                if n >= NLMG:
                    phi, full, adj = shapley(Xr, yr)
                    c.update(lmg=np.round(phi, 4).tolist(), r2=round(full, 4), r2adj=None if adj is None else round(adj, 4))
                    if n >= NCI:
                        bl = []
                        for ix in boot_ix(ev, rng, 100):
                            bl.append(shapley(ranks(X[ix]), rankdata(y[ix]))[0])
                        bl = np.array(bl)
                        c.update(lmg_lo=np.round(np.quantile(bl, .025, 0), 4).tolist(), lmg_hi=np.round(np.quantile(bl, .975, 0), 4).tolist())
            cells[s][gid] = c
        for lv in ('L1', 'L2', 'L3', 'L4'):
            ids = [g for g in cells[s] if cells[s][g]['lv'] == lv and 'p' in cells[s][g]]
            if ids:
                q = bh(np.concatenate([cells[s][g]['p'] for g in ids])).reshape(len(ids), P)
                for g, qq in zip(ids, q):
                    cells[s][g]['q'] = [None if np.isnan(x) else round(float(x), 5) for x in qq]
        for g in cells[s].values():
            for k in ('rho', 'lo', 'hi', 'p'):
                if k in g:
                    g[k] = [None if x is None or (isinstance(x, float) and np.isnan(x)) else x for x in g[k]]
        print(s, 'groups', len(cells[s]), 'with rho', sum('rho' in g for g in cells[s].values()), 'with LMG', sum('lmg' in g for g in cells[s].values()))
    # seen vs held-out
    sv = {}
    for gid in boots['seen']:
        if gid not in boots['heldout']:
            continue
        a, b = cells['seen'][gid], cells['heldout'][gid]
        d = np.array([np.nan if x is None or y is None else x - y for x, y in zip(a['rho'], b['rho'])])
        bd = boots['seen'][gid] - boots['heldout'][gid]
        with np.errstate(invalid='ignore'):
            lo, hi = np.nanquantile(bd, .025, 0), np.nanquantile(bd, .975, 0)
            p = np.maximum(np.minimum(1, 2 * np.minimum(np.nanmean(bd <= 0, 0), np.nanmean(bd >= 0, 0))), 1 / B)
        sv[gid] = dict(lv=a['lv'], d=[None if np.isnan(x) else round(float(x), 4) for x in d], lo=[None if np.isnan(x) else round(float(x), 4) for x in lo],
                       hi=[None if np.isnan(x) else round(float(x), 4) for x in hi], p=[None if np.isnan(x) else float(x) for x in np.where(np.isnan(d), np.nan, p)])
    for lv in ('L1', 'L2', 'L3', 'L4'):
        ids = [g for g in sv if sv[g]['lv'] == lv]
        if ids:
            q = bh(np.array([[np.nan if x is None else x for x in sv[g]['p']] for g in ids]).ravel()).reshape(len(ids), P)
            for g, qq in zip(ids, q):
                sv[g]['q'] = [None if np.isnan(x) else round(float(x), 5) for x in qq]
    # checks
    Xr = ranks(Xall)
    fc = np.corrcoef(Xr, rowvar=False)
    vif = np.diag(np.linalg.pinv(fc)).tolist()
    sp = lambda a, b: float(np.corrcoef(rankdata(o[a]), rankdata(o[b]))[0, 1])
    clip_share = float(o.groupby('variant').bright.nunique().eq(1).mean())
    names = {g[1]: g[2] for g in G}
    json.dump(dict(feats=FE, cats=CAT, scopes=list(scopes), cells=cells, sv=sv, names=names, n_obj=int(len(o)), n_runs=nruns,
                   n_ho=int(o.ho.sum()), B=B, nmin=NMIN, emin=EMIN, nlmg=NLMG, nci=NCI, dec=np.round(dec, 4).T.tolist(),
                   checks=dict(fcorr=np.round(fc, 3).tolist(), vif=np.round(vif, 2).tolist(), posy_dist=sp('pos_y', 'dist'), bright_visib=sp('bright', 'visib'),
                               flow_raw=sp('flow', 'flow_raw'), flow_relvel=sp('flow', 'relvel'), size_dist=sp('size', 'dist'),
                               objs_per_clip=float(o.groupby('variant').size().mean()), clips=int(o.variant.nunique()), events=int(o.event.nunique()),
                               same_scene_value=clip_share)), open(OUT, 'w'))
    print('saved', OUT, 'objects', len(o), 'runs', nruns)
    a = cells['all']['all']
    print('overall rho', dict(zip(FE, a['rho'])))
    print('overall LMG', dict(zip(FE, a['lmg'])), 'R2', a['r2'], a['r2adj'])


if __name__ == '__main__':
    main()
