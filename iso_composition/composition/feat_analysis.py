"""Image Feature x Scenario Composition x Generalization Performance analysis for /iso/feat (user 11-27 pasted framework).
Models      the finished SEL runs (V-JEPA 2.1 ViT-B + LoRA, out/sel/metrics.json); Y = object Risk-IoU (mean over its scored frames, the
            cc_status rule).  Headline numbers use Y averaged over the runs; per-run statistics give the run-consistency counts.
Scopes      train    = the risk objects in the windows each run trained on (predictions of that run on its own training windows,
                       rows_cc_vj_SEL_<run>_train from out/feat/dump_train.sh; Y = mean over the runs that trained on the object);
            test     = test-root objects of the 64 seen (scope) compositions (independent clips);
            heldout  = test-root objects of the 28 held-out compositions;
            all      = every test-root object (test + held-out + the one other test composition).
Levels      L1 one composition (type | behaviour | junction), L2 one condition (24), L3 one condition pair (110), L4 everything.
Features    feat_img.FEATS, per object = median over its scored frames (traj is per object).
Statistics  per (scope, group, feature):
            rs   sample-weighted   Spearman over all objects of the group (big compositions weigh more);
            rc   composition-weighted   mean over the group's compositions (>= 5 objects) of the within-composition Spearman
                 (every composition counts once, and differences between compositions cannot create the correlation);
            dhl  mean Y of the High tertile - Low tertile (cut points from all test objects, same for every cell);
            95 % CI: rs by cluster bootstrap over basic scenarios (events), rc by bootstrap over the compositions, B = 200; p = two-sided bootstrap sign share; q = Benjamini-Hochberg
            within (scope, level, statistic);  pos = number of runs whose own estimate has the same sign.
Interaction per scope, every feature pair (78): Y ~ b0 + b1 z1 + b2 z2 + b3 z1 z2 with z = standardised ranks; b3 pooled ("sample") and
            after removing composition means from Y, z1, z2, z1 z2 ("within"); same bootstrap.  This is feature x feature, not the
            ISO condition pairs of L3.
rp          (L4 only) composition-weighted partial Spearman controlling for distance (does the feature matter beyond nearness?).
fcorr       feature x feature Spearman per scope (collinearity: size, distance and image height move together).
D_f         |rho_test - rho_heldout| and |rho_train - rho_heldout| per feature (L4); CI of the signed difference from the two
            independent bootstraps (the difference is real when it excludes 0).
    python feat_analysis.py   -> out/feat/analysis.json"""
import json
import os
import re
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import cc_run as C
import cc_status
import feat_img as FI
import sel_split as SS
from sel_gap import conds

OUT = FI.OUT
FEATS = FI.FEATS
B = 200
NMIN = 5
SCOPES = ['train', 'test', 'heldout', 'all']
rng = np.random.default_rng(0)


def spear(X, y):
    """X (n, f), y (n) -> Spearman per column (nan when constant / n < NMIN)"""
    if len(y) < NMIN:
        return np.full(X.shape[1], np.nan)
    R = rankdata(X, axis=0)
    r = rankdata(y)
    R = R - R.mean(0)
    r = r - r.mean()
    d = np.sqrt((R ** 2).sum(0) * (r ** 2).sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(d > 0, (R * r[:, None]).sum(0) / d, np.nan)


def within(X, y, comp, each=False):
    """mean over compositions (>= NMIN objects) of the within-composition Spearman (each: also the per-composition array)"""
    rs = np.array([spear(X[i], y[i]) for i in comp if len(i) >= NMIN]).reshape(-1, X.shape[1])
    m = cmean(rs)
    return (m, rs) if each else m


def partial(X, y, comp, k):
    """per composition (>= NMIN objects): partial Spearman of every feature with y controlling for feature k"""
    out = []
    for i in comp:
        if len(i) < NMIN:
            continue
        Xi = X[i]
        ry, rk = spear(Xi, y[i]), spear(Xi, Xi[:, k])
        rky = ry[k]
        with np.errstate(invalid='ignore', divide='ignore'):
            out.append((ry - rk * rky) / np.sqrt((1 - rk ** 2) * (1 - rky ** 2)))
    return np.array(out).reshape(-1, X.shape[1])


def cmean(rs):
    with np.errstate(invalid='ignore'):
        return np.where(np.isfinite(rs).any(0), np.nanmean(np.where(np.isfinite(rs), rs, np.nan), 0), np.nan) if len(rs) else \
            np.full(rs.shape[1], np.nan)


def comp_boot(rs):
    """bootstrap over compositions of the composition-weighted mean"""
    if len(rs) < 3:
        return None
    return [cmean(rs[rng.integers(0, len(rs), len(rs))]) for _ in range(B)]


def comp_idx(cs):
    d = {}
    for i, c in enumerate(cs):
        d.setdefault(c, []).append(i)
    return [np.array(v) for v in d.values()]


def tert(X, cut):
    """0 / 1 / 2 = Low / Mid / High by the common cut points; ties at a cut point (e.g. visible = 1) go to High when the top cut is
    the maximum, so High is never empty only because of ties"""
    z = np.ones(X.shape, int)
    for j in range(X.shape[1]):
        lo = X[:, j] <= cut[0][j] if cut[0][j] < cut[2][j] else X[:, j] < cut[0][j]        # e.g. visible: >= 1/3 of objects at 1
        hi = X[:, j] > cut[1][j] if cut[1][j] < cut[2][j] else (X[:, j] >= cut[1][j]) & ~lo
        z[lo, j], z[hi, j] = 0, 2
    return z


def dhl(X, y, cut):
    z = tert(X, cut)
    lo, hi = z == 0, z == 2
    with np.errstate(invalid='ignore'):
        a = np.array([y[hi[:, j]].mean() if hi[:, j].any() else np.nan for j in range(X.shape[1])])
        b = np.array([y[lo[:, j]].mean() if lo[:, j].any() else np.nan for j in range(X.shape[1])])
    return a - b


def boot_ix(ev):
    """cluster bootstrap index sets over events"""
    u = {}
    for i, e in enumerate(ev):
        u.setdefault(e, []).append(i)
    g = [np.array(v) for v in u.values()]
    return [np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))]) for _ in range(B)]


def bh(p):
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.sum():
        v = p[ok]
        o = np.argsort(v)
        r = v[o] * len(v) / np.arange(1, len(v) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        out = np.empty_like(v)
        out[o] = np.minimum(r, 1)
        q[ok] = out
    return q


def ci(draws, est):
    d = np.array(draws)
    with np.errstate(invalid='ignore'):
        lo, hi = np.nanpercentile(d, 2.5, 0), np.nanpercentile(d, 97.5, 0)
        n = np.isfinite(d).sum(0)
        p = np.where(n > 0, 2 * np.minimum((d > 0).sum(0), (d < 0).sum(0)) / np.maximum(n, 1), np.nan)
    p = np.where(np.isfinite(est), np.minimum(p, 1), np.nan)
    return lo, hi, p


def inter(X, y, comp):
    """b3 for every feature pair, pooled and within compositions"""
    Z = rankdata(X, axis=0)
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)
    f = X.shape[1]
    ci_ = comp

    def dm(a):
        a = a.copy()
        for i in ci_:
            a[i] -= a[i].mean(0)
        return a
    yw = dm(y[:, None])[:, 0]
    bs, bw = [], []
    for a in range(f):
        for b in range(a + 1, f):
            M = np.column_stack([np.ones(len(y)), Z[:, a], Z[:, b], Z[:, a] * Z[:, b]])
            bs.append(np.linalg.lstsq(M, y, rcond=None)[0][3])
            Mw = dm(M[:, 1:])
            bw.append(np.linalg.lstsq(Mw, yw, rcond=None)[0][2])
    return np.array(bs), np.array(bw)


def main():
    t0 = time.time()
    SP = SS.SP
    HO, SC = set(SP['held_out']), set(SP['scope'])
    met = json.load(open(os.path.join(SS.O, 'metrics.json')))
    keys = sorted(k[4:] for k in met)
    rec = pd.read_parquet(os.path.join(C.R.A.OUT, 'bpt', 'records.parquet'))
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    rec['obj'] = rec.obj.astype(str)
    lab = rec.drop_duplicates(['variant', 'obj']).set_index(['variant', 'obj'])[['c', 'event', 'cs_split']]
    rows, trained = [], []
    for k in keys:
        for part in ('test', 'train'):
            x = cc_status.rows('rows_cc_vj_SEL_%s_%s' % (k, part), ['variant', 'frame', 'obj_id', 'risk', 'risk_iou'])
            if x is None:
                continue
            x = x[x.risk == 1].rename(columns={'obj_id': 'obj'})
            x['obj'] = x.obj.astype(str)
            x['variant'] = x.variant.str.replace(r'__\d+$', '', regex=True)
            x['run'], x['part'] = k, part
            rows.append(x[['run', 'part', 'variant', 'frame', 'obj', 'risk_iou']])
            if part == 'train':
                trained.append(k)
    X = pd.concat(rows, ignore_index=True)
    fr = X[['variant', 'frame', 'obj']].drop_duplicates()
    F = FI.compute(fr)
    F = F.merge(fr, on=['variant', 'frame', 'obj'])
    fo = F.groupby(['variant', 'obj'])[FEATS].median()
    n_frames_missing = len(fr) - len(F)
    Y = X.groupby(['run', 'part', 'variant', 'obj']).risk_iou.mean().rename('y').reset_index()
    cut = None
    data = {}
    for sc in SCOPES:
        part = 'train' if sc == 'train' else 'test'
        y = Y[Y.part == part]
        o = y.groupby(['variant', 'obj']).y.mean().rename('y').to_frame().join(fo, how='inner').join(lab, how='inner')
        if sc == 'test':
            o = o[o.c.isin(SC)]
        elif sc == 'heldout':
            o = o[o.c.isin(HO)]
        miss = {f: int(o[f].isna().sum()) for f in FEATS}
        for f in FEATS:
            o[f] = o[f].fillna(o[f].median())
        per = y.pivot_table(index=['variant', 'obj'], columns='run', values='y').reindex(o.index)
        data[sc] = (o.reset_index(), per, miss)
    allt = data['all'][0]
    cut = np.array([allt[FEATS].quantile(1 / 3).values, allt[FEATS].quantile(2 / 3).values, allt[FEATS].max().values])
    universe = sorted(set(allt.c) | set(data['train'][0].c))
    groups = {'L4': ['all'], 'L1': universe, 'L2': sorted({s for c in universe for s in conds(c)[0]}),
              'L3': sorted({p for c in universe for p in conds(c)[1]})}
    member = {}
    for c in universe:
        s, p = conds(c)
        for g in ['all', c] + s + p:
            member.setdefault(g, set()).add(c)
    cells, L4boot, inters, bins = {}, {}, {}, {}
    for sc in SCOPES:
        o, per, miss = data[sc]
        Xf = o[FEATS].values.astype(float)
        yv = o.y.values
        P = per.values
        cells[sc] = {}
        for lv, gs in groups.items():
            acc = []
            for g in gs:
                m = o.c.isin(member[g]).values
                if m.sum() == 0:
                    continue
                Xg, yg, cg, eg = Xf[m], yv[m], o.c.values[m], o.event.values[m]
                comp = comp_idx(cg)
                rs, (rc, rce) = spear(Xg, yg), within(Xg, yg, comp, True)
                cell = dict(n=int(m.sum()), nc=len(comp), ne=len(set(eg)), y=float(yg.mean()), med=np.median(Xg, 0), rs=rs, rc=rc,
                            dhl=dhl(Xg, yg, cut))
                if m.sum() >= 3 * NMIN:
                    bs = [spear(Xg[ix], yg[ix]) for ix in boot_ix(eg)]
                    bc = comp_boot(rce)
                    cell['rsl'], cell['rsh'], cell['ps'] = ci(bs, rs)
                    if bc is not None:
                        cell['rcl'], cell['rch'], cell['pc'] = ci(bc, rc)
                    elif len(comp) == 1:                              # one composition: rc = rs, so it takes the event bootstrap
                        cell['rcl'], cell['rch'], cell['pc'] = cell['rsl'], cell['rsh'], np.where(np.isfinite(rc), cell['ps'], np.nan)
                    if g == 'all':
                        L4boot[sc] = (np.array(bs), np.array(bc))
                        pe = partial(Xg, yg, comp, FEATS.index('dist'))
                        cell['rp'] = cmean(pe)
                        bp = comp_boot(pe)
                        if bp is not None:
                            cell['rpl'], cell['rph'], cell['pp'] = ci(bp, cell['rp'])
                pr = P[m]
                ns, nc_ = np.zeros(len(FEATS), int), np.zeros(len(FEATS), int)
                nr = 0
                for j in range(pr.shape[1]):
                    ok = np.isfinite(pr[:, j])
                    if ok.sum() < NMIN:
                        continue
                    nr += 1
                    a, b = spear(Xg[ok], pr[ok, j]), within(Xg[ok], pr[ok, j], comp_idx(cg[ok]))
                    ns += (np.sign(a) == np.sign(rs)) & np.isfinite(a) & (rs != 0)
                    nc_ += (np.sign(b) == np.sign(rc)) & np.isfinite(b) & (rc != 0)
                cell.update(pos_s=ns, pos_c=nc_, nr=nr)
                acc.append((g, cell))
            for st in ('ps', 'pc'):
                allp = np.array([c[st] for _, c in acc if st in c])
                if len(allp):
                    q = bh(allp.ravel()).reshape(allp.shape)
                    i = 0
                    for _, c in acc:
                        if st in c:
                            c['q' + st[1]] = q[i]
                            i += 1
            for g, c in acc:
                cells[sc][g] = {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else v) for k, v in c.items()}
                for k, v in cells[sc][g].items():
                    if isinstance(v, list):
                        cells[sc][g][k] = [None if (x is None or not np.isfinite(x)) else x for x in v]
        comp = comp_idx(o.c.values)
        bs, bw = inter(Xf, yv, comp)
        dbs, dbw = [], []
        for ix in boot_ix(o.event.values):
            a, b = inter(Xf[ix], yv[ix], comp_idx(o.c.values[ix]))
            dbs.append(a)
            dbw.append(b)
        ls, hs, pss = ci(dbs, bs)
        lw, hw, pw = ci(dbw, bw)
        r4 = lambda a: [None if not np.isfinite(x) else round(float(x), 4) for x in a]
        inters[sc] = dict(bs=r4(bs), bsl=r4(ls), bsh=r4(hs), qs=r4(bh(pss)), bw=r4(bw), bwl=r4(lw), bwh=r4(hw), qw=r4(bh(pw)))
        bins[sc] = []
        Z = tert(Xf, cut)
        for j in range(len(FEATS)):
            z = Z[:, j]
            bins[sc].append([[float(yv[z == b].mean()) if (z == b).any() else None, int((z == b).sum())] for b in range(3)])
    pairs = [[a, b] for a in range(len(FEATS)) for b in range(a + 1, len(FEATS))]
    D = {}
    for a in ('test', 'train'):
        if a not in L4boot or 'heldout' not in L4boot:
            continue
        D[a] = {}
        for st, ix in (('s', 0), ('c', 1)):
            est = np.array(cells[a]['all']['r' + st], float) - np.array(cells['heldout']['all']['r' + st], float)
            d = np.array(L4boot[a][ix], float) - np.array(L4boot['heldout'][ix], float)       # signed difference; D_f = |est|
            with np.errstate(invalid='ignore'):
                D[a][st] = dict(d=r4(est), lo=r4(np.nanpercentile(d, 2.5, 0)), hi=r4(np.nanpercentile(d, 97.5, 0)))
    res = dict(feats=FEATS, scopes=SCOPES, runs=keys, train_runs=trained, groups=groups, cells=cells, inter=inters, pairs=pairs, D=D,
               bins=bins, cut=cut.round(4).tolist(), missing={sc: data[sc][2] for sc in SCOPES}, n_frames_missing=int(n_frames_missing),
               fcorr={sc: data[sc][0][FEATS].corr(method='spearman').round(3).fillna(0).values.tolist() for sc in SCOPES},
               n_runs_obj={sc: int(data[sc][1].notna().sum(1).median()) for sc in SCOPES},
               held_out=sorted(HO), scope=sorted(SC), B=B, nmin=NMIN, t=time.strftime('%F %T'))
    json.dump(res, open(os.path.join(OUT, 'analysis.json'), 'w'))
    print('runs %d (train %d), objects %s, %.0f s' % (len(keys), len(trained), {sc: len(data[sc][0]) for sc in SCOPES}, time.time() - t0))


if __name__ == '__main__':
    main()
