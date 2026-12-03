"""Round-to-round sensitivity of Risk-IoU to image features and ISO conditions for /iso/selr (user 11-28: "as in stage 1, see whether the
next round improved on the image features and the composition conditions, i.e. is no longer so sensitive to them").
Unit       one test risk object (test root); Y = its Risk-IoU (mean over its scored frames) in ONE run; features = feat_img (mean over the
           object's scored frames), the same objects and features as sel_r2.py / feat_analysis.py.
Per run    and scope (all / seen / held-out compositions):
           feat   per image feature f: rho_f = Spearman(f, Y); tertiles with cut points fixed on ALL test objects -> mean Y of the Low /
                  Mid / High third and gap_f = Y_high - Y_low  (sensitivity to f = |rho_f|, |gap_f|; the weak side = the lower third mean)
           cond   per ISO condition (D1 type / D2 behaviour / D3 junction value, >= 5 objects): Y_v = mean over its events of the event's
                  object mean; per dimension spread = sd over its values, worst = min, range = max - min
           comp   per composition (event-averaged as cc_status.metrics): macro, sd, mean of the worst quarter
           r2     sel_r2.decompose: adjusted R^2 of Y on D1 + D2 + D3 + N (nearness) + I (other image features) and its LMG shares
           index  S_feat = mean_f |rho_f|,  S_cond = mean over D1..D3 of the condition spread,  R2 = full adjusted R^2
Pairs      round  R1 -> R2 of the same arm (every finished arm)          resel  KEEP -> R2 (seed 0: re-selection vs same data)
           keep   R1 -> KEEP (continued training alone)                   replay with-L0 -> R2 (seed 0: R2 is the no-L0 main track, so delta = dropping L0)
           per pair delta = b - a of every quantity; for |rho_f| and S_feat a paired event-cluster bootstrap (same objects in both runs,
           whole basic scenarios resampled, B = 300) gives a 95 % CI.  Summary over arms: mean delta, number of arms where the
           sensitivity went down, two-sided sign-test p.
    python sel2_sens.py   -> out/sel2/sens.json   (per-run statistics cached in out/sel2/sens_runs.json)"""
import json
import os
from scipy.special import comb

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import cc_run as C
import cc_status
import feat_img as FI
import sel_r2 as R2
import sel_split as SS
from sel2_split import O

OUT, CACHE = os.path.join(O, 'sens.json'), os.path.join(O, 'sens_runs.json')
DIMS = ['type', 'behaviour', 'junction']
SCOPES = ('all', 'seen', 'heldout')
NB = 300


def spearman(x, y):
    a, b = rankdata(x), rankdata(y)
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def load():
    rec = pd.read_parquet(os.path.join(C.R.A.OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].copy()
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    rec['obj'] = rec.obj.astype(str)
    lab = rec.drop_duplicates(['variant', 'obj']).set_index(['variant', 'obj'])[['c', 'event'] + DIMS]
    F = pd.read_parquet(FI.CACHE)
    F['obj'] = F.obj.astype(str)
    return lab, F


def yobj(run):
    x = cc_status.rows('rows_cc_vj_%s_test' % run, ['variant', 'frame', 'obj_id', 'risk', 'risk_iou'])
    if x is None:
        return None, None
    x = x[x.risk == 1].rename(columns={'obj_id': 'obj'})
    x['obj'] = x.obj.astype(str)
    return x.groupby(['variant', 'obj']).risk_iou.mean(), x[['variant', 'frame', 'obj']].drop_duplicates()


def objects(lab, F, frames):
    fo = F.merge(frames, on=['variant', 'frame', 'obj']).groupby(['variant', 'obj'])[FI.FEATS].mean()
    return fo.join(lab, how='inner').dropna(subset=FI.FEATS)


def scope_mask(o, sc, HO):
    return np.ones(len(o), bool) if sc == 'all' else (o.c.isin(HO).values == (sc == 'heldout'))


def run_stats(o, y, cuts, HO):
    out = {}
    for sc in SCOPES:
        m = scope_mask(o, sc, HO) & ~np.isnan(y)
        if m.sum() < 30:
            continue
        s, ys = o[m], y[m]
        feat = {}
        for f in FI.FEATS:
            v = s[f].values
            t = np.ones(len(v), int)                          # ties at a cut point (traj = 0 for props, visible = 1) join the outer third
            t[v >= cuts[f][1]] = 2
            t[v <= cuts[f][0]] = 0
            mean = [float(ys[t == k].mean()) if (t == k).sum() >= 5 else None for k in range(3)]
            feat[f] = dict(rho=spearman(v, ys), lo=mean[0], mid=mean[1], hi=mean[2],
                           gap=None if mean[0] is None or mean[2] is None else mean[2] - mean[0], n=[int((t == k).sum()) for k in range(3)])
        d = s.assign(y=ys)
        cond = {}
        for dim in DIMS:
            g = d.groupby([dim, 'event']).y.mean().groupby(dim)
            cnt = d.groupby(dim).size()
            vals = {k: float(v) for k, v in g.mean().items() if cnt[k] >= 5}
            if len(vals) >= 2:
                a = np.array(list(vals.values()))
                cond[dim] = dict(vals=vals, n={k: int(cnt[k]) for k in vals}, sd=float(a.std()), worst=float(a.min()),
                                 range=float(a.max() - a.min()), worst_v=min(vals, key=vals.get))
        pc = d.groupby(['c', 'event']).y.mean().groupby('c').mean().sort_values()
        q = max(1, len(pc) // 4)
        r2 = R2.decompose(s, ys) if m.sum() >= 60 else None
        out[sc] = dict(n=int(m.sum()), y=float(ys.mean()), feat=feat, cond=cond,
                       comp=dict(macro=float(pc.mean()), sd=float(pc.std()), worstq=float(pc.iloc[:q].mean()), n=int(len(pc))),
                       r2=None if r2 is None else dict(full=r2['adj']['full'], shap=r2['adj']['shap'], d123c=r2['adj']['d123c']),
                       S_feat=float(np.mean([abs(feat[f]['rho']) for f in FI.FEATS])),
                       S_cond=float(np.mean([c['sd'] for c in cond.values()])) if cond else None)
    return out


def boot(o, ya, yb, HO, rng):
    """paired event-cluster bootstrap of delta |rho_f| (b - a) and delta S_feat, per scope"""
    out = {}
    for sc in SCOPES:
        m = scope_mask(o, sc, HO) & ~np.isnan(ya) & ~np.isnan(yb)
        if m.sum() < 30:
            continue
        s, a, b = o[m], ya[m], yb[m]
        ev = s.event.values
        ue = np.unique(ev)
        idx = {e: np.where(ev == e)[0] for e in ue}
        X = s[FI.FEATS].values
        D = np.zeros((NB, len(FI.FEATS)))
        for i in range(NB):
            r = np.concatenate([idx[e] for e in rng.choice(ue, len(ue))])
            D[i] = [abs(spearman(X[r, j], b[r])) - abs(spearman(X[r, j], a[r])) for j in range(len(FI.FEATS))]
        point = np.array([abs(spearman(X[:, j], b)) - abs(spearman(X[:, j], a)) for j in range(len(FI.FEATS))])
        S = D.mean(1)
        out[sc] = dict(n=int(m.sum()), ne=int(len(ue)),
                       feat={f: dict(d=float(point[j]), lo=float(np.percentile(D[:, j], 2.5)), hi=float(np.percentile(D[:, j], 97.5)))
                             for j, f in enumerate(FI.FEATS)},
                       S_feat=dict(d=float(point.mean()), lo=float(np.percentile(S, 2.5)), hi=float(np.percentile(S, 97.5))))
    return out


def sign_p(k, n):
    if n == 0:
        return None
    t = min(k, n - k)
    return float(min(1.0, 2 * sum(comb(n, i, exact=True) for i in range(t + 1)) / 2 ** n))


def main():
    st = json.load(open(os.path.join(O, 'status.json')))
    HO = set(SS.SP['held_out'])
    pairs = []
    for r in st['rows']:
        a = r['arm']
        r1, r2 = r['rounds']['1'], r['rounds']['2']
        if r1['state'] == 'done' and r2['state'] == 'done':
            pairs.append(('round', a, r1['name'], r2['name']))
        k, n = r.get('keep', {}), r.get('l0', {})             # main round 2 = no L0; 'l0' = the with-L0 comparison (seed 0)
        if k.get('state') == 'done':
            if r2['state'] == 'done':
                pairs.append(('resel', a, k['name'], r2['name']))
            if r1['state'] == 'done':
                pairs.append(('keep', a, r1['name'], k['name']))
        if n.get('state') == 'done' and r2['state'] == 'done':
            pairs.append(('replay', a, n['name'], r2['name']))
    runs = sorted({p[2] for p in pairs} | {p[3] for p in pairs})
    lab, F = load()
    Y, fr = {}, []
    for run in runs:
        y, f = yobj(run)
        if y is not None:
            Y[run] = y
            fr.append(f)
    o = objects(lab, F, pd.concat(fr).drop_duplicates()) if fr else None
    cuts = {f: np.percentile(o[f].values, [100 / 3, 200 / 3]) for f in FI.FEATS} if o is not None else {}
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    if cache.get('_n_obj') != (0 if o is None else len(o)):     # object set changed (new runs add frames) -> recompute everything
        cache = {'_n_obj': 0 if o is None else len(o)}
    yv = {run: Y[run].reindex(o.index).values.astype(float) for run in Y}
    for run in Y:
        if run not in cache:
            cache[run] = run_stats(o, yv[run], cuts, HO)
            print('stats', run, {sc: round(d['S_feat'], 3) for sc, d in cache[run].items()})
    json.dump(cache, open(CACHE, 'w'))
    rng = np.random.default_rng(0)
    P = []
    for kind, arm, a, b in pairs:
        if a not in Y or b not in Y:
            continue
        P.append(dict(kind=kind, arm=arm, a=a, b=b, boot=boot(o, yv[a], yv[b], HO, rng)))
    summ = {}
    for kind in ('round', 'resel', 'keep', 'replay'):
        pk = [p for p in P if p['kind'] == kind]
        if not pk:
            continue
        summ[kind] = {}
        for sc in SCOPES:
            pp = [p for p in pk if sc in cache[p['a']] and sc in cache[p['b']]]
            if not pp:
                continue

            def agg(fn):
                d = [fn(cache[p['b']][sc]) - fn(cache[p['a']][sc]) for p in pp]
                d = [x for x in d if x is not None and np.isfinite(x)]
                if not d:
                    return None
                dn = sum(x < 0 for x in d)
                return dict(mean=float(np.mean(d)), down=int(dn), n=len(d), p=sign_p(dn, len(d)))
            g = lambda d, k: None if d is None else d[k]
            S = dict(S_feat=agg(lambda d: d['S_feat']), S_cond=agg(lambda d: d['S_cond'] if d['S_cond'] is not None else np.nan),
                     R2=agg(lambda d: d['r2']['full'] if d['r2'] else np.nan), y=agg(lambda d: d['y']),
                     comp_sd=agg(lambda d: d['comp']['sd']), comp_worstq=agg(lambda d: d['comp']['worstq']),
                     feat={f: dict(absrho=agg(lambda d: abs(d['feat'][f]['rho'])),
                                   gap=agg(lambda d: abs(d['feat'][f]['gap']) if d['feat'][f]['gap'] is not None else np.nan),
                                   lo=agg(lambda d: d['feat'][f]['lo'] if d['feat'][f]['lo'] is not None else np.nan),
                                   hi=agg(lambda d: d['feat'][f]['hi'] if d['feat'][f]['hi'] is not None else np.nan),
                                   sig_down=sum(p['boot'].get(sc, {}).get('feat', {}).get(f, {}).get('hi', 0) < 0 for p in pp),
                                   sig_up=sum(p['boot'].get(sc, {}).get('feat', {}).get(f, {}).get('lo', 0) > 0 for p in pp))
                           for f in FI.FEATS},
                     cond={dim: dict(sd=agg(lambda d: g(d['cond'].get(dim), 'sd') if dim in d['cond'] else np.nan),
                                     worst=agg(lambda d: g(d['cond'].get(dim), 'worst') if dim in d['cond'] else np.nan))
                           for dim in DIMS},
                     shap={k: agg(lambda d: d['r2']['shap'][k] if d['r2'] else np.nan) for k in R2.G})
            S['cond_vals'] = {}
            for dim in DIMS:
                for v in sorted({v for p in pp for v in cache[p['a']][sc]['cond'].get(dim, {}).get('vals', {})}):
                    S['cond_vals'][dim + '=' + v] = agg(lambda d: d['cond'].get(dim, {}).get('vals', {}).get(v, np.nan))
            summ[kind][sc] = S
    json.dump(dict(feats=FI.FEATS, dims=DIMS, groups=R2.G, n_obj=0 if o is None else len(o), cuts={f: c.tolist() for f, c in cuts.items()},
                   pairs=P, runs={r: cache[r] for r in Y}, summary=summ, nb=NB), open(OUT, 'w'))
    print('saved', OUT, len(P), 'pairs', {k: len([p for p in P if p['kind'] == k]) for k in summ})
    for kind, s in summ.items():
        for sc, S in s.items():
            print(kind, sc, 'S_feat', S['S_feat'], 'S_cond', S['S_cond'], 'R2', S['R2'])


if __name__ == '__main__':
    main()
