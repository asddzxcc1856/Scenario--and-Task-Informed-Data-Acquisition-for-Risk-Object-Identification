"""Per-run condition-gap analysis for /iso/sel section 6 (user 11-27: "analyse for every selection which single conditions, condition
pairs and whole compositions are missing, whether the test compositions sharing them got worse, and conversely which covered
conditions still got worse; list everything, hide no composition; then feature distributions of training / non-training / test data").
Conditions  composition = type | behaviour | junction; single = (dim, value); pair = two dims with their values.  Universe = every
            condition occurring in the 64 scope compositions, the 28 held-out ones or any test composition (93 compositions).
Status      per run: covered (> 0 training windows), missing-but-in-pool (the pool had it, this selection did not take it), missing-
            not-in-pool (no selection could take it: it occurs only in held-out / test compositions).
Reference   (user 11-27 "not the mean of all runs: the mean of the baselines comparable to it, same number of compositions and same
            data volume") ref(c) = mean Risk-IoU of test composition c over the finished SEL runs other than this one with the same
            composition count and the same risk + non-interactive windows (base <-> its isoK partner, iso <-> the other 64-composition
            iso runs, plus any run that happens to match); None when no comparable run has finished.
Features    frozen V-JEPA 2.1 ViT-B mean tokens (sel_score.py --mode feat), pool = out/sel/feat*, test = out/sel/feat_test*; centred on the
            pool mean and L2-normalised as in sel_split.  Global map = PCA(2) fitted on pool + test; per-composition map = PCA(2) fitted on
            that composition's pool + test windows only.  Points are 8-window segments (pool: sel_split segments; test: same chunking).
            Distances (cosine, 768-d, window level): every test window -> nearest training window of the run, and -> nearest pool window.
Detail      (user 11-27 "click into a composition: split by town, weather, illumination, road surface ... to see whether the selection
            is uneven") per composition x environment dimension value, from the variant name (<town>_..._<Weather preset>_<density>_):
            town, road surface (Wet* / MidRain* / HardRain* -> Wet, else Dry), illumination (Noon / Sunset), weather (Clear, Cloudy,
            Wet = wet road no rain, MidRain = moderate rain, HardRain = heavy rain), background traffic (low / mid / high).  Training side:
            pool windows vs windows this run selected; test side: risk objects and their Risk-IoU (object mean, this run vs the comparable
            baselines).  Per-object Risk-IoU cached in out/sel/gap/perobj.json.
    python sel_gap.py   -> out/sel/gap/<run key>.json, out/sel/gap/feat.json"""
import json
import os
import re

import numpy as np
import pandas as pd

import sel_split as SS

O = os.path.join(SS.O, 'gap')
DIMS = ['type', 'behaviour', 'junction']
PAIRS = ((0, 1), (0, 2), (1, 2))


def sk(d, v):
    return '%d|%s' % (d, v)


def pk(a, b, c):
    p = c.split('|')
    return '%d|%d|%s|%s' % (a, b, p[a], p[b])


def conds(c):
    p = c.split('|')
    return [sk(d, p[d]) for d in range(3)], [pk(a, b, c) for a, b in PAIRS]


ENVD = ['town', 'surface', 'light', 'weather', 'traffic']
ENVN = {'town': '城市', 'surface': '路面', 'light': '光照', 'weather': '天氣', 'traffic': '背景交通'}


def env(v):
    m = re.search(r'_([A-Za-z]+?)(Noon|Sunset)_(low|mid|high)_$', v)
    w = m.group(1).replace('MidRainy', 'MidRain')
    return dict(town='Town' + v.split('_')[0], surface='Wet' if w in ('Wet', 'MidRain', 'HardRain') else 'Dry', light=m.group(2),
                weather=w, traffic=m.group(3))


def perobj(done):
    """(variant, obj) -> Risk-IoU per finished run, same object rule as cc_status.metrics"""
    import cc_status
    f = os.path.join(O, 'perobj.json')
    po = json.load(open(f)) if os.path.exists(f) else {}
    for k in done:
        if k in po:
            continue
        x = cc_status.rows('rows_cc_vj_SEL_%s_test' % k, ['variant', 'obj_id', 'risk', 'risk_iou'])
        if x is None:
            continue
        g = x[x.risk == 1].groupby(['variant', 'obj_id']).risk_iou.mean()
        po[k] = {'%s|%s' % (v, o): float(r) for (v, o), r in g.items()}
    json.dump(po, open(f, 'w'))
    return po


def pca2(X):
    mu = X.mean(0)
    _, _, vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, vt[:2]


def main():
    os.makedirs(O, exist_ok=True)
    SP = SS.SP
    HO, SC = SP['held_out'], SP['scope']
    met = json.load(open(os.path.join(SS.O, 'metrics.json')))
    arms = {}
    for s in (0, 1, 2):
        arms.update(json.load(open(os.path.join(SS.O, 'split_s%d.json' % s)))['arms'])
    S = SS.segments()
    pool_c = S.groupby('c').n.sum().to_dict()
    cv_pool = S.groupby('variant').c.first().to_dict()
    test_c = sorted({c for m in met.values() for c in m['per_comp']})
    U = sorted(set(SC) | set(HO) | set(test_c))
    singles = sorted({x for c in U for x in conds(c)[0]})
    pairs = sorted({x for c in U for x in conds(c)[1]})
    pool_single, pool_pair = {}, {}
    for c, n in pool_c.items():
        for x in conds(c)[0]:
            pool_single[x] = pool_single.get(x, 0) + n
        for x in conds(c)[1]:
            pool_pair[x] = pool_pair.get(x, 0) + n
    done = {k[4:]: m for k, m in met.items() if k[4:] in arms}

    def counts(alloc):
        cs, cp = {}, {}
        for c, n in alloc.items():
            if n <= 0:
                continue
            for x in conds(c)[0]:
                cs[x] = cs.get(x, 0) + n
            for x in conds(c)[1]:
                cp[x] = cp.get(x, 0) + n
        return cs, cp
    cov = {k: counts(a['alloc']) for k, a in arms.items()}
    test_with = {x: [c for c in test_c if x in conds(c)[0] + conds(c)[1] or x == c] for x in singles + pairs}
    for c in test_c:
        test_with.setdefault(c, [c])

    # features
    F = pd.read_parquet(os.path.join(SS.O, 'feat.parquet'))
    X = np.load(os.path.join(SS.O, 'feat_feat.npy')).astype(np.float32)
    F['row'] = np.arange(len(F))
    seg = S.reset_index().rename(columns={'index': 'seg'})
    F = F.merge(seg[['variant', 'st', 'n', 'seg', 'c']], on='variant')
    F = F[(F.win >= F.st) & (F.win < F.st + F.n)]
    mu = X[F.row.values].mean(0)
    norm = lambda A: (A - mu) / (np.linalg.norm(A - mu, axis=1, keepdims=True) + 1e-8)
    XP = norm(X[F.row.values])
    F = F.reset_index(drop=True)
    have_test = os.path.exists(os.path.join(SS.O, 'feat_test.parquet'))
    if have_test:
        rec = pd.read_parquet(os.path.join(SS.O, '..', 'bpt', 'records.parquet'))
        rec = rec[rec.cs_split == 'test']
        vc = (rec.type + '|' + rec.behaviour + '|' + rec.junction).groupby(rec.variant).first()
        T = pd.read_parquet(os.path.join(SS.O, 'feat_test.parquet'))
        XT = np.load(os.path.join(SS.O, 'feat_test_feat.npy')).astype(np.float32)
        T['row'] = np.arange(len(T))
        T['c'] = T.variant.map(vc)
        T = T[T.c.isin(U)].reset_index(drop=True)
        XT = norm(XT[T.row.values])
        T['chunk'] = T.win // SS.SEG
    feat = None
    if have_test:
        m2, P = pca2(np.concatenate([XP, XT]))
        gp, gt = (XP - m2) @ P.T, (XT - m2) @ P.T
        F['gx'], F['gy'] = gp[:, 0], gp[:, 1]
        T['gx'], T['gy'] = gt[:, 0], gt[:, 1]
        F['lx'] = F['ly'] = T['lx'] = T['ly'] = 0.0
        for c in U:
            fi, ti = np.where(F.c.values == c)[0], np.where(T.c.values == c)[0]
            if len(fi) + len(ti) < 3:
                continue
            A = np.concatenate([XP[fi], XT[ti]])
            m3, P3 = pca2(A)
            lp, lt = (XP[fi] - m3) @ P3.T, (XT[ti] - m3) @ P3.T
            F.loc[fi, 'lx'], F.loc[fi, 'ly'] = lp[:, 0], lp[:, 1]
            T.loc[ti, 'lx'], T.loc[ti, 'ly'] = lt[:, 0], lt[:, 1]
        r = lambda v: [round(float(x), 4) for x in v]
        fs = F.groupby('seg').agg(c=('c', 'first'), gx=('gx', 'mean'), gy=('gy', 'mean'), lx=('lx', 'mean'), ly=('ly', 'mean'), n=('n', 'first'))
        ts = T.groupby(['variant', 'chunk']).agg(c=('c', 'first'), gx=('gx', 'mean'), gy=('gy', 'mean'), lx=('lx', 'mean'), ly=('ly', 'mean'), n=('win', 'size')).reset_index()
        Ci = {c: i for i, c in enumerate(U)}
        feat = dict(comps=U, var_explained=None,
                    pool=dict(seg=[int(x) for x in fs.index], c=[Ci[c] for c in fs.c], gx=r(fs.gx), gy=r(fs.gy), lx=r(fs.lx), ly=r(fs.ly), n=[int(x) for x in fs.n]),
                    test=dict(c=[Ci[c] for c in ts.c], gx=r(ts.gx), gy=r(ts.gy), lx=r(ts.lx), ly=r(ts.ly), n=[int(x) for x in ts.n],
                              ho=[c in HO for c in ts.c]))
        json.dump(feat, open(os.path.join(O, 'feat.json'), 'w'))
        # nearest pool window for every test window (run independent)
        nn_pool = np.zeros(len(XT), np.float32)
        for i in range(0, len(XT), 2048):
            nn_pool[i:i + 2048] = 1 - (XT[i:i + 2048] @ XP.T).max(1)

    seg_of = {(v, st): i for i, (v, st) in enumerate(zip(S.variant, S.st))}
    PO = perobj(done)
    rec = pd.read_parquet(os.path.join(SS.O, '..', 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test']
    rec = rec.assign(c=rec.type + '|' + rec.behaviour + '|' + rec.junction, key=rec.variant + '|' + rec.obj.astype(str))
    rec = rec[rec.c.isin(U)]
    EV = {v: env(v) for v in set(S.variant) | set(rec.variant)}
    pool_v = S.groupby('variant').n.sum()
    pool_cv = {}
    for v, n in pool_v.items():
        pool_cv.setdefault(cv_pool[v], []).append((v, int(n)))
    for k, a in arms.items():
        name = 'SEL_' + k
        pcomp = done.get(k, {}).get('per_comp', {})
        cs, cp = cov[k]
        sel_seg = sorted({seg_of[(v, st)] for v, n, st in a['clips']})

        def status(x, have, pool):
            return 'covered' if have.get(x, 0) > 0 else ('missing' if pool.get(x, 0) > 0 else 'not_in_pool')

        comp_runs = sorted(kk for kk in done if kk != k and arms[kk]['n_comps'] == a['n_comps'] and arms[kk]['risk_windows'] == a['risk_windows'])
        ref = {c: float(np.mean([done[kk]['per_comp'][c] for kk in comp_runs if c in done[kk]['per_comp']])) for c in test_c
               if any(c in done[kk]['per_comp'] for kk in comp_runs)}
        comp_wait = sorted(kk for kk in arms if kk not in done and kk != k and arms[kk]['n_comps'] == a['n_comps'])

        def perf(x):
            return [dict(c=c, iou=pcomp.get(c), ref=ref.get(c)) for c in test_with[x]]
        out = dict(key=k, name=name, finished=bool(pcomp), held_out=HO, scope=SC, test=test_c, ref=ref, n_comps=a['n_comps'],
                   comp_runs=[dict(key=kk, held_out=done[kk]['held_out']) for kk in comp_runs], comp_wait=comp_wait,
                   singles=[dict(x=x, win=cs.get(x, 0), pool=pool_single.get(x, 0), st=status(x, cs, pool_single), perf=perf(x)) for x in singles],
                   pairs=[dict(x=x, win=cp.get(x, 0), pool=pool_pair.get(x, 0), st=status(x, cp, pool_pair), perf=perf(x)) for x in pairs],
                   comps=[], sel_seg=sel_seg)
        if have_test:
            tr = F[F.seg.isin(sel_seg)].index.values
            nn_tr = np.zeros(len(XT), np.float32)
            for i in range(0, len(XT), 2048):
                nn_tr[i:i + 2048] = 1 - (XT[i:i + 2048] @ XP[tr].T).max(1)
            dd = pd.DataFrame(dict(c=T.c, tr=nn_tr, pool=nn_pool)).groupby('c').mean()
        for c in U:
            s1, p1 = conds(c)
            al = a['alloc'].get(c, 0)
            out['comps'].append(dict(c=c, scope=c in SC, ho=c in HO, test=c in test_c, pool=pool_c.get(c, 0), win=al,
                                     st='covered' if al > 0 else ('missing' if pool_c.get(c, 0) else 'not_in_pool'),
                                     miss_s=[x for x in s1 if cs.get(x, 0) == 0], miss_p=[x for x in p1 if cp.get(x, 0) == 0],
                                     iou=pcomp.get(c), ref=ref.get(c), perf=perf(c) if c in test_c else [],
                                     d_tr=float(dd.tr[c]) if have_test and c in dd.index else None,
                                     d_pool=float(dd.pool[c]) if have_test and c in dd.index else None))
        tw = {}
        for v, n, st in a['clips']:
            tw[v] = tw.get(v, 0) + n
        po, pb = PO.get(k, {}), [PO[kk] for kk in comp_runs if kk in PO]
        det = {}
        for c in U:
            D = {d: {} for d in ENVD}
            for v, n in pool_cv.get(c, []):
                for d in ENVD:
                    x = D[d].setdefault(EV[v][d], dict(pool=0, win=0, n_obj=0, iou=[], ref=[]))
                    x['pool'] += n
                    x['win'] += tw.get(v, 0)
            for key, v in rec[rec.c == c][['key', 'variant']].itertuples(index=False):
                b_ = [p[key] for p in pb if key in p]
                for d in ENVD:
                    x = D[d].setdefault(EV[v][d], dict(pool=0, win=0, n_obj=0, iou=[], ref=[]))
                    x['n_obj'] += 1
                    if key in po:
                        x['iou'].append(po[key])
                    if b_:
                        x['ref'].append(float(np.mean(b_)))
            for d in ENVD:
                for x in D[d].values():
                    x['iou'] = float(np.mean(x['iou'])) if x['iou'] else None
                    x['ref'] = float(np.mean(x['ref'])) if x['ref'] else None
            det[c] = D
        out['detail'] = det
        out['envd'] = [[d, ENVN[d]] for d in ENVD]
        json.dump(out, open(os.path.join(O, k + '.json'), 'w'), ensure_ascii=False)
    print(len(arms), 'runs,', len(done), 'finished;', len(U), 'compositions,', len(singles), 'singles,', len(pairs), 'pairs; features', have_test)


if __name__ == '__main__':
    main()
