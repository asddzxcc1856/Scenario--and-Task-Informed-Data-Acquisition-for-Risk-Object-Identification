"""Composition-sampling experiment, step 3: ID / OOD evaluation and the data of the five figures (user 2026-11-10 pasted plan,
sections 5-7, 10).

Input per run: the test dump of the run's LAST checkpoint on the fixed CS test set, GT boxes (phase1/out/rows_cs_<run>_test, written by
crtp_r2/cs_exp/queue_cs.sh); record Risk-IoU = mean official per-frame Risk-IoU over the frames where the object is a GT risk object
(as capability.py per_record); runs without a dump are skipped.  --dry uses the F463 Risk-IoU for every run
(pipeline check only: F463 was trained on part of the CS test events; nothing it gives is a result).

Composition score r_c = mean over the composition's test EVENTS of the event's mean record Risk-IoU (records of one event are not
independent).  Per run:
  Overall / ID / OOD   macro = mean r_c over all / selected / unselected test compositions (the plan's main number); micro = mean over
                       records (supplement).  OOD of A = N/A.  Gap = ID - OOD.  95 % intervals: test events resampled (500 draws).
  Full reference       A's r_c averaged over the SAME compositions (the run's ID set, the run's OOD set): what training on everything
                       gives on exactly those compositions; deficit = run - Full reference.
Figure data
  fig1   per run ID / OOD / Overall + Full reference on the run's ID and OOD sets
  fig2   per strategy and N: mean and sd over seeds of ID / OOD / Overall (macro), and the training records (data-amount confound)
  fig3   pair frequency (from design.json, no model needed)
  fig4   per run and OOD composition: the 15 pair-seen bits, record counts, r_c and A's r_c
  fig5   per run: pair coverage (pairs of K) vs OOD macro; and OOD compositions grouped All pairs seen / Partially / None
RQ3  OOD compositions whose 15 pairs were all seen: deficit vs Full reference, against compositions with an unseen pair
RQ4  deficit (run r_c - A's r_c, OOD compositions) regressed on the 15 'pair unseen' indicators + run fixed effects; 95 % intervals
     from resampling test compositions (cluster: one composition across runs); per value pair: mean deficit when unseen
Model (user 11-12): --model crtp (default; rows_cs_<run>_test, CRTP with the stage-2 type loss) or det (rows_detcs_<run>_test,
Uncertainty_Modeling Deterministic_Base_Model, no type head, tube = score >= 0.5; baselines_um/cs_exp/queue_det.sh).
    python cs_analyze.py [--dry] [--model det]  ->  out/cs/results[_dry|_det].json"""
import argparse
import glob
import json
import re
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from cs_space import CS as CS6
from capability import P1
from diversity import OUT, clean

NB = 500
SPACE = os.environ.get('CS_SPACE', 'cs')                  # 11-13: 'bpt' = Behavior x Spatial x Temporal space (bpt_space.py), DET only
CKPT = os.environ.get('CS_CKPT', '')                     # 11-13 (bpt): '' = best-by-val dumps rows_detbpt_<run>_test, 'last' = rows_detbptlast_<run>_test -> results_det_last.json
RTAG = SPACE + CKPT
CS = CS6 if SPACE == 'cs' else os.path.join(OUT, SPACE)


def comp_scores(t):
    """t: test records with riou -> r_c and its per-event table"""
    e = t.groupby(['comp', 'event']).riou.mean().reset_index()
    return e.groupby('comp').riou.mean(), e


def macro(rc, comps):
    v = [rc[c] for c in comps if c in rc.index and np.isfinite(rc[c])]
    return float(np.mean(v)) if v else None


def boot(e, sets, rng):
    """95 % intervals of the macro means over each composition set: resample test events"""
    ev = e.event.unique()
    out = {k: [] for k in sets}
    g = {x: y for x, y in e.groupby('event')}
    for _ in range(NB):
        s = pd.concat([g[x] for x in rng.choice(ev, len(ev))])
        rc = s.groupby('comp').riou.mean()
        for k, cs in sets.items():
            m = macro(rc, cs)
            if m is not None:
                out[k].append(m)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) > 10 else None for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--model', default='crtp', choices=['crtp', 'det'])
    a = ap.parse_args()
    if a.model == 'det' and SPACE == 'bpt' and not a.dry:   # 11-14: per-record metrics for the 3-dimension cube view (cs_cube.py)
        from cs_cube import build
        build(SPACE, CKPT)
    D = json.load(open(os.path.join(CS, 'design.json')))
    d = pd.read_parquet(os.path.join(CS, 'records.parquet'))
    T = d[(d.cs_split == 'test') & d.in_K][['variant', 'obj', 'event', 'comp']]
    TX = d[(d.cs_split == 'test') & d.comp.notna()][['variant', 'obj', 'event', 'comp']]   # 11-15: + compositions outside K (no run trains on them)
    s_of, fav_of = {}, {}
    rng = np.random.default_rng(0)
    res, rc_of, fa_of = [], {}, {}
    RBCAT = {}
    if SPACE == 'bpt':
        from bpt_space import RBV
        rbv = pd.read_parquet(RBV)
        RBCAT = dict(zip(rbv.basic_id + '_' + rbv.variant, rbv.category))
    for r in D['runs']:
        if a.dry:
            s = pd.read_csv(os.path.join(OUT, 'cap', 'rb__r2x_tyF463last_gt', 'records.csv'), usecols=['variant', 'obj', 'riou'])
        else:
            fs = sorted(glob.glob(os.path.join(P1, ('rows_cs_%s_test' if a.model == 'crtp' else 'rows_det%s_%%s_test' % RTAG) % r['name'], 'chunk_*.parquet')))
            if not fs:
                continue
            x = pd.concat([pd.read_parquet(f, columns=['variant', 'obj_id', 'risk', 'risk_iou', 'pred_vol']) for f in fs])
            nr = x[x.risk == 0]                 # 11-14: false alarms on non-risk objects, by RiskBench category of the clip
            fa_of[r['name']] = (nr.pred_vol > 0).groupby(nr.variant.map(RBCAT)).mean().to_dict()
            fav_of[r['name']] = (nr.pred_vol > 0).groupby(nr.variant).mean()      # 11-15: per clip, for the outside-K table
            s = x[x.risk == 1].groupby(['variant', 'obj_id']).risk_iou.mean().reset_index().rename(columns={'obj_id': 'obj', 'risk_iou': 'riou'})
        s_of[r['name']] = s
        t = T.merge(s, on=['variant', 'obj'], how='left')
        cov = float(t.riou.notna().mean())
        t = t[t.riou.notna()]
        rc, e = comp_scores(t)
        rc_of[r['name']] = rc
        ids = [c for c in r['comps'] if c in rc.index]
        ood = [c for c in D['test_comps'] if c not in set(r['comps']) and c in rc.index]
        sets = dict(overall=list(rc.index), id=ids, ood=ood)
        idm, oodm = macro(rc, ids), macro(rc, ood) if ood else None
        mic = lambda cs: float(t[t.comp.isin(cs)].riou.mean()) if cs else None
        # 11-15 user: Fig 1 also shows OOD outside K (test compositions no run trains on; A_full included), macro with event-bootstrap CI
        oo = None
        if SPACE == 'bpt' and not a.dry:
            tx = TX[~TX.comp.isin(set(D['test_comps']))].merge(s, on=['variant', 'obj'], how='inner')
            tx = tx[tx.riou.notna()]
            if len(tx):
                rco, eo = comp_scores(tx)
                oo = dict(m=macro(rco, list(rco.index)), ci=boot(eo, {'o': list(rco.index)}, rng)['o'], n_comps=int(len(rco)), n_rec=int(len(tx)), n_ev=int(eo.event.nunique()))
        res.append(dict(ood_out=oo, name=r['name'], strategy=r['strategy'], seed=r['seed'], N=r['N'], records=r['records'], events=r['events'],
                        cov2_K=r['cov2_K'], cov3_K=r['cov3_K'], test_coverage=cov,
                        overall=macro(rc, sets['overall']), id=idm, ood=oodm, gap=None if oodm is None or idm is None else idm - oodm,
                        micro=dict(overall=mic(sets['overall']), id=mic(ids), ood=mic(ood)),
                        ci=boot(e, {k: v for k, v in sets.items() if v}, rng), n_id=len(ids), n_ood=len(ood)))
        print('%-16s N %3d | overall %.3f ID %.3f OOD %s | test records with a score %.0f %%'
              % (r['name'], r['N'], res[-1]['overall'], idm if idm is not None else float('nan'), '%.3f' % oodm if oodm is not None else 'N/A', 100 * cov))
    if not res:
        raise SystemExit('no run has a CS test dump yet (phase1/out/rows_cs_<run>_test)')
    A = rc_of.get('A_full')
    byname = {r['name']: r for r in D['runs']}
    for x in res:
        if A is not None:
            r = byname[x['name']]
            x['full_ref'] = dict(id=macro(A, [c for c in r['comps'] if c in A.index]),
                                 ood=macro(A, [c for c in D['test_comps'] if c not in set(r['comps']) and c in A.index]))
    # fig2: by strategy and N
    f2 = defaultdict(list)
    for x in res:
        f2[(x['strategy'], x['N'])].append(x)
    fig2 = [dict(strategy=s, N=n, n_runs=len(xs), **{k: [float(np.mean([x[k] for x in xs if x[k] is not None])) if any(x[k] is not None for x in xs) else None,
                                                         float(np.std([x[k] for x in xs if x[k] is not None])) if any(x[k] is not None for x in xs) else None]
                                                     for k in ('overall', 'id', 'ood', 'records', 'cov2_K')})
            for (s, n), xs in sorted(f2.items(), key=lambda z: (z[0][0], z[0][1]))]
    # fig4 / fig5 / RQ3 / RQ4: OOD compositions of every run, deficit vs A
    rows = []
    for x in res:
        r = byname[x['name']]
        rc = rc_of[x['name']]
        for p in r['exposure']:
            if p['id'] or p['c'] not in rc.index:
                continue
            rows.append(dict(run=x['name'], strategy=x['strategy'], N=x['N'], c=p['c'], seen=p['seen'], rec=p['rec'], n_pairs=p['n_pairs'],
                             n_triples=p['n_triples'], nu=p['nu'], r=float(rc[p['c']]),
                             full=float(A[p['c']]) if A is not None and p['c'] in A.index else None))
    for w in rows:
        w['group'] = 'all' if w['n_pairs'] == len(D['pairs']) else 'none' if w['n_pairs'] == 0 else 'partial'
        w['deficit'] = None if w['full'] is None else w['r'] - w['full']
    # ---- user 11-14: dose-response of the number of SEEN PAIRS (of len(D['pairs'])) of an OOD composition -> performance on THAT
    #      composition.  Per k: (run, composition) observations, Risk-IoU r_c and r_c - A's r_c (A = all compositions seen: removes how
    #      hard the composition is), 95 % intervals by resampling compositions; slope per extra seen pair with run fixed effects; ID
    #      compositions (the composition itself trained on) as the reference.
    seen_pairs = None
    if rows:
        rng_s = np.random.default_rng(1)
        def cboot(ws, key):
            cs_ = sorted({w['c'] for w in ws})
            if len(cs_) < 2:
                return None
            byc = {c: [w[key] for w in ws if w['c'] == c] for c in cs_}
            bs = [np.mean([v for c in rng_s.choice(cs_, len(cs_)) for v in byc[c]]) for _ in range(1000)]
            return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        lev = []
        for k in range(len(D['pairs']) + 1):
            ws = [w for w in rows if w['n_pairs'] == k]
            if not ws:
                continue
            wd = [w for w in ws if w['deficit'] is not None]
            lev.append(dict(k=k, n=len(ws), n_comps=len({w['c'] for w in ws}), n_runs=len({w['run'] for w in ws}),
                            r=float(np.mean([w['r'] for w in ws])), r_ci=cboot(ws, 'r'),
                            deficit=float(np.mean([w['deficit'] for w in wd])) if wd else None, deficit_ci=cboot(wd, 'deficit') if wd else None))
        idref = []                                   # ID reference: every run's own training compositions
        for x in res:
            if x['name'] == 'A_full' or A is None:
                continue
            rc = rc_of[x['name']]
            idref += [float(rc[c] - A[c]) for c in byname[x['name']]['comps'] if c in rc.index and c in A.index]
        slope = None
        W2 = [w for w in rows if w['deficit'] is not None]
        if len({w['n_pairs'] for w in W2}) > 1:
            runs_ = sorted({w['run'] for w in W2})
            def fit(ws):
                Xs = np.array([[w['n_pairs']] + [1.0 * (w['run'] == q) for q in runs_] for w in ws])
                return np.linalg.lstsq(Xs, np.array([w['deficit'] for w in ws]), rcond=None)[0][0]
            b0 = float(fit(W2))
            cs_ = sorted({w['c'] for w in W2}); byc = {c: [w for w in W2 if w['c'] == c] for c in cs_}
            bs = [fit([w for c in rng_s.choice(cs_, len(cs_)) for w in byc[c]]) for _ in range(500)]
            slope = dict(beta=b0, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=len(W2), n_comps=len(cs_))
        bycat = []
        CAT_ = json.load(open(os.path.join(CS, 'space.json'))).get('category') or {}
        bins = [(0, 6, '≤6'), (7, 8, '7–8'), (9, 9, '9'), (10, 10, '10')]
        for kc in sorted(set(CAT_.values())):
            for lo, hi, lab in bins:
                ws = [w for w in W2 if CAT_.get(w['c']) == kc and lo <= w['n_pairs'] <= hi]
                if ws:
                    bycat.append(dict(cat=kc, bin=lab, n=len(ws), n_comps=len({w['c'] for w in ws}), deficit=float(np.mean([w['deficit'] for w in ws])),
                                      r=float(np.mean([w['r'] for w in ws]))))
        seen_pairs = dict(n_pairs_total=len(D['pairs']), levels=lev, slope=slope, by_cat=bycat,
                          id_ref=dict(n=len(idref), deficit=float(np.mean(idref)) if idref else None))
        print('seen pairs -> OOD composition: ' + '  '.join('k=%d n=%d r=%.3f def=%s' % (l['k'], l['n'], l['r'], '%+.3f' % l['deficit'] if l['deficit'] is not None else '-') for l in lev))
        if slope:
            print('  slope per extra seen pair (run FE): %+.4f [%+.4f, %+.4f]' % (slope['beta'], *slope['ci']))
    # ---- user 11-15: "k=1 ~ k=10 pairwise need more OOD testing for more stable result".  The test dumps already score the test-split
    #      records of the compositions OUTSIDE K (rare compositions, events no run trains on): every run (A_full too) is OOD on them, with
    #      k from 0 to 10.  A is no longer a reference there, so difficulty is removed WITHIN a composition: the same composition is seen
    #      through different k by different runs -> r_dev = r_c - mean over runs of r_c, and the slope r ~ k + composition FE + run FE.
    seen_ext = None
    P_ = len(D['pairs'])
    if s_of:
        KSET = set(D['test_comps'])
        obs = []
        for x in res:
            r = byname[x['name']]
            tr = set(r['comps'])
            seen = {((a, c[a]), (b, c[b])) for c in (q.split('|') for q in tr) for a in range(len(c)) for b in range(a + 1, len(c))}
            t = TX.merge(s_of[x['name']], on=['variant', 'obj'], how='inner')
            for c, g in t.groupby('comp'):
                if c in tr or c in KSET:          # 11-16 user: one setting with Fig 10 -- outside-K OOD compositions only (A_full is OOD too)
                    continue
                v = c.split('|')
                sj = {'s%d%d' % (a, b): int(((a, v[a]), (b, v[b])) in seen) for a in range(len(v)) for b in range(a + 1, len(v))}
                obs.append(dict(run=x['name'], c=c, inK=False, rec=len(g), r=float(g.groupby('event').riou.mean().mean()), k=sum(sj.values()), **sj))   # event macro
        if obs:
            O = pd.DataFrame(obs)
            O['r_dev'] = O.r - O.groupby('c').r.transform('mean')
            O['k_dev'] = O.k - O.groupby('c').k.transform('mean')
            rng_e = np.random.default_rng(2)
            cs_ = O.c.unique(); byc = {c: g for c, g in O.groupby('c')}
            def cb(ws, key):
                cc = ws.c.unique()
                if len(cc) < 2:
                    return None
                byc_k = {c: g[key].values for c, g in ws.groupby('c')}
                bs = [np.concatenate([byc_k[c] for c in rng_e.choice(cc, len(cc))]).mean() for _ in range(1000)]
                return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            lev = []
            for k, g in O.groupby('k'):
                lev.append(dict(k=int(k), n=len(g), n_comps=int(g.c.nunique()), n_runs=int(g.run.nunique()), n_inK=int(g.inK.sum()), rec=int(g.rec.sum()),
                                r=float(g.r.mean()), r_ci=cb(g, 'r'), r_dev=float(g.r_dev.mean()), r_dev_ci=cb(g, 'r_dev')))
            runs_ = sorted(O.run.unique())
            def fit(o):                               # within-composition (demeaned) regression with run dummies: composition FE + run FE
                o = o.copy()
                o['rd'] = o.r - o.groupby('c').r.transform('mean'); o['kd'] = o.k - o.groupby('c').k.transform('mean')
                X = [o.kd.values] + [((o.run == q) - (o.run == q).groupby(o.c).transform('mean')).values.astype(float) for q in runs_[1:]]
                return np.linalg.lstsq(np.column_stack(X), o.rd.values, rcond=None)[0][0]
            slope = None
            if O.k_dev.abs().sum() > 0:
                b0 = float(fit(O))
                bs = [fit(pd.concat([byc[c].assign(c=c + '#%d' % i) for i, c in enumerate(rng_e.choice(cs_, len(cs_)))])) for _ in range(300)]
                slope = dict(beta=b0, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=len(O), n_comps=int(len(cs_)),
                             n_comps_varying=int((O.groupby('c').k.nunique() > 1).sum()))
            # user 11-15: WHICH pairs carry the transfer?  Same within-composition design (composition FE + run FE), regressors = which
            # pair types are seen: (i) all 10 pair types jointly, (ii) three groups: B×P pairs among D1-D3 (3), cross pairs D1-3 × D4/D5 (6),
            # the time pair D4×D5 (1) -- coefficient = gain in Risk-IoU per seen pair of that group
            SJ = [q for q in O.columns if re.fullmatch(r's\d\d', q)]
            nd_ = 1 + max(int(q[2]) for q in SJ)
            O['g_bp'] = O[[q for q in SJ if int(q[2]) < 3]].sum(axis=1)
            O['g_x'] = O[[q for q in SJ if int(q[1]) < 3 <= int(q[2])]].sum(axis=1)
            O['g_t'] = O[[q for q in SJ if int(q[1]) >= 3]].sum(axis=1)
            byc = {c: g for c, g in O.groupby('c')}
            def fitm(o, xs):
                o = o.copy()
                dm = lambda col: (col - col.groupby(o.c).transform('mean')).values.astype(float)
                X = [dm(o[q]) for q in xs] + [dm((o.run == q).astype(float)) for q in runs_[1:]]
                return np.linalg.lstsq(np.column_stack(X), dm(o.r), rcond=None)[0][:len(xs)]
            def bootm(xs, nb=300):
                b0 = fitm(O, xs)
                bs = np.array([fitm(pd.concat([byc[c].assign(c=c + '#%d' % i) for i, c in enumerate(rng_e.choice(cs_, len(cs_)))]), xs) for _ in range(nb)])
                var = {q: int((O.groupby('c')[q].nunique() > 1).sum()) for q in xs}
                return [dict(key=q, beta=float(b0[i]), ci=[float(np.percentile(bs[:, i], 2.5)), float(np.percentile(bs[:, i], 97.5))], n_comps_varying=var[q],
                             share_seen=float(O[q].mean()) if O[q].max() <= 1 else None) for i, q in enumerate(xs)]
            DN = ['D%d' % (i + 1) for i in range(nd_)]
            ptype = bootm(SJ)
            for q in ptype:
                q['label'] = DN[int(q['key'][1])] + '×' + DN[int(q['key'][2])]
                q['group'] = 'bp' if int(q['key'][2]) < 3 else 'x' if int(q['key'][1]) < 3 else 't'
            groups = bootm(['g_bp', 'g_x', 'g_t'])
            for q, lab, npair in zip(groups, ['B×P 內部（D1×D2、D1×D3、D2×D3）', 'B×P × 時間（D1–D3 × D4／D5）', '時間內部（D4×D5）'], [3, 6, 1]):
                q['label'] = lab; q['n_pairs'] = npair
            print('  pair types (joint, within comp): ' + '  '.join('%s %+.3f [%+.3f,%+.3f]' % (q['label'], q['beta'], *q['ci']) for q in ptype))
            print('  groups: ' + '  '.join('%s %+.4f [%+.4f,%+.4f]' % (q['key'], q['beta'], *q['ci']) for q in groups))
            seen_ext = dict(n_pairs_total=P_, pair_types=ptype, pair_groups=groups, levels=lev, slope=slope, n_obs=len(O), n_comps=int(len(cs_)), n_comps_outside_K=int((~O.drop_duplicates('c').inK).sum()),
                            runs=runs_)
            print('seen pairs (extended, K + outside-K test compositions): ' + '  '.join('k=%d n=%d r=%.3f dev=%+.3f' % (l['k'], l['n'], l['r'], l['r_dev']) for l in lev))
            if slope:
                print('  within-composition slope per extra seen pair (comp FE + run FE): %+.4f [%+.4f, %+.4f]' % (slope['beta'], *slope['ci']))
    fig5_groups = defaultdict(list)
    for w in rows:
        fig5_groups[(w['run'], w['group'])].append(w['r'])
    fig5 = dict(runs=[dict(name=x['name'], strategy=x['strategy'], N=x['N'], cov2_K=x['cov2_K'], ood=x['ood'], records=x['records']) for x in res],
                groups=[dict(run=k[0], group=k[1], n=len(v), mean=float(np.mean(v))) for k, v in fig5_groups.items()])
    rq3 = rq4 = None
    W = [w for w in rows if w['deficit'] is not None]
    if W:
        g = defaultdict(list)
        for w in W:
            g[w['group']].append(w['deficit'])
        rq3 = {k: dict(n=len(v), deficit=float(np.mean(v))) for k, v in g.items()}
        X = np.array([[1 - s for s in w['seen']] for w in W], float)
        runs = sorted({w['run'] for w in W})
        F = np.array([[w['run'] == q for q in runs[1:]] for w in W], float)
        y = np.array([w['deficit'] for w in W])
        Z = np.hstack([X, F, np.ones((len(W), 1))])
        beta = np.linalg.lstsq(Z, y, rcond=None)[0][:len(D['pairs'])]
        comps = np.array([w['c'] for w in W])
        uc = np.unique(comps)
        idx = {c: np.where(comps == c)[0] for c in uc}
        bs = []
        for _ in range(NB):
            ii = np.concatenate([idx[c] for c in rng.choice(uc, len(uc))])
            bs.append(np.linalg.lstsq(Z[ii], y[ii], rcond=None)[0][:len(D['pairs'])])
        bs = np.array(bs)
        pv = defaultdict(list)
        for w in W:
            cc = w['c'].split('|')
            for k, (i, j) in enumerate(D['pairs']):
                if not w['seen'][k]:
                    pv['%d|%s|%d|%s' % (i, cc[i], j, cc[j])].append(w['deficit'])
        rq4 = dict(pairs=[dict(i=i, j=j, beta=float(beta[k]), ci=[float(np.percentile(bs[:, k], 2.5)), float(np.percentile(bs[:, k], 97.5))],
                               n_unseen=int(X[:, k].sum())) for k, (i, j) in enumerate(D['pairs'])],
                   values=sorted([dict(pair=k, n=len(v), deficit=float(np.mean(v))) for k, v in pv.items() if len(v) >= 3], key=lambda z: z['deficit']))
    # ---- user 11-13 controls (bpt): (1) covariates and per-category scores, (2) training-seed noise
    controls = None
    S_ = json.load(open(os.path.join(CS, 'space.json')))
    CAT = S_.get('category')
    if CAT:
        byname_r = {x['name']: x for x in res}
        cat_of = lambda c: CAT.get(c, '?')
        # (1a) per run: macro ID / OOD per scenario category (collision / interactive / obstacle) of the test composition
        for x in res:
            r = byname[x['name']]
            rc = rc_of[x['name']]
            sel = set(r['comps'])
            x['by_cat'] = {k: dict(id=macro(rc, [c for c in rc.index if c in sel and cat_of(c) == k]),
                                   ood=macro(rc, [c for c in rc.index if c not in sel and cat_of(c) == k]))
                           for k in sorted(set(CAT.values()))}
            x['covariates'] = dict(events=r['events'], windows=r.get('windows'), cat_share=r.get('cat_share'))
        # (1b) covariate-adjusted strategy effects on the OOD deficit (run r_c - A's r_c on the same composition):
        #      deficit ~ strategy group (reference = B) + test-composition category + run training events + run windows (z-scored);
        #      95 % intervals by resampling test compositions (cluster bootstrap)
        adj = None
        W = [w for w in rows if w['deficit'] is not None]
        if W and len({w['strategy'] for w in W}) > 1:
            grp = lambda w: 'B' if w['strategy'] == 'B' else 'C@B' if w['strategy'] == 'C@B' else 'C N=%d' % w['N']
            gs = sorted({grp(w) for w in W} - {'B'})
            cats = sorted({cat_of(w['c']) for w in W})[1:]
            ev = np.array([byname[w['run']]['events'] for w in W], float)
            wi = np.array([byname[w['run']].get('windows') or 0 for w in W], float)
            z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
            X = np.column_stack([np.ones(len(W))] + [[grp(w) == g for w in W] for g in gs] + [[cat_of(w['c']) == k for w in W] for k in cats] + [z(ev), z(wi)]).astype(float)
            y = np.array([w['deficit'] for w in W])
            names = ['intercept (B)'] + ['%s - B' % g for g in gs] + ['category %s' % k for k in cats] + ['training events (1 sd)', 'training windows (1 sd)']
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
            comps = np.array([w['c'] for w in W]); uc = np.unique(comps); idx = {c: np.where(comps == c)[0] for c in uc}
            bs = []
            for _ in range(NB):
                ii = np.concatenate([idx[c] for c in rng.choice(uc, len(uc))])
                bs.append(np.linalg.lstsq(X[ii], y[ii], rcond=None)[0])
            bs = np.array(bs)
            raw = {g: float(np.mean([w['deficit'] for w in W if grp(w) == g])) for g in gs + ['B']}
            adj = dict(n=len(W), terms=[dict(term=nm, beta=float(b), ci=[float(np.percentile(bs[:, k], 2.5)), float(np.percentile(bs[:, k], 97.5))])
                                        for k, (nm, b) in enumerate(zip(names, beta))], raw_mean_deficit=raw)
        # (2) training-seed replicates: the base run is seed 0; spread of overall / ID / OOD over seeds 0, 1, 2
        reps = []
        for base in sorted({q['base'] for q in D.get('replicates', [])}):
            vals = []
            for nm in [base] + [q['name'] for q in D['replicates'] if q['base'] == base]:
                fs = sorted(glob.glob(os.path.join(P1, 'rows_det%s_%s_test' % (RTAG, nm), 'chunk_*.parquet')))
                if not fs:
                    continue
                xx = pd.concat([pd.read_parquet(f, columns=['variant', 'obj_id', 'risk', 'risk_iou']) for f in fs])
                ss = xx[xx.risk == 1].groupby(['variant', 'obj_id']).risk_iou.mean().reset_index().rename(columns={'obj_id': 'obj', 'risk_iou': 'riou'})
                tt = T.merge(ss, on=['variant', 'obj']).dropna()
                rcq, _ = comp_scores(tt)
                sel = set(byname[base]['comps'])
                vals.append(dict(name=nm, overall=macro(rcq, list(rcq.index)), id=macro(rcq, [c for c in rcq.index if c in sel]),
                                 ood=macro(rcq, [c for c in rcq.index if c not in sel])))
            sd = {k: float(np.std([v[k] for v in vals if v[k] is not None], ddof=1)) if sum(v[k] is not None for v in vals) > 1 else None
                  for k in ('overall', 'id', 'ood')}
            reps.append(dict(base=base, runs=vals, sd=sd))
        controls = dict(adjusted=adj, replicates=reps, pool_category=D.get('pool_category'))
        # ---- user 11-14: RiskBench categories analysed SEPARATELY (mixed training, split analysis): per category, every strategy's
        #      ID / OOD Risk-IoU on that category's test compositions, the OOD deficit vs A on the same compositions (composition
        #      bootstrap), false alarms on non-risk objects of that category's clips, and on unseen non-interactive clips (BPT_testni).
        grp = lambda x: x['strategy'] if x['strategy'] in ('A', 'B', 'C@B') else 'C N%d' % x['N']
        GORD = ['A', 'B', 'C@B'] + ['C N%d' % n for n in sorted({x['N'] for x in res if x['strategy'] == 'C'})]
        ni = {}
        for x in res:
            fs = sorted(glob.glob(os.path.join(P1, 'rows_det%sni%s_%s_test' % (SPACE, CKPT, x['name']), 'chunk_*.parquet')))
            if fs:
                y = pd.concat([pd.read_parquet(f, columns=['variant', 'frame', 'pred_vol']) for f in fs])
                al = y.pred_vol > 0
                ni[x['name']] = dict(object_frames=float(al.mean()), frames=float(al.groupby([y.variant, y.frame]).any().mean()),
                                     clips=float(al.groupby(y.variant).any().mean()), n_clips=int(y.variant.nunique()))
            x['false_alarm'] = dict(by_cat=fa_of.get(x['name']), non_interactive=ni.get(x['name']))
        by_category = {}
        for k in sorted(set(CAT.values())):
            ck = [c for c in D['test_comps'] if cat_of(c) == k]
            rows_k = []
            for g in GORD:
                xs = [x for x in res if grp(x) == g]
                if not xs:
                    continue
                dl = []                              # per-composition OOD deficit vs A, pooled over the group's runs
                if A is not None:
                    for x in xs:
                        sel = set(byname[x['name']]['comps'])
                        rc = rc_of[x['name']]
                        dl += [(c, float(rc[c] - A[c])) for c in ck if c not in sel and c in rc.index and c in A.index]
                ci = None
                if len({c for c, _ in dl}) > 1:
                    cs_ = sorted({c for c, _ in dl}); bymc = {c: [v for cc, v in dl if cc == c] for c in cs_}
                    bs = [np.mean([v for c in rng.choice(cs_, len(cs_)) for v in bymc[c]]) for _ in range(1000)]
                    ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
                mv = lambda key: [x['by_cat'][k][key] for x in xs if x['by_cat'].get(k, {}).get(key) is not None]
                fa = [x['false_alarm']['by_cat'].get(k) for x in xs if x['false_alarm']['by_cat'] and x['false_alarm']['by_cat'].get(k) is not None]
                rows_k.append(dict(group=g, n_runs=len(xs), N=xs[0]['N'], cov2_K=float(np.mean([x['cov2_K'] for x in xs])),
                                   id=float(np.mean(mv('id'))) if mv('id') else None, ood=float(np.mean(mv('ood'))) if mv('ood') else None,
                                   ood_sd=float(np.std(mv('ood'))) if len(mv('ood')) > 1 else None,
                                   n_ood_comps=int(np.mean([sum(1 for c in ck if c not in set(byname[x['name']]['comps'])) for x in xs])),
                                   deficit_vs_A=float(np.mean([v for _, v in dl])) if dl else None, deficit_ci=ci, false_alarm=float(np.mean(fa)) if fa else None))
            by_category[k] = dict(test_comps=len(ck), pool_comps=sum(1 for v in CAT.values() if v == k), groups=rows_k)
            print('category %-11s test comps %2d | ' % (k, len(ck)) + ' | '.join('%s OOD %s def %s' % (r['group'], '%.3f' % r['ood'] if r['ood'] is not None else '-',
                  '%+.3f' % r['deficit_vs_A'] if r['deficit_vs_A'] is not None else '-') for r in rows_k))
        ni_g = []
        for g in GORD:
            v = [ni[x['name']] for x in res if grp(x) == g and x['name'] in ni]
            if v:
                ni_g.append(dict(group=g, n_runs=len(v), **{m: float(np.mean([q[m] for q in v])) for m in ('object_frames', 'frames', 'clips')}))
        rec = pd.read_parquet(os.path.join(CS, 'records.parquet'))
        if 'r_onset' in rec:                         # descriptive profile of each category (all records of the space)
            rec['cat'] = rec.variant.map(RBCAT)
            prof = {}
            for k, g in rec[rec.cat.isin(list(by_category))].groupby('cat'):
                top = lambda col: {str(a): int(b) for a, b in g.groupby(col).event.nunique().sort_values(ascending=False).items()}
                prof[k] = dict(events=int(g.event.nunique()), onset_median=float(g.r_onset.median()), dur_median=float(g.r_dur.median()),
                               onset_q=[float(v) for v in g.r_onset.quantile([.25, .5, .75])], dur_q=[float(v) for v in g.r_dur.quantile([.25, .5, .75])],
                               **{c: top(c) for c in ('type', 'behaviour', 'junction', 'onset', 'dur')})
            controls['category_profile'] = prof
        controls['by_category'] = by_category
        # ---- user 11-15: the same per-category table on the test compositions OUTSIDE K (rare compositions of test events, trained by
        #      no run -- A_full is OOD there too, so "run - A" is a head-to-head comparison, not a deficit to an upper bound).  Category =
        #      the RiskBench category of the record's clip; Risk-IoU macro over compositions; within-record diff = run - mean of all runs on
        #      the same record; k = seen pairs of the composition; false alarm on these clips' non-risk objects.
        TO = d[(d.cs_split == 'test') & d.comp.notna() & ~d.in_K][['variant', 'obj', 'event', 'comp']].copy()
        TO['cat'] = TO.variant.map(RBCAT)
        LO = []
        for x in res:
            if x['name'] not in s_of:
                continue
            tr = set(byname[x['name']]['comps'])
            seen_ = {((a_, c[a_]), (b_, c[b_])) for c in (q.split('|') for q in tr) for a_ in range(len(c)) for b_ in range(a_ + 1, len(c))}
            t = TO.merge(s_of[x['name']], on=['variant', 'obj'], how='inner').dropna(subset=['riou'])
            t['k'] = [sum(((a_, v[a_]), (b_, v[b_])) in seen_ for a_ in range(len(v)) for b_ in range(a_ + 1, len(v))) for v in (q.split('|') for q in t.comp)]
            t['run'] = x['name']; t['group'] = grp(x)
            LO.append(t)
        out_k = {}
        if LO:
            LO = pd.concat(LO, ignore_index=True)
            LO['dev'] = LO.riou - LO.groupby(['variant', 'obj']).riou.transform('mean')
            for k in ['collision', 'interactive', 'obstacle']:
                Lk = LO[LO.cat == k]
                if not len(Lk):
                    continue
                Ak = Lk[Lk.run == 'A_full'].groupby('comp').riou.mean()
                rows_k = []
                for g in GORD:
                    Lg = Lk[Lk.group == g]
                    if not len(Lg):
                        continue
                    per_run = [Lr.groupby('comp').riou.mean().mean() for _, Lr in Lg.groupby('run')]
                    dl = [] if g == 'A' else [(c, float(v - Ak[c])) for (r_, c), v in Lg.groupby(['run', 'comp']).riou.mean().items() if c in Ak.index]
                    ci = None
                    if len({c for c, _ in dl}) > 1:
                        cs_ = sorted({c for c, _ in dl}); bymc = {c: [v for cc, v in dl if cc == c] for c in cs_}
                        bs = [np.mean([v for c in rng.choice(cs_, len(cs_)) for v in bymc[c]]) for _ in range(1000)]
                        ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
                    fa = [fav_of[r_].reindex(Lr.variant.unique()).mean() for r_, Lr in Lg.groupby('run') if r_ in fav_of]
                    rows_k.append(dict(group=g, n_runs=int(Lg.run.nunique()), N=byname[Lg.run.iloc[0]]['N'], comps=int(Lg.comp.nunique()), records=int(Lg[['variant', 'obj']].drop_duplicates().shape[0]),
                                       riou=float(np.mean(per_run)), riou_sd=float(np.std(per_run)) if len(per_run) > 1 else None,
                                       dev=float(Lg.dev.mean()), k=float(Lg.drop_duplicates(['run', 'comp']).k.mean()),
                                       vs_A=float(np.mean([v for _, v in dl])) if dl else None, vs_A_ci=ci, false_alarm=float(np.nanmean(fa)) if fa else None))
                out_k[k] = dict(comps=int(Lk.comp.nunique()), records=int(Lk[['variant', 'obj']].drop_duplicates().shape[0]), events=int(Lk.event.nunique()), groups=rows_k)
                print('outside-K %-11s comps %2d | ' % (k, out_k[k]['comps']) + ' | '.join('%s r %.3f vsA %s k %.1f' % (r['group'], r['riou'], '%+.3f' % r['vs_A'] if r['vs_A'] is not None else '-', r['k']) for r in rows_k))
        controls['by_category_outK'] = out_k
        controls['non_interactive'] = dict(source='subset_probe_mcr/BPT_testni (out/bpt/testni.json)', groups=ni_g)
        if adj:
            print('adjusted OOD deficit vs B: ' + '; '.join('%s %+.3f [%+.3f, %+.3f]' % (t['term'], t['beta'], *t['ci']) for t in adj['terms'][1:]))
        for q in reps:
            print('train-seed replicates of %s: %d runs, sd overall %s ood %s' % (q['base'], len(q['runs']), q['sd']['overall'], q['sd']['ood']))
    out = dict(dry=a.dry, model=a.model, runs=res, fig2=fig2, fig4=rows, fig5=fig5, rq3=rq3, rq4=rq4, seen_pairs=seen_pairs, seen_pairs_ext=seen_ext, full=A is not None, controls=controls)
    json.dump(clean(out), open(os.path.join(CS, 'results_dry.json' if a.dry else 'results.json' if a.model == 'crtp' else 'results_det%s.json' % ('_' + CKPT if CKPT else '')), 'w'), ensure_ascii=False)
    if SPACE == 'bpt' and CKPT == 'last' and not a.dry:   # 11-15: unseen-pair priority ranking + greedy composition plan (cs_priority.py)
        import cs_priority
        cs_priority.main()


if __name__ == '__main__':
    main()
