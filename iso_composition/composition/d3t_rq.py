"""RQ1-RQ3 summary of D3T (user 11-23: one page of figures / tables answering
  RQ1 Evaluation   does cross-composition generalization exist and how good is it
  RQ2 Analysis     which scenario factors and interactions enable the learned transfer ability
  RQ3 Improvement  can that knowledge guide training data selection
Exploratory, D3T runs with a finished dump; collects existing outputs and adds the retrospective selection simulation.

RQ1  per target: mean held-out Risk-IoU over the D3T runs vs Full-64 (3 seeds, all 64 scope compositions trained, targets still unseen);
     familiarity ladder G1-G4 (fam_d3.json / fam_core5.json, raw + composition-matched)
RQ2  d3t_common.json rows (sharing pattern effects) + divcov.json model B (amount vs pairs / singles seen) + interaction model
     (pre-registered: main + D1xD2, D1xD3, D2xD3 products of the single-pattern windows)
RQ3  retrospective selection among the finished D3T runs, no new training:
     score_r computed leave-pair-out (the pair of r never used to fit), selectors
       model     H1 main model, score = mean_t sum_M beta_M x_M[r,t]
       coverage  no fit: mean over targets of k_t (target pairs seen in training)
     -> Spearman(score, held-out macro) with permutation p; top-k (k = 1, 3, 5) actual macro, percentile vs random k-subsets,
        share above the runs' 90th percentile (pre-registered H2 success bar), Full-64 for reference
     composition value: predicted macro gain per 1k windows of each scope composition = sum_t sum_M beta_M [shared(c, t) = M] / 28;
     the total is fixed at 6,000, so only differences between compositions mean anything (shown relative to the scope mean)
    python d3t_rq.py   -> out/d3h/transfer/rq.json"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

import d3t_analyze as A
import d3t_common as CM

TD = A.TD
rng = np.random.default_rng(0)
PAIRS = [(0, 1), (0, 2), (1, 2)]


def beta_within(L, cols):
    """within-target OLS coefficients (no SE)"""
    dm = lambda v: v - v.groupby(L.target).transform('mean')
    X = np.column_stack([dm(L[c]) for c in cols])
    keep = X.std(0) > 0
    b = np.zeros(len(cols))
    b[keep] = np.linalg.lstsq(X[:, keep], dm(L.y).to_numpy(), rcond=None)[0]
    return b


def full_targets(T):
    runs = [dict(name=n) for n in ('D3_FULL_N64', 'D3_FULL_N64_t1', 'D3_FULL_N64_t2')]
    F = A.outcomes(runs, T)
    return F.groupby('target').y.agg(['mean', 'std', 'count'])


def main():
    D = json.load(open(os.path.join(TD, 'design.json')))
    R = json.load(open(os.path.join(TD, 'results.json')))
    L = CM.table().dropna(subset=['y'])
    tg = pd.read_csv(os.path.join(TD, 'targets.csv'))
    runs = sorted(L.run.unique())
    used = {r['name']: {tuple(c.split('|')): x for c, x in r['used_compositions'].items() if x > 0} for r in D['runs']}
    L['k_t'] = [sum(any(c[i] == tt[i] and c[j] == tt[j] for c in used[r]) for i, j in PAIRS) for r, tt in zip(L.run, L.target.str.split('|').map(tuple))]
    L['sc_t'] = [sum(any(c[j] == tt[j] for c in used[r]) for j in range(3)) for r, tt in zip(L.run, L.target.str.split('|').map(tuple))]
    macro = L.groupby('run').y.mean()
    pf = R['per_run']['P_full']

    # ---------- RQ1 ----------
    rec = pd.read_parquet(os.path.join(A.OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].copy()
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    T = rec[rec.c.isin(set(tg.target))][['variant', 'obj', 'event', 'c']]
    F = full_targets(T)
    ev = dict(zip(tg.target, tg.test_events.astype(int)))
    per_t = []
    for t, g in L.groupby('target'):
        per_t.append(dict(target=t, events=ev.get(t), d3t_mean=float(g.y.mean()), d3t_lo=float(g.y.quantile(.1)), d3t_hi=float(g.y.quantile(.9)),
                          d3t_min=float(g.y.min()), d3t_max=float(g.y.max()), full=float(F.loc[t, 'mean']) if t in F.index else None,
                          by_k={int(k): float(h.y.mean()) for k, h in g.groupby('k_t')}, n_k={int(k): int(len(h)) for k, h in g.groupby('k_t')}))
    fam = {s: json.load(open(os.path.join(A.OUT, 'd3h', 'fam', 'fam_%s.json' % s))) for s in ('d3', 'core5')
           if os.path.exists(os.path.join(A.OUT, 'd3h', 'fam', 'fam_%s.json' % s))}
    rq1 = dict(P_full=pf, full_seed_P=json.load(open(os.path.join(A.OUT, 'd3h', 'results.json')))['full']['seed_P'],
               runs=[dict(run=r, pair=int(L[L.run == r].pair.iloc[0]), macro=float(macro[r])) for r in runs], per_target=per_t,
               ladder={s: dict(groups=[{k: g[k] for k in ('group', 'cells', 'comps', 'runs', 'events', 'riou', 'riou_med', 'good', 'acceptable')} for g in f['groups']],
                               matched=f['matched'], runs=len(f['runs'])) for s, f in fam.items()},
               k_pooled={int(k): dict(y=float(g.y.mean()), n=int(len(g)), targets=int(g.target.nunique())) for k, g in L.groupby('k_t')},
               k_within=None)
    # within-target k_t step: y minus target mean, by k_t
    L['y_dm'] = L.y - L.groupby('target').y.transform('mean')
    rq1['k_within'] = {int(k): dict(d=float(g.y_dm.mean()), lo=float(np.percentile([g.y_dm.sample(len(g), replace=True, random_state=i).mean() for i in range(500)], 2.5)),
                                    hi=float(np.percentile([g.y_dm.sample(len(g), replace=True, random_state=i).mean() for i in range(500)], 97.5)), n=int(len(g)))
                       for k, g in L.groupby('k_t')}

    # ---------- RQ2 ----------
    common = json.load(open(os.path.join(TD, 'd3t_common.json')))
    dc = json.load(open(os.path.join(TD, 'divcov.json')))
    Li = L.copy()
    inter = ['D1xD2', 'D1xD3', 'D2xD3']
    Li['D1xD2'], Li['D1xD3'], Li['D2xD3'] = Li.D1 * Li.D2, Li.D1 * Li.D3, Li.D2 * Li.D3
    fi = A.fit(Li, None, A.PATS + inter)
    rq2 = dict(common=common['rows'], divcov=dict(runs=dc['runs'], B=dc['pooled']['B 資料量 ＋ 覆蓋'], E=dc['pooled']['E 全部'], names=dc['names']),
               interaction=dict(cols=A.PATS + inter, beta=fi['beta'], ci_lo=fi.get('ci_lo'), ci_hi=fi.get('ci_hi'), p=fi['p'], p_bh=A.bh([p for p in fi['p'][-3:] if p is not None])))

    # ---------- RQ3 ----------
    pair_of = L.drop_duplicates('run').set_index('run').pair.to_dict()
    sc_model, sc_cov = {}, {}
    for p in sorted(set(pair_of.values())):
        tr = L[L.pair != p]
        b = beta_within(tr, A.PATS)
        for r in [r for r in runs if pair_of[r] == p]:
            g = L[L.run == r]
            sc_model[r] = float((g[A.PATS].to_numpy(float) @ b).mean())
    for r in runs:
        sc_cov[r] = float(L[L.run == r].k_t.mean())
    y = macro.reindex(runs).to_numpy()
    p90 = float(np.percentile(y, 90))
    sel = {}
    for nm, S in (('model', sc_model), ('coverage', sc_cov)):
        s = np.array([S[r] for r in runs])
        rho = stats.spearmanr(s, y).correlation
        perm = np.array([stats.spearmanr(s, rng.permutation(y)).correlation for _ in range(5000)])
        top = {}
        for k in (1, 3, 5):
            idx = np.argsort(-s, kind='stable')[:k]
            m = float(y[idx].mean())
            rnd = np.array([y[rng.choice(len(y), k, replace=False)].mean() for _ in range(20000)])
            top[k] = dict(runs=[runs[i] for i in idx], macro=m, pct=float((rnd < m).mean() * 100), above_p90=int((y[idx] > p90).sum()), rand_mean=float(rnd.mean()))
        sel[nm] = dict(rho=float(rho), p=float((np.abs(perm) >= abs(rho)).mean()), top=top, score={r: S[r] for r in runs})
    # composition value from the full-data fit (descriptive, not cross-fitted)
    b_all = beta_within(L, A.PATS)
    scope = sorted({c for r in D['runs'] for c in r['used_compositions']})
    tt = [tuple(t.split('|')) for t in tg.target]
    val = []
    for c in scope:
        cc = tuple(c.split('|'))
        v = np.zeros(len(A.PATS))
        for t in tt:
            m = A.shared(cc, t)
            if m:
                v[A.PATS.index(m)] += 1
        val.append(dict(comp=c, value=float(v @ b_all / len(tt)), shares={p: int(n) for p, n in zip(A.PATS, v) if n}))
    val.sort(key=lambda d: -d['value'])
    # windows each finished run spent on the top-16 valued compositions vs its macro
    top16 = {d['comp'] for d in val[:16]}
    w_top = {r['name']: sum(x for c, x in r['used_compositions'].items() if c in top16) / 1000 for r in D['runs'] if r['name'] in runs}
    # H2 models (d3h2_design.py, user 11-23): actual held-out macro once dumps finish; verdict rule frozen in h2_decision.json
    h2 = None
    fh = os.path.join(TD, 'h2_design.json')
    if os.path.exists(fh):
        import glob as _g
        HD = json.load(open(fh))
        DEC = json.load(open(os.path.join(TD, 'h2_decision.json'))) if os.path.exists(os.path.join(TD, 'h2_decision.json')) else None
        hr = []
        for f in [fh] + sorted(_g.glob(os.path.join(TD, 'h2_design_*.json'))):
            nm = json.load(open(f))['run']['name']
            o = A.outcomes([dict(name=nm)], T)
            hr.append(dict(name=nm, done=len(o) > 0, macro=float(o.y.mean()) if len(o) else None, targets=int(len(o)),
                           pct=float((y < o.y.mean()).mean() * 100) if len(o) else None,
                           beat_target_mean=float(np.mean([v > L[L.target == t].y.mean() for t, v in zip(o.target, o.y)])) if len(o) else None,
                           per_target=dict(zip(o.target, o.y)) if len(o) else None))
        dn = [r for r in hr if r['done']]
        verdict = None
        if DEC and len(dn) == len(DEC['runs']):
            above = sum(r['macro'] > p90 for r in dn)
            mm = float(np.mean([r['macro'] for r in dn]))
            verdict = 'supported' if above == len(dn) else 'partial' if above or mm > p90 else 'not_supported'
        h2 = dict(name=HD['run']['name'], registered=HD['registered'], fitted_on=len(HD['fitted_on']), predicted=HD['predicted'], runs=hr,
                  done=bool(dn), mean=float(np.mean([r['macro'] for r in dn])) if dn else None, verdict=verdict, decision=DEC,
                  random_mean=float(y.mean()), selected=HD['run']['selected'])
    rq3 = dict(h2=h2, selectors=sel, p90=p90, P_full=pf, beta=dict(zip(A.PATS, b_all.tolist())), comp_value=val,
               top16_windows=dict(rho=float(stats.spearmanr([w_top[r] for r in runs], y).correlation), x={r: w_top[r] for r in runs}))
    out = dict(runs=len(runs), runs_total=R['runs_total'], pairs_complete=int((L.drop_duplicates('run').groupby('pair').size() == 2).sum()),
               rq1=rq1, rq2=rq2, rq3=rq3, now=pd.Timestamp.now().strftime('%Y-%m-%d %H:%M'))
    json.dump(clean(out), open(os.path.join(TD, 'rq.json'), 'w'), ensure_ascii=False)
    print('runs', len(runs), 'P_full %.3f' % pf, 'D3T mean %.3f' % y.mean())
    print('k within', {k: round(v['d'], 3) for k, v in rq1['k_within'].items()})
    print('interaction', [(c, None if b is None else round(b, 4), None if p is None else round(p, 4)) for c, b, p in zip(rq2['interaction']['cols'], fi['beta'], fi['p'])])
    for nm, s in sel.items():
        print(nm, 'rho %.3f p %.4f' % (s['rho'], s['p']), {k: (round(v['macro'], 3), round(v['pct'], 1), v['above_p90']) for k, v in s['top'].items()})
    print('top comps', [(d['comp'], round(d['value'] * 1000, 4)) for d in val[:8]])
    print('top16 windows rho %.3f' % rq3['top16_windows']['rho'])


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


if __name__ == '__main__':
    main()
