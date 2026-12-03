"""D3T composition-level training familiarity vs performance (user 11-23 pasted plan "B": Composition-level Training Familiarity and
Generalization Analysis).  Analysis only, no training.  Unit = (model, test composition); never average the models first.

Models     every D3T run with a finished test dump (same DET architecture, budget 6,000 risk windows, 32 D1-D3 compositions each);
           LAST checkpoint (D3 rule).  Training of run r = its materialised variants subset_probe_mcr/<run>/train (records with cs_split train).
Scope      core5  the plan's 5 conditions: risk object type (D1, records.type), initial direction (ISO tag), risk object lateral action
                  (ISO tag), ego lateral action (ISO tag), junction (D3, records.junction).  ISO '-' on initial direction / lateral action
                  = static object: the condition does not apply -> left out of the SC / PC denominators (not a value to learn).
           d5     D1 type, D2 behaviour, D3 junction, D4 risk onset, D5 risk duration (the scope of the /iso/rep k groups); all valid.
Performance per (run, record) from the run's dump, then record -> event mean -> composition mean (an event never counts more than once):
  riou   Risk-IoU (primary)            top1   share of the risk object's frames where its max score over 8 steps is the largest in the frame
  auroc  risk object's per-frame max score vs every non-risk object's in the same scenario (threshold-free)
  ba     Balanced Accuracy             valid  share of frames with a non-empty predicted tube on the risk object
  good / acceptable = share of records with Risk-IoU >= 0.5 / >= 0.3 (thresholds fixed here, before looking at any result)
Familiarity per (run, composition):
  SC  seen valid single values / valid singles      PC  seen valid value pairs / valid pairs      FC  full composition in training (0/1)
  fc_ev / fc_rec / fc_fr   training events / records / frames of the full composition
  sc_sup / pc_sup  mean log(1 + training records) over the singles / pairs; pc_min, pc_med, pc_cv, pc_ent  (min, median, CV, normalised
                   entropy of the pair counts)
  group  G1 FC=1;  G2 SC=1, PC=1, FC=0;  G3 SC=1, PC<1;  G4 SC<1   (per model: one composition can sit in different groups)
Training distribution (11-23 user: analyse T1's Gini / effective compositions / evenness per composition, not only overall):
  gini, effective_n = exp(entropy), evenness = effective_n / compositions of the run's risk windows over its training compositions
  (d3p_transfer_rank.py, d3t_rank.json); run-level, so they only enter the per-composition analysis (run FE absorbs them in the cross model).
  Largest-composition share is left out: 0.122-0.126 in every run (cap 750 of 6,000).
  Scope d3 = D1-D3 only, so each of the 28 held-out targets of T1 is one composition.
Statistics
  per composition  across the runs: Spearman and OLS slope of Risk-IoU on each measure (run bootstrap 95 % CI), PC slope controlling SC;
                   BH over compositions per measure
  cross            Y = SC + PC + FC + pc_sup + composition FE + run FE (two-way FE = crossed intercepts u_j, v_m); CI = cluster bootstrap
                   over compositions and over runs (wider reported); MixedLM with a PC random slope per composition (run FE) for the
                   spread of the PC effect; groups G1-G4 raw and composition-matched (within-composition differences, bootstrap over comps)
    python d3t_fam.py   -> out/d3h/fam/fam_<scope>.json, cells_<scope>.csv"""
import glob
import itertools
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from capability import P1
from diversity import CORE, OUT

warnings.filterwarnings('ignore')
FD = os.path.join(OUT, 'd3h', 'fam')
SP = '/media/hcis-s25/data/wang/RiskBench/subset_probe_mcr'
SCOPES = {'core5': (['type', 'init_dir', 'risk_lat', 'ego_lat', 'junction'], ['風險物件類型', '初始方向', '風險物件橫向動作', '自車橫向動作', '路口']),
          'd5': (['type', 'behaviour', 'junction', 'onset', 'dur'], ['D1 類型', 'D2 行為', 'D3 路口', 'D4 風險開始', 'D5 風險長度']),
          'd3': (['type', 'behaviour', 'junction'], ['D1 類型', 'D2 行為', 'D3 路口'])}
DIST = ['gini', 'effective_n', 'evenness']       # run-level training distribution (table T1 on /iso/d3t), same for every composition of a run
MEAS = ['SC', 'PC', 'FC', 'fc_ev', 'sc_sup', 'pc_sup', 'pc_min'] + DIST
METRICS = ['riou', 'top1', 'auroc', 'ba', 'valid']
NB = 1000
rng = np.random.default_rng(0)


def records():
    rec = pd.read_parquet(os.path.join(OUT, 'bpt', 'records.parquet'))
    V = {(v['key'], v['obj']): v['v'] for v in map(json.loads, open(os.path.join(OUT, 'scen_vectors.jsonl'))) if v['ds'] == 'rb'}
    tag = lambda a, b, c: '/'.join(sorted(x.split(' > ')[-1] for x in V.get((a, '%.1f' % b), {}).get(c, []))) or '-'
    for col, c in [('init_dir', CORE[1]), ('risk_lat', CORE[2]), ('ego_lat', CORE[3])]:
        rec[col] = [tag(a, b, c) for a, b in zip(rec.variant, rec.obj)]
    rec['c3'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    return rec


def runs():
    return sorted(os.path.basename(d)[len('rows_detd3_'):-len('_test')] for d in glob.glob(os.path.join(P1, 'rows_detd3_D3T_*_test'))
                  if os.path.exists(os.path.join(d, 'done')))


def perf(run):
    """per test record of the run: riou, top1, auroc, ba, valid (cached per run)"""
    os.makedirs(FD, exist_ok=True)
    fn = os.path.join(FD, 'perf_%s.parquet' % run)
    if os.path.exists(fn):
        return pd.read_parquet(fn)
    S = ['s%d' % k for k in range(8)]
    x = pd.concat([pd.read_parquet(f, columns=['variant', 'frame', 'obj_id', 'slot', 'risk', 'risk_iou', 'ba', 'pred_vol'] + S)
                   for f in sorted(glob.glob(os.path.join(P1, 'rows_detd3_%s_test' % run, 'chunk_*.parquet')))])
    x['smax'] = x[S].max(1)
    r = x[x.risk == 1]
    m = r.groupby(['variant', 'obj_id']).agg(riou=('risk_iou', 'mean'), ba=('ba', 'mean')).reset_index()
    v = r.assign(valid=(r.pred_vol > 0).astype(float)).groupby(['variant', 'obj_id']).valid.mean().rename('valid')
    s = x[x.slot >= 0]
    fm = s.groupby(['variant', 'frame']).smax.max().rename('fmax')
    rs = s[s.risk == 1].join(fm, on=['variant', 'frame'])
    t1 = (rs.smax >= rs.fmax - 1e-9).groupby([rs.variant, rs.obj_id]).mean().rename('top1')
    neg = {k: g.smax.to_numpy() for k, g in s[s.risk != 1].groupby('variant')}
    au = {}
    for (vv, o), g in rs.groupby(['variant', 'obj_id']):
        n = neg.get(vv, np.zeros(0))
        au[(vv, o)] = float(roc_auc_score(np.r_[np.ones(len(g)), np.zeros(len(n))], np.r_[g.smax.to_numpy(), n])) if len(n) else np.nan
    m = m.join(v, on=['variant', 'obj_id']).join(t1, on=['variant', 'obj_id'])
    m['auroc'] = [au.get((a, b), np.nan) for a, b in zip(m.variant, m.obj_id)]
    m = m.rename(columns={'obj_id': 'obj'})
    m.to_parquet(fn)
    return m


def familiarity(tr, comps, dims):
    """per composition (tuple of values): SC, PC, FC, supports, group given the training records tr"""
    n1 = [tr[d].value_counts().to_dict() for d in dims]
    n2 = {(i, j): tr.groupby([dims[i], dims[j]]).size().to_dict() for i, j in itertools.combinations(range(len(dims)), 2)}
    full = tr.groupby(dims).agg(ev=('event', 'nunique'), rec=('event', 'size'), fr=('n_frames', 'sum'))
    out = []
    for c in comps:
        ok = [i for i, v in enumerate(c) if v != '-']
        s = np.array([n1[i].get(c[i], 0) for i in ok])
        pr = list(itertools.combinations(ok, 2))
        p = np.array([n2[(i, j)].get((c[i], c[j]), 0) for i, j in pr], float)
        fc = full.loc[c] if c in full.index else None
        SC, PC, FC = float((s > 0).mean()), float((p > 0).mean()) if len(p) else 1.0, int(fc is not None)
        pp = p / p.sum() if p.sum() > 0 else p
        ent = float(-(pp[pp > 0] * np.log(pp[pp > 0])).sum() / np.log(len(p))) if len(p) > 1 and p.sum() > 0 else np.nan
        out.append(dict(SC=SC, PC=PC, FC=FC, fc_ev=int(fc.ev) if FC else 0, fc_rec=int(fc.rec) if FC else 0, fc_fr=int(fc.fr) if FC else 0,
                        sc_sup=float(np.log1p(s).mean()), pc_sup=float(np.log1p(p).mean()) if len(p) else np.nan,
                        pc_min=float(p.min()) if len(p) else np.nan, pc_med=float(np.median(p)) if len(p) else np.nan,
                        pc_cv=float(p.std() / p.mean()) if len(p) and p.mean() > 0 else np.nan, pc_ent=ent,
                        n_single=len(ok), n_pair=len(pr), unseen_single=[dims[i] + '=' + c[i] for i, k in zip(ok, s) if k == 0],
                        unseen_pair=[dims[i] + '=' + c[i] + ' × ' + dims[j] + '=' + c[j] for (i, j), k in zip(pr, p) if k == 0],
                        group='G1' if FC else 'G2' if SC == 1 and PC == 1 else 'G3' if SC == 1 else 'G4'))
    return out


def clean(o):
    """NaN / inf -> None so the JSON is valid for browsers"""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def dist_overall(C, ho):
    """model level (like table T5(a)): run mean Risk-IoU over the held-out compositions vs each DIST metric (Pearson and Spearman),
    and the DIST metric vs the run's mean held-out PC / SC (they are NOT independent at this level)"""
    H = C[C.comp.isin(ho)].groupby('run').agg(riou=('riou', 'mean'), PC=('PC', 'mean'), SC=('SC', 'mean'), **{m: (m, 'first') for m in DIST})
    out = {}
    for m in DIST:
        r, p = stats.pearsonr(H[m], H.riou); rs, ps = stats.spearmanr(H[m], H.riou)
        out[m] = dict(r=float(r), p=float(p), rho=float(rs), p_rho=float(ps), r_pc=float(stats.pearsonr(H[m], H.PC)[0]), n_comp=len(ho), runs=len(H))
    r, p = stats.pearsonr(H.PC, H.riou)
    out['PC'] = dict(r=float(r), p=float(p))
    return out


def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); q = np.empty_like(p); n = len(p)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def ols(y, X):
    b, *_ = np.linalg.lstsq(np.c_[np.ones(len(y)), X], y, rcond=None)
    return b[1:]


def per_comp(C, comps):
    """across the runs, per composition and measure: Spearman, slope with run bootstrap CI; PC slope controlling SC"""
    res = []
    for j, g in C.groupby('comp'):
        y = g.riou.to_numpy(); n = len(g)
        row = dict(comp=j, runs=n, riou=float(y.mean()), riou_sd=float(y.std()), groups=g.group.value_counts().to_dict())
        B = rng.integers(0, n, (NB, n))
        for m in MEAS + ['pc_given_sc']:
            xm = g['PC' if m == 'pc_given_sc' else m].to_numpy(float)
            if np.isnan(xm).any() or len(np.unique(xm)) < 2 or min(np.unique(xm, return_counts=True)[1]) < 3 and len(np.unique(xm)) == 2:
                continue
            if m == 'pc_given_sc':
                sc = g.SC.to_numpy(float)
                if len(np.unique(sc)) < 2:
                    continue
                X = np.c_[xm, sc]; b = ols(y, X)[0]
                bs = [ols(y[i], X[i])[0] if len(np.unique(xm[i])) > 1 and len(np.unique(sc[i])) > 1 else np.nan for i in B]
                row[m] = dict(beta=float(b), ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))])
                continue
            rho, p = stats.spearmanr(xm, y)
            b = ols(y, xm)[0]
            bs = [ols(y[i], xm[i])[0] if len(np.unique(xm[i])) > 1 else np.nan for i in B]
            rs = [stats.spearmanr(xm[i], y[i])[0] if len(np.unique(xm[i])) > 1 else np.nan for i in B]
            row[m] = dict(rho=float(rho), p=float(p), rho_ci=[float(np.nanpercentile(rs, 2.5)), float(np.nanpercentile(rs, 97.5))],
                          beta=float(b), ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))], lo=float(xm.min()), hi=float(xm.max()))
        res.append(row)
    for m in MEAS:
        idx = [i for i, r in enumerate(res) if m in res[i]]
        if idx:
            for i, q in zip(idx, bh([res[i][m]['p'] for i in idx])):
                res[i][m]['q'] = float(q)
    return res


def twfe(C, cols):
    """two-way FE (composition + run) OLS; cluster bootstrap over compositions and over runs"""
    D = C.dropna(subset=cols + ['riou'])
    def fit(d):
        X = d[cols].to_numpy(float); y = d.riou.to_numpy(float)
        a, b = d.comp.to_numpy(), d.run.to_numpy()
        for _ in range(50):                 # alternating projections = two-way demeaning
            for g in (a, b):
                X = X - pd.DataFrame(X).groupby(g).transform('mean').to_numpy()
                y = y - pd.Series(y).groupby(g).transform('mean').to_numpy()
        keep = X.std(0) > 1e-9
        out = np.full(len(cols), np.nan)
        out[keep] = np.linalg.lstsq(X[:, keep], y, rcond=None)[0]
        return out
    b = fit(D)
    ci = {}
    for k in ('comp', 'run'):
        u = D[k].unique(); bs = []
        for _ in range(300):
            s = rng.choice(u, len(u))
            d = pd.concat([D[D[k] == v].assign(**{k: '%s#%d' % (v, i)}) for i, v in enumerate(s)])
            bs.append(fit(d))
        bs = np.array(bs)
        ci[k] = np.c_[np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)]
    lo = np.minimum(ci['comp'][:, 0], ci['run'][:, 0]); hi = np.maximum(ci['comp'][:, 1], ci['run'][:, 1])
    return dict(cols=cols, beta=b.tolist(), ci=np.c_[lo, hi].tolist(), ci_comp=ci['comp'].tolist(), ci_run=ci['run'].tolist(),
                n_cells=len(D), n_comp=int(D.comp.nunique()), n_run=int(D.run.nunique()),
                sd=D[cols].std().tolist(), within_sd=[float(D.groupby('comp')[c].std().mean()) for c in cols])


def mixed(C):
    """MixedLM: riou ~ SC + PC + FC + pc_sup + run FE, random intercept + PC slope per composition"""
    try:
        import statsmodels.formula.api as smf
        D = C.dropna(subset=['SC', 'PC', 'FC', 'pc_sup', 'riou'])
        r = smf.mixedlm('riou ~ SC + PC + FC + pc_sup + C(run)', D, groups=D.comp, re_formula='~PC').fit(method='lbfgs')
        fe = {k: dict(beta=float(r.params[k]), ci=[float(r.conf_int().loc[k, 0]), float(r.conf_int().loc[k, 1])]) for k in ['SC', 'PC', 'FC', 'pc_sup']}
        cv = r.cov_re
        return dict(fixed=fe, re_sd_intercept=float(np.sqrt(cv.iloc[0, 0])), re_sd_pc=float(np.sqrt(cv.iloc[1, 1])), converged=bool(r.converged))
    except Exception as ex:                                       # noqa: BLE001
        return dict(error=str(ex)[:200])


def groups(C, R):
    out = []
    for g in ['G1', 'G2', 'G3', 'G4']:
        c = C[C.group == g]; r = R[R.group == g]
        if not len(c):
            out.append(dict(group=g, cells=0)); continue
        out.append(dict(group=g, cells=len(c), comps=int(c.comp.nunique()), runs=int(c.run.nunique()), events=int(r.event.nunique()), records=int(r.variant.nunique()),
                        riou=float(c.riou.mean()), riou_med=float(c.riou.median()), top1=float(c.top1.mean()), auroc=float(c.auroc.mean()),
                        ba=float(c.ba.mean()), valid=float(c.valid.mean()), good=float((r.riou >= .5).mean()), acceptable=float((r.riou >= .3).mean())))
    # composition-matched: within a composition, mean Risk-IoU of runs in group a minus runs in group b; bootstrap over compositions
    mt = []
    for a, b in [('G1', 'G2'), ('G2', 'G3'), ('G3', 'G4'), ('G2', 'G4'), ('G1', 'G3')]:
        d = C[C.group.isin([a, b])].groupby(['comp', 'group']).riou.mean().unstack()
        if a not in d or b not in d:
            continue
        d = (d[a] - d[b]).dropna().to_numpy()
        if len(d) < 3:
            mt.append(dict(a=a, b=b, comps=len(d))); continue
        bs = [rng.choice(d, len(d)).mean() for _ in range(NB)]
        mt.append(dict(a=a, b=b, comps=len(d), diff=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]))
    return out, mt


def main():
    rec = records()
    te = rec[rec.cs_split == 'test']
    HO = set(pd.read_csv(os.path.join(OUT, 'd3h', 'transfer', 'targets.csv')).target)
    R = runs()
    P = {r: perf(r) for r in R}
    TR = {r: rec[(rec.cs_split == 'train') & rec.variant.isin(set(os.listdir(os.path.join(SP, r, 'train'))))] for r in R}
    K = pd.DataFrame(json.load(open(os.path.join(OUT, 'd3h', 'transfer', 'd3t_rank.json')))['models'])
    DV = K[K.pattern == 'all'].drop_duplicates('model').set_index('model')[DIST]
    print('runs', len(R), {r: len(TR[r]) for r in R[:3]}, 'dist missing', [r for r in R if r not in DV.index], flush=True)
    for scope, (dims, names) in SCOPES.items():
        te_ = te.copy(); te_['comp'] = [tuple(x) for x in te_[dims].to_numpy()]
        comps = sorted(set(te_.comp))
        cid = {c: 'C%03d' % (i + 1) for i, c in enumerate(comps)}
        rows, recs = [], []
        for r in R:
            F = dict(zip(comps, familiarity(TR[r], comps, dims)))
            x = te_.drop(columns=[c for c in METRICS if c in te_]).merge(P[r], on=['variant', 'obj'], how='inner')
            x['good'] = (x.riou >= .5).astype(float)
            ev = x.groupby(['comp', 'event'])[METRICS + ['good']].mean().reset_index()
            cm = ev.groupby('comp')[METRICS + ['good']].mean()
            for c, q in cm.iterrows():
                f = F[c]
                rows.append(dict(run=r, comp=cid[c], **q.to_dict(), events=int((ev.comp == c).sum()), **{k: v for k, v in f.items() if k not in ('unseen_single', 'unseen_pair')},
                                 unseen_single='; '.join(f['unseen_single']), unseen_pair='; '.join(f['unseen_pair'])))
            x['comp'] = x.comp.map(cid); x['run'] = r; x['group'] = x.comp.map({cid[c]: F[c]['group'] for c in comps})
            recs.append(x[['run', 'comp', 'variant', 'obj', 'event', 'group', 'riou']])
        C = pd.DataFrame(rows).join(DV, on='run'); Rr = pd.concat(recs)
        C.to_csv(os.path.join(FD, 'cells_%s.csv' % scope), index=False)
        info = []
        for c in comps:
            t = te_[te_.comp == c]
            info.append(dict(id=cid[c], values=list(c), events=int(t.event.nunique()), records=len(t), c3=sorted(t.c3.unique()),
                             heldout=bool(t.c3.isin(HO).all()), heldout_any=bool(t.c3.isin(HO).any())))
        pc = per_comp(C, comps)
        g, mt = groups(C, Rr)
        tw = twfe(C, ['SC', 'PC', 'FC', 'pc_sup'])
        tw2 = twfe(C, ['SC', 'PC', 'FC', 'pc_sup', 'pc_min'])
        dist = dict(runs={r: DV.loc[r].round(4).to_dict() for r in R if r in DV.index},
                    overall=dist_overall(C, [i for c, i in cid.items() if te_[te_.comp == c].c3.isin(HO).all()]))
        mx = mixed(C)
        # Q1 seen but fails / Q2 unseen but predicted (cells), fixed thresholds
        seen_fail = C[(C.group.isin(['G1', 'G2'])) & (C.riou < .3)].sort_values('riou')
        unseen_ok = C[(C.group.isin(['G3', 'G4'])) & (C.riou >= .5)].sort_values('riou', ascending=False)
        out = dict(scope=scope, dims=dims, names=names, runs=R, runs_total=40, comps=info,
                   cells=C.drop(columns=['unseen_single', 'unseen_pair']).round(4).to_dict('list'),
                   unseen=C[['run', 'comp', 'unseen_single', 'unseen_pair']].to_dict('list'),
                   per_comp=pc, dist=dist, groups=g, matched=mt, twfe=tw, twfe_min=tw2, mixed=mx,
                   seen_fail=dict(n=len(seen_fail), of=int(C.group.isin(['G1', 'G2']).sum()), comps=seen_fail.comp.value_counts().head(15).to_dict()),
                   unseen_ok=dict(n=len(unseen_ok), of=int(C.group.isin(['G3', 'G4']).sum()), comps=unseen_ok.comp.value_counts().head(15).to_dict()),
                   corr=C[[m for m in MEAS if m not in DIST] + ['riou']].corr('spearman').round(3).to_dict())
        json.dump(clean(out), open(os.path.join(FD, 'fam_%s.json' % scope), 'w'), default=float)
        print(scope, 'comps', len(comps), 'cells', len(C), flush=True)
        print(pd.DataFrame(g).round(3).to_string())
        print('matched', mt)
        print('twfe', dict(zip(tw['cols'], np.round(tw['beta'], 3))), np.round(tw['ci'], 3).tolist())
        print('mixed', mx)
        n_var = {m: sum(m in r for r in pc) for m in MEAS}
        n_sig = {m: sum(m in r and r[m].get('q', 1) < .05 for r in pc) for m in MEAS}
        print('per-comp estimable', n_var, 'BH<.05', n_sig)
        print('seen-but-fail', out['seen_fail']['n'], '/', out['seen_fail']['of'], 'unseen-but-ok', out['unseen_ok']['n'], '/', out['unseen_ok']['of'])


if __name__ == '__main__':
    main()
