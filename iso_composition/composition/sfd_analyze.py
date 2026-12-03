"""Stage 1 / Milestone 1 analysis of sfd_attr.py output (Spatial Focus Discrepancy, DET Full-64 seed 0, BPT_test, GT boxes).

Sample = (scenario v, risk object o, target frame t).  Cluster unit for every interval = event (records.parquet 'event': the
scenario before weather / density variation), 113 events; 28 held-out compositions (d3h summary) vs ID.
Failure definitions (kept separate, as the plan asks):
  timing     frame Risk-IoU of o (continuous, primary); fail = Risk-IoU < 0.5 (secondary grouping only)
  selection  o's max score over the 8 steps < the max score of some non-risk object in the same frame (rows_detd3 all-object dump)
Features (sfd_attr.py): IG (target frame) RFR / OFR / BGR / SFD / NH / lift, IG 3-frame RFR, Grad-CAM scene / object RFR, box
area, gate ratio (the model's own object gate: internal state, reported separately from the attribution features).
RQ1  success vs fail: Cliff's delta with event-bootstrap 95 % CI, Mann-Whitney p, BH over features; same within box-area
     quintiles (area-stratified delta) because RFR rises with box size; Spearman with continuous Risk-IoU (event bootstrap).
RQ2  failure clusters: standardised [logit RFR, logit OFR, SFD, NH] (+ gate ratio as a variant), KMeans / GMM k = 2..6,
     silhouette, stability = ARI between fits on event-disjoint halves (assign both halves' centroids to all fails), 50 splits.
RQ3  baselines G (geometry: area, object count), U (model uncertainty: mean binary score entropy of o's 8 steps), A, A+U vs
     B = A + S, B2 = B + gate, S alone (MODELS); P(fail | C) vs P(fail | C, S): logistic, C = ISO conditions (type, behaviour, junction, motion, lateral, lanes, T, onset,
     dur, weather, light, density) + box area + object count; S = spatial features; 5-fold GroupKFold by event and
     train-ID -> test-held-out; AUROC / AUPRC / Brier; delta AUROC with event-bootstrap CI.
RQ4  RQ1 deltas separately in ID / held-out; cluster shares in held-out under ID-fitted centroids.
    python sfd_analyze.py  -> out/d3h/sfd/{summary.json, rq1.csv, clusters.csv}"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, average_precision_score, brier_score_loss, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from capability import P1
from diversity import OUT

SD = os.path.join(OUT, 'd3h', 'sfd')
FEATS = ['ig_RFR', 'ig_OFR', 'ig_BGR', 'ig_SFD', 'ig_NH', 'ig_lift', 'ig3_RFR', 'came_RFR', 'came_SFD', 'camo_RFR', 'area', 'gate_ratio']
SPATIAL = ['ig_RFR', 'ig_OFR', 'ig_SFD', 'ig_NH', 'ig_lift', 'ig3_RFR', 'came_RFR', 'came_SFD', 'camo_RFR']
COND = ['type', 'behaviour', 'junction', 'motion', 'lateral', 'lanes', 'T', 'onset', 'dur', 'weather', 'light', 'density']
CLU = ['lRFR', 'lOFR', 'ig_SFD', 'ig_NH']
B = 1000
rng = np.random.default_rng(0)


def cliff(a, b):
    """P(a > b) - P(a < b)"""
    if len(a) == 0 or len(b) == 0:
        return np.nan
    u = stats.mannwhitneyu(a, b, alternative='two-sided').statistic
    return 2 * u / (len(a) * len(b)) - 1


def ev_boot(d, fn, n=B):
    ev = d.event.unique()
    g = {e: x for e, x in d.groupby('event')}
    out = []
    for _ in range(n):
        s = pd.concat([g[e] for e in rng.choice(ev, len(ev))])
        out.append(fn(s))
    out = np.array(out, float)
    return [float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))]


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    r = np.empty(n); r[o] = np.minimum(q, 1)
    return r


def load():
    fs = sorted(glob.glob(os.path.join(SD, 'attr_*.parquet')))
    if not os.path.exists(os.path.join(SD, 'attr.parquet')):
        print('PARTIAL: run still going, %d chunks' % len(fs))
    d = pd.concat([pd.read_parquet(f).assign(chunk=os.path.basename(f)[:9], chunk_row=lambda z: np.arange(len(z))) for f in fs], ignore_index=True)
    d['frame'] = d.frame.astype(str)
    d['area'] = d.ig_area
    # selection failure from the all-object dump
    fs = sorted(glob.glob(os.path.join(P1, 'rows_detd3_D3_FULL_N64_test', 'chunk_*.parquet')))
    x = pd.concat([pd.read_parquet(f, columns=['variant', 'frame', 'obj_id', 'risk', 'matched'] + ['s%d' % k for k in range(8)]) for f in fs])
    d['frame'] = d.frame.astype(str)
    x['smax'] = x[['s%d' % k for k in range(8)]].max(1)
    p_ = x[['s%d' % k for k in range(8)]].clip(1e-6, 1 - 1e-6).to_numpy()
    x['entropy'] = (-(p_ * np.log2(p_) + (1 - p_) * np.log2(1 - p_))).mean(1)      # binary entropy, mean over the 8 steps
    x['frame'] = x.frame.astype(str)
    d = d.merge(x[(x.risk == 1) & (x.matched == 1)][['variant', 'frame', 'obj_id', 'entropy']], on=['variant', 'frame', 'obj_id'], how='left')
    nr = x[x.risk == 0].groupby(['variant', 'frame']).smax.max().rename('other_max')
    d = d.join(nr, on=['variant', 'frame'])
    d['other_max'] = d.other_max.fillna(0)
    d['sel_fail'] = (d.smax < d.other_max).astype(int)
    d['time_fail'] = (d.risk_iou < 0.5).astype(int)
    rec = pd.read_parquet(os.path.join(OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].rename(columns={'obj': 'obj_id'})
    rec['obj_id'] = rec.obj_id.astype(int)
    d = d.merge(rec[['variant', 'obj_id', 'event'] + [c for c in COND if c in rec.columns]], on=['variant', 'obj_id'], how='left')
    nomatch = d[d.event.isna()]
    d = d[d.event.notna()].reset_index(drop=True)              # risk objects of the dump with no records.parquet row (no ISO labels)
    d.attrs['dropped_no_record'] = dict(samples=len(nomatch), records=int(nomatch.groupby(['variant', 'obj_id']).ngroups))
    w = d.variant.str.extract(r'_([A-Za-z]+)_(low|mid|high)_$')
    d['density'] = w[1]
    d['light'] = np.where(w[0].str.endswith('Sunset'), 'Sunset', 'Noon')
    d['weather'] = w[0].str.replace('Sunset', '').str.replace('Noon', '').str.replace('Mid(Rainy|Rain)', 'MidRain', regex=True)
    HO = set(json.load(open(os.path.join(OUT, 'd3h', 'summary.json')))['holdout']['fixed'])
    d['held'] = (d.type + '|' + d.behaviour + '|' + d.junction).isin(HO)
    eps = 1e-4
    d['lRFR'] = np.log((d.ig_RFR + eps) / (1 - d.ig_RFR + eps))
    d['lOFR'] = np.log((d.ig_OFR + eps) / (1 - d.ig_OFR + eps))
    d['aq'] = pd.qcut(d.area.rank(method='first'), 5, labels=False)
    return d


def rq1(d, fail, feats=FEATS):
    out = []
    for f in feats:
        s, fl = d.loc[d[fail] == 0, f].dropna(), d.loc[d[fail] == 1, f].dropna()
        delta = cliff(fl.values, s.values)
        strat = lambda z: np.nanmean([cliff(g.loc[g[fail] == 1, f].dropna().values, g.loc[g[fail] == 0, f].dropna().values)
                                      for _, g in z.groupby('aq')])
        out.append(dict(failure=fail, feature=f, n_success=len(s), n_fail=len(fl), median_success=float(s.median()), median_fail=float(fl.median()),
                        cliff_fail_vs_success=delta, ci=ev_boot(d, lambda z: cliff(z.loc[z[fail] == 1, f].dropna().values, z.loc[z[fail] == 0, f].dropna().values), 500),
                        p=float(stats.mannwhitneyu(fl, s).pvalue), area_strat_cliff=float(strat(d)), area_strat_ci=ev_boot(d, strat, 300)))
    r = pd.DataFrame(out)
    r['q_bh'] = bh(r.p)
    r['ci_excl0'] = [(c[0] > 0) or (c[1] < 0) for c in r.ci]
    r['area_ci_excl0'] = [(c[0] > 0) or (c[1] < 0) for c in r.area_strat_ci]
    return r


def spear(d, feats=FEATS):
    out = {}
    for f in feats:
        z = d[[f, 'risk_iou', 'event']].dropna()
        out[f] = dict(rho=float(stats.spearmanr(z[f], z.risk_iou).correlation),
                      ci=ev_boot(z, lambda q: stats.spearmanr(q[f], q.risk_iou).correlation, 500))
    return out


def clusters(d, fail='time_fail', cols=CLU):
    f = d[d[fail] == 1].dropna(subset=cols).copy()
    sc = StandardScaler().fit(f[cols])
    X = sc.transform(f[cols])
    ev = f.event.unique()
    res = []
    for k in range(2, 7):
        km = KMeans(k, n_init=10, random_state=0).fit(X)
        gm = GaussianMixture(k, random_state=0, n_init=3).fit(X)
        aris = []
        for s in range(50):
            r = np.random.default_rng(s)
            h = set(r.choice(ev, len(ev) // 2, replace=False))
            m = f.event.isin(h).values
            a = KMeans(k, n_init=5, random_state=s).fit(X[m]).predict(X)
            b = KMeans(k, n_init=5, random_state=s).fit(X[~m]).predict(X)
            aris.append(adjusted_rand_score(a, b))
        res.append(dict(k=k, silhouette_kmeans=float(silhouette_score(X, km.labels_)), silhouette_gmm=float(silhouette_score(X, gm.predict(X)) if len(set(gm.predict(X))) > 1 else np.nan),
                        bic_gmm=float(gm.bic(X)), stability_ari=float(np.mean(aris)), stability_ari_p10=float(np.percentile(aris, 10))))
    res = pd.DataFrame(res)
    kb = int(res.sort_values(['stability_ari'], ascending=False).iloc[0].k) if (res.stability_ari > 0.6).any() else int(res.sort_values('silhouette_kmeans', ascending=False).iloc[0].k)
    # profiles: fit on ID failures, assign held-out failures
    idm = ~f.held.values
    km = KMeans(kb, n_init=10, random_state=0).fit(X[idm])
    f['cluster'] = km.predict(X)
    # order clusters by median RFR (0 = lowest) so names are stable across reruns
    o = {c: i for i, c in enumerate(f.groupby('cluster').ig_RFR.median().sort_values().index)}
    f['cluster'] = f.cluster.map(o)
    dist = np.linalg.norm(X - km.cluster_centers_[[{v: k for k, v in o.items()}[c] for c in f.cluster]], axis=1)
    picks = [('c%d' % c, list(f.assign(dd=dist)[f.cluster == c].sort_values('dd').index[:3])) for c in sorted(f.cluster.unique())]
    prof = f.groupby('cluster').agg(n=('cluster', 'size'), held_share=('held', 'mean'), RFR=('ig_RFR', 'median'), OFR=('ig_OFR', 'median'),
                                    SFD=('ig_SFD', 'median'), NH=('ig_NH', 'median'), area=('area', 'median'), lift=('ig_lift', 'median'),
                                    gate_ratio=('gate_ratio', 'median'), risk_iou=('risk_iou', 'mean'), sel_fail=('sel_fail', 'mean'),
                                    events=('event', 'nunique')).reset_index()
    share = pd.crosstab(f.cluster, f.held, normalize='columns').rename(columns={False: 'ID', True: 'held-out'})
    prof = prof.join(share, on='cluster')
    top = {int(c): {col: g[col].value_counts(normalize=True).head(3).round(3).to_dict() for col in ('type', 'behaviour', 'junction', 'T')}
           for c, g in f.groupby('cluster')}
    return res, kb, prof, top, picks


def design(d, cols, enc=None, sc=None):
    if enc is None:
        enc = OneHotEncoder(handle_unknown='ignore').fit(d[COND].astype(str))
    num = d[cols].to_numpy(float)
    if sc is None:
        sc = StandardScaler().fit(num)
    return np.hstack([enc.transform(d[COND].astype(str)).toarray(), sc.transform(num)]), enc, sc


def fit_pred(tr, te, cols, y):
    Xtr, enc, sc = design(tr, cols)
    Xte, _, _ = design(te, cols, enc, sc)
    m = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, tr[y])
    return m.predict_proba(Xte)[:, 1]


def metrics(y, p):
    return dict(auroc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)), brier=float(brier_score_loss(y, p)), base=float(np.mean(y)))


# RQ3 models: (uses ISO conditions?, numeric columns).  Baselines: G geometry only, U the model's own uncertainty (score entropy of
# the object's 8 steps, seed 0, as unc_eval.py), A ISO conditions + geometry, A+U; tested: B = A + spatial, B2 = B + gate, S spatial only.
MODELS = {'G_geometry': (False, ['area', 'n_obj']), 'U_uncertainty': (False, ['entropy']), 'A_conditions': (True, ['area', 'n_obj']),
          'AU_conditions+uncertainty': (True, ['area', 'n_obj', 'entropy']), 'B_conditions+spatial': (True, ['area', 'n_obj'] + SPATIAL),
          'B2_conditions+spatial+gate': (True, ['area', 'n_obj', 'gate_ratio'] + SPATIAL), 'S_spatial_only': (False, SPATIAL)}


def fit_any(tr, te, spec, y):
    cond, cols = spec
    if cond:
        return fit_pred(tr, te, cols, y)
    sc = StandardScaler().fit(tr[cols])
    m = LogisticRegression(max_iter=3000).fit(sc.transform(tr[cols]), tr[y])
    return m.predict_proba(sc.transform(te[cols]))[:, 1]


def rq3(d, y):
    d = d.dropna(subset=SPATIAL + ['gate_ratio', 'entropy']).reset_index(drop=True)
    out = {}
    for split in ('groupkfold_event', 'ID->held-out'):
        P = {}
        if split == 'groupkfold_event':
            for nm, spec in MODELS.items():
                p = np.zeros(len(d))
                for tr, te in GroupKFold(5).split(d, groups=d.event):
                    p[te] = fit_any(d.loc[tr], d.loc[te], spec, y)
                P[nm] = p
            ev = d
        else:
            tr, ev = d[~d.held], d[d.held].reset_index(drop=True)
            for nm, spec in MODELS.items():
                P[nm] = fit_any(tr, ev, spec, y)
        o = {nm: metrics(ev[y].values, p) for nm, p in P.items()}
        e = ev.assign(**{'p_' + k: v for k, v in P.items()})
        for b, a in (('B_conditions+spatial', 'A_conditions'), ('B2_conditions+spatial+gate', 'A_conditions'),
                     ('B_conditions+spatial', 'AU_conditions+uncertainty'), ('S_spatial_only', 'U_uncertainty')):
            f = lambda z, a=a, b=b: roc_auc_score(z[y], z['p_' + b]) - roc_auc_score(z[y], z['p_' + a]) if 0 < z[y].mean() < 1 else np.nan
            o['delta_auroc_%s_vs_%s' % (b, a)] = dict(delta=float(f(e)), ci=ev_boot(e, f, 1000))
        o['n'] = len(ev); o['events'] = int(ev.event.nunique())
        out[split] = o
    return out


def examples(d, S):
    """gallery: frame + IG heat overlay (target frame, 32x80 map upsampled), risk object box (green), other GT boxes (white);
    per failure type: 3 confident successes + 3 per cluster (closest to the centroid)"""
    from PIL import Image, ImageDraw
    import matplotlib.cm as cm
    sys_path = '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/six_layer/riskbench/phase1'
    import sys
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    import p1_common as P
    ROOT = '/media/hcis-s25/data/wang/RiskBench/subset_probe_mcr/BPT_test/test'
    ED = os.path.join(SD, 'ex'); os.makedirs(ED, exist_ok=True)
    maps = {}
    for f in sorted(glob.glob(os.path.join(SD, 'attr_*.maps.npz'))):
        maps[os.path.basename(f)[:9]] = np.load(f)['ig']
    out = {}
    for fl, picks in S['_picks'].items():
        L = []
        for grp, idx in picks:
            for i in idx:
                r = d.loc[i]
                A = maps[r.chunk][int(r.chunk_row)].astype(np.float32)
                im = Image.open(os.path.join(ROOT, r.variant, 'rgb_front', r.frame + '.jpg')).convert('RGB')
                a = np.array(Image.fromarray(A / max(A.max(), 1e-9)).resize(im.size, Image.BILINEAR))
                a = np.clip(a / max(np.percentile(a, 99.5), 1e-9), 0, 1)
                heat = (cm.inferno(a)[..., :3] * 255).astype(np.uint8)
                al = (0.75 * a)[..., None]
                img = Image.fromarray((np.array(im) * (1 - al) + heat * al).astype(np.uint8))
                g = ImageDraw.Draw(img)
                for c, oid, bb in P.gt_objects(os.path.join(ROOT, r.variant, '2d_bbs_front', r.frame + '.npy')):
                    if oid == int(r.obj_id):
                        continue
                    g.rectangle(bb, outline=(255, 255, 255), width=1)
                for c, oid, bb in P.gt_objects(os.path.join(ROOT, r.variant, '2d_bbs_front', r.frame + '.npy')):
                    if oid == int(r.obj_id):
                        g.rectangle(bb, outline=(0, 230, 90), width=3)
                nm = '%s_%s_%d.jpg' % (fl, grp, i)
                img.save(os.path.join(ED, nm), quality=85)
                L.append(dict(file=nm, group=grp, variant=r.variant, frame=r.frame, obj_id=int(r.obj_id), type=r.type, behaviour=r.behaviour,
                              junction=r.junction, held=bool(r.held), risk_iou=float(r.risk_iou), smax=float(r.smax), other_max=float(r.other_max),
                              RFR=float(r.ig_RFR), OFR=float(r.ig_OFR), SFD=float(r.ig_SFD), NH=float(r.ig_NH), area=float(r.area), gate_rank=int(r.gate_rank)))
        out[fl] = L
    return out


def main():
    d = load()
    print('samples', len(d), 'events', d.event.nunique(), 'held', int(d.held.sum()), 'time_fail %.3f sel_fail %.3f' % (d.time_fail.mean(), d.sel_fail.mean()),
          'missing event', int(d.event.isna().sum()))
    S = dict(n=len(d), events=int(d.event.nunique()), held=int(d.held.sum()), time_fail=float(d.time_fail.mean()), sel_fail=float(d.sel_fail.mean()),
             ig_completeness_median=float(d.ig_complete.median()), dump_maxdiff=float(d.dump_maxdiff.max()),
             fail_overlap=pd.crosstab(d.time_fail, d.sel_fail).to_dict(), dropped_no_record=d.attrs.get('dropped_no_record'),
             records=int(d.groupby(['variant', 'obj_id']).ngroups), variants=int(d.variant.nunique()))
    r1 = pd.concat([rq1(d, 'time_fail'), rq1(d, 'sel_fail')] +
                   [rq1(d[d.held == h], fl).assign(split='held-out' if h else 'ID') for h in (False, True) for fl in ('time_fail', 'sel_fail')])
    r1['split'] = r1['split'].fillna('all')
    r1.to_csv(os.path.join(SD, 'rq1.csv'), index=False)
    S['rq1'] = json.loads(r1.to_json(orient='records'))
    S['spearman_riou'] = spear(d)
    S['rq2'] = {}
    for fl in ('time_fail', 'sel_fail'):
        res, kb, prof, top, picks = clusters(d, fl)
        ok = d[(d[fl] == 0) & (d.risk_iou >= 0.99)]
        ok = ok.iloc[(ok.ig_RFR - ok.ig_RFR.median()).abs().argsort()[:3]]
        S.setdefault('_picks', {})[fl] = [('success', list(ok.index))] + picks
        prof.assign(failure=fl).to_csv(os.path.join(SD, 'clusters_%s.csv' % fl), index=False)
        S['rq2'][fl] = dict(k_scan=json.loads(res.to_json(orient='records')), k=kb, profiles=json.loads(prof.to_json(orient='records')), top_conditions=top)
    S['rq3'] = {fl: rq3(d, fl) for fl in ('time_fail', 'sel_fail')}
    S['examples'] = examples(d, S)
    S.pop('_picks')
    pt = d[['variant', 'frame', 'obj_id', 'held', 'risk_iou', 'time_fail', 'sel_fail', 'area', 'ig_RFR', 'ig_OFR', 'ig_SFD', 'ig_NH', 'came_RFR', 'gate_ratio', 'type']]
    pt.to_csv(os.path.join(SD, 'points.csv'), index=False)
    json.dump(S, open(os.path.join(SD, 'summary.json'), 'w'), indent=1, default=float)
    pd.set_option('display.width', 250)
    for fl in ('time_fail', 'sel_fail'):
        print('\nRQ1', fl)
        z = r1[(r1.failure == fl)]
        print(z.pivot_table(index='feature', columns='split', values='cliff_fail_vs_success').round(3).join(
            z[z.split == 'all'].set_index('feature')[['median_success', 'median_fail', 'ci', 'q_bh', 'area_strat_cliff', 'area_strat_ci']]).to_string())
    print('\nSpearman with Risk-IoU', {k: round(v['rho'], 3) for k, v in S['spearman_riou'].items()})
    for fl in ('time_fail', 'sel_fail'):
        print('\nRQ2', fl, 'k', S['rq2'][fl]['k'])
        print(pd.DataFrame(S['rq2'][fl]['k_scan']).round(3).to_string(index=False))
        print(pd.DataFrame(S['rq2'][fl]['profiles']).round(3).to_string(index=False))
    for fl in ('time_fail', 'sel_fail'):
        print('\nRQ3', fl)
        for sp, o in S['rq3'][fl].items():
            print(' ', sp, 'n', o['n'], {k: {kk: round(vv, 3) for kk, vv in v.items() if kk != 'base'} for k, v in o.items() if isinstance(v, dict) and 'auroc' in v},
                  {k: (round(v['delta'], 3), np.round(v['ci'], 3).tolist()) for k, v in o.items() if k.startswith('delta')})


if __name__ == '__main__':
    main()
