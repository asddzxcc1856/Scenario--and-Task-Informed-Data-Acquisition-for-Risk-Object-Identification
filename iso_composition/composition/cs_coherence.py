"""Composition-sampling experiment: do the scenarios of one composition also look alike as FEATURES? (user 2026-11-13: same ISO tags
is not enough; for the ID / OOD test to be reasonable, the records of a composition must also be similar in feature space and fall in
one cluster.)

Unit = one risk record (variant x risk object) in K, train and test (records.parquet).  Feature views:
  P   physical / geometric, model-independent (cs_features.py: box geometry and approach rate, actor speed / turning, risk timing,
      scene counts, interactor distance curve); median-imputed, standardised, clipped at |z| = 5
  Z   learned: DET A_full (trained on every K composition) object-node LSTM state h_risk, averaged over the record's frames
      (phase1/out/rows_zsdet_A_{train,test}, p1_dump --zs); standardised, PCA to 32 dimensions
  P+Z both, each block scaled to equal total variance
Labels: composition (all 6 dimensions), structure = D1-D3 only (P cannot see weather / light: an event's weather variants share
their physical features), each single dimension, and the event (a confound: variants of one event are near-duplicates).
Checks per view:
  1 cohesion   silhouette by label (Euclidean), against a label-permutation null (sizes kept, 50 draws)
  2 transfer   train -> test: for each test record the 10 nearest TRAIN records -- share with the same label vs chance (that label's
               share of the training records); nearest-centroid rank of its own label among all training centroids (hit@1, @5)
  3 clusters   k-means with k = number of labels; ARI / NMI against the labels and against the event
  4 verdict    per test composition: coherent if, for the majority of its test records, its own training centroid is among the 5
               nearest (structure label in P; full composition in Z and P+Z)
  5 OOD check  per sampling run (design.json): distance of each test record to the nearest training record OF THAT RUN; AUROC of
               that distance for OOD vs ID test records (0.5 = OOD is not further away in feature space than ID); OOD by the full
               6-dimension composition and by the structure only (D1-D3 combination not among the run's selected compositions)
  6 weather    within-event: each (event, object) mean removed, kNN of D4 / D5 / D6 on what is left (do the weather / light variants
               of one scenario differ in the learned features at all?)
    python cs_coherence.py  ->  out/cs/coherence.json"""
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score, silhouette_samples

from cs_space import CS
from diversity import clean

P1 = ('/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/'
      'six_layer/riskbench/phase1/out')
DROP = ['variant', 'obj', 'event', 'comp', 'cs_split', 'n_frames']
KNN, NPERM, RNG = 10, 50, np.random.default_rng(0)


def zview(f):
    """mean h_risk per (variant, obj) from the DET A_full --zs dumps"""
    out = {}
    for d in ('rows_zsdet_A_train', 'rows_zsdet_A_test'):
        for p in sorted(glob.glob(os.path.join(P1, d, 'chunk_*.parquet'))):
            x = pd.read_parquet(p, columns=['variant', 'obj_id', 'risk'])
            z = np.load(p[:-8] + '.zs.npz')
            h = z['h_risk'].astype(np.float32)
            sub = x.iloc[z['idx']]
            for (v, o), ii in sub.groupby(['variant', 'obj_id']).indices.items():
                out[(v, int(o))] = h[ii].mean(0)
    keys = list(zip(f.variant, f.obj))
    has = np.array([k in out for k in keys])
    Z = np.stack([out.get(k, np.zeros(512, np.float32)) for k in keys])
    return Z, has


def std(X):
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    return np.clip(X, -5, 5)


def sil(X, y):
    """mean silhouette over records whose label has >= 2 records; per-label means"""
    y = np.asarray(y)
    vc = pd.Series(y).value_counts()
    keep = np.isin(y, vc[vc >= 2].index)
    s = silhouette_samples(X[keep], y[keep])
    per = pd.Series(s).groupby(y[keep]).mean()
    null = []
    for _ in range(NPERM):
        null.append(silhouette_samples(X[keep], RNG.permutation(y[keep])).mean())
    return dict(mean=float(s.mean()), null_mean=float(np.mean(null)), null_hi=float(np.percentile(null, 95)), n=int(keep.sum())), per


def transfer(X, y, tr):
    """train -> test: kNN same-label share vs chance, own-centroid rank"""
    y = np.asarray(y)
    Xt, yt, Xs, ys = X[tr], y[tr], X[~tr], y[~tr]
    labs = np.array(sorted(set(yt)))
    C = np.stack([Xt[yt == l].mean(0) for l in labs])
    share = pd.Series(yt).value_counts(normalize=True)
    d = ((Xs[:, None, :] - Xt[None, :, :]) ** 2).sum(-1)
    nn = np.argsort(d, 1)[:, :KNN]
    same = (yt[nn] == ys[:, None]).mean(1)
    chance = np.array([share.get(l, 0.0) for l in ys])
    dc = ((Xs[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    order = np.argsort(dc, 1)
    rank = np.array([int(np.where(labs[order[i]] == ys[i])[0][0]) + 1 if ys[i] in set(labs) else -1 for i in range(len(ys))])
    ok = rank > 0
    return dict(knn_same=float(same[ok].mean()), knn_chance=float(chance[ok].mean()), hit1=float((rank[ok] == 1).mean()),
                hit5=float((rank[ok] <= 5).mean()), median_rank=float(np.median(rank[ok])), n_labels=len(labs), n_test=int(ok.sum())), rank


def clusters(X, y, ev):
    k = len(set(y))
    km = KMeans(k, n_init=4, random_state=0).fit(X).labels_
    return dict(k=k, ari=float(adjusted_rand_score(y, km)), nmi=float(normalized_mutual_info_score(y, km)),
                ari_event=float(adjusted_rand_score(ev, km)), nmi_event=float(normalized_mutual_info_score(ev, km)))


def main():
    f = pd.read_parquet(os.path.join(CS, 'feat_phys.parquet'))
    D = json.load(open(os.path.join(CS, 'design.json')))
    cols = [c for c in f.columns if c not in DROP]
    P = f[cols].astype(float)
    P = std(P.fillna(P.median()).values)
    Z, has = zview(f)
    print('records %d | P %d features | Z found for %d' % (len(f), P.shape[1], has.sum()))
    f, P, Z = f[has].reset_index(drop=True), P[has], Z[has]
    Z = PCA(32, random_state=0).fit_transform(std(Z))
    Z = Z / np.sqrt((Z ** 2).sum(1).mean())
    Pn = P / np.sqrt((P ** 2).sum(1).mean())
    views = dict(P=P, Z=Z, PZ=np.hstack([Pn, Z]))
    parts = f.comp.str.split('|', expand=True)
    labels = dict(comp=f.comp.values, struct=(parts[0] + '|' + parts[1] + '|' + parts[2]).values)
    for i, nm in enumerate(D['dims']):
        labels['D%d' % (i + 1)] = parts[i].values
    tr = (f.cs_split == 'train').values
    res = dict(n=len(f), n_train=int(tr.sum()), n_test=int((~tr).sum()), features=cols, dims=D['dims'], views={})
    rank_of = {}
    for vn, X in views.items():
        R = dict(sil={}, transfer={}, clusters={})
        for ln, y in labels.items():
            R['sil'][ln], per = sil(X, y)
            R['transfer'][ln], rank = transfer(X, y, tr)
            if ln in ('comp', 'struct'):
                R['clusters'][ln] = clusters(X, y, f.event.values)
                rank_of[(vn, ln)] = rank
                R['sil'][ln + '_per'] = {k: float(v) for k, v in per.items()}
        R['sil']['event'], _ = sil(X, f.event.values)
        res['views'][vn] = R
        print('%-3s silhouette comp %.3f (null %.3f) struct %.3f event %.3f | kNN same comp %.2f vs chance %.2f, hit@5 %.2f | '
              'struct kNN %.2f vs %.2f hit@5 %.2f' % (vn, R['sil']['comp']['mean'], R['sil']['comp']['null_mean'], R['sil']['struct']['mean'],
                                                      R['sil']['event']['mean'], R['transfer']['comp']['knn_same'], R['transfer']['comp']['knn_chance'],
                                                      R['transfer']['comp']['hit5'], R['transfer']['struct']['knn_same'],
                                                      R['transfer']['struct']['knn_chance'], R['transfer']['struct']['hit5']))
        print('    per dimension kNN same / chance: ' + '  '.join('D%d %.2f/%.2f' % (i + 1, R['transfer']['D%d' % (i + 1)]['knn_same'],
                                                                                     R['transfer']['D%d' % (i + 1)]['knn_chance']) for i in range(6)))
    # verdict per test composition
    te = f[~tr].reset_index(drop=True)
    tparts = te.comp.str.split('|', expand=True)
    te['struct'] = tparts[0] + '|' + tparts[1] + '|' + tparts[2]
    for (vn, ln), rank in rank_of.items():
        te['rank_%s_%s' % (vn, ln)] = rank
    comps = []
    for c, g in te.groupby('comp'):
        r = dict(c=c, n_test=len(g), events=int(g.event.nunique()))
        for vn in views:
            for ln in ('comp', 'struct'):
                rk = g['rank_%s_%s' % (vn, ln)]
                rk = rk[rk > 0]
                r['top5_%s_%s' % (vn, ln)] = float((rk <= 5).mean()) if len(rk) else None
                r['rank_%s_%s' % (vn, ln)] = float(rk.median()) if len(rk) else None
        r['sil_P_struct'] = res['views']['P']['sil']['struct_per'].get(c.rsplit('|', 3)[0])
        r['sil_Z_comp'] = res['views']['Z']['sil']['comp_per'].get(c)
        r['coherent_P'] = r['top5_P_struct'] is not None and r['top5_P_struct'] > 0.5
        r['coherent_Z'] = r['top5_Z_comp'] is not None and r['top5_Z_comp'] > 0.5
        comps.append(r)
    res['comps'] = comps
    nc = len(comps)
    print('test compositions %d | coherent P(structure) %d  Z(composition) %d  both %d  neither %d' % (
        nc, sum(r['coherent_P'] for r in comps), sum(r['coherent_Z'] for r in comps),
        sum(r['coherent_P'] and r['coherent_Z'] for r in comps), sum(not r['coherent_P'] and not r['coherent_Z'] for r in comps)))
    # OOD check per run: distance to the nearest training record of the run
    runs = []
    Xtr = {vn: X[tr] for vn, X in views.items()}
    Xte = {vn: X[~tr] for vn, X in views.items()}
    ctr = f.comp.values[tr]
    for r in D['runs']:
        sel = set(r['comps'])
        m = np.isin(ctr, list(sel))
        if not m.any():
            continue
        ood = ~te.comp.isin(sel).values
        ood_s = ~te.struct.isin({'|'.join(c.split('|')[:3]) for c in sel}).values
        row = dict(name=r['name'], strategy=r['strategy'], N=r['N'], n_ood=int(ood.sum()), n_id=int((~ood).sum()), n_ood_struct=int(ood_s.sum()))
        for vn in views:
            d = np.sqrt(((Xte[vn][:, None, :] - Xtr[vn][m][None, :, :]) ** 2).sum(-1)).min(1)
            row['dist_id_' + vn] = float(np.median(d[~ood])) if (~ood).any() else None
            row['dist_ood_' + vn] = float(np.median(d[ood])) if ood.any() else None
            row['auroc_' + vn] = float(roc_auc_score(ood, d)) if ood.any() and (~ood).any() else None
            row['auroc_struct_' + vn] = float(roc_auc_score(ood_s, d)) if ood_s.any() and (~ood_s).any() else None
        runs.append(row)
    res['ood'] = runs
    # 6 weather / light within events (Z only: P has no weather feature by construction)
    grp = (f.event + '#' + f.obj.astype(str)).values
    Zr = Z - pd.DataFrame(Z).groupby(grp).transform('mean').values
    keep = pd.Series(grp).map(pd.Series(grp).value_counts()).values >= 2
    res['within_event'] = {'D%d' % (i + 1): transfer(Zr[keep], parts[i].values[keep], tr[keep])[0] for i in (3, 4, 5)}
    res['within_event']['between_share'] = float(1 - Zr[keep].var(0).sum() / Z[keep].var(0).sum())
    print('within-event weather in Z: ' + '  '.join('%s %.2f/%.2f' % (k, v['knn_same'], v['knn_chance']) for k, v in res['within_event'].items()
                                                    if isinstance(v, dict)) + ' | between-event variance share %.2f' % res['within_event']['between_share'])
    for x in runs:
        if x['auroc_P'] is not None:
            print('%-16s N %3d  OOD-vs-ID distance AUROC  P %.2f  Z %.2f  P+Z %.2f | structure-OOD (%d records) P %s' % (
                x['name'], x['N'], x['auroc_P'], x['auroc_Z'], x['auroc_PZ'], x['n_ood_struct'],
                '%.2f' % x['auroc_struct_P'] if x['auroc_struct_P'] is not None else '–'))
    json.dump(clean(res), open(os.path.join(CS, 'coherence.json'), 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
