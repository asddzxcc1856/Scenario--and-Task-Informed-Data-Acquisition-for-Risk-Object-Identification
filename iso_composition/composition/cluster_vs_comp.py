"""K-means (k = 64) on the frozen pretrained V-JEPA window features of the risk pool vs the TRUE 64 ISO 34504 compositions (user 11-29).
Features: out/sel/feat_feat.npy (the KCG / HERD features, mean tokens of the frozen encoder), pool-centred and L2-normalised; unit = risk window
(19,387 windows of the 64 scope compositions; non-interactive windows have no composition and are left out).
Reported: ARI, NMI, homogeneity, completeness, V-measure, purity both ways, per-dimension NMI (object type / behaviour / junction), and the
same NMI against nuisance labels (clip, weather, background traffic) to see what the clusters actually follow.  Chance level = shuffled labels.
    python cluster_vs_comp.py   -> out/clu/results.json"""
import json, os, sys
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn import metrics as M
import sel_split as SS
O = os.path.join(SS.HERE, 'out')
S = SS.segments()
F = pd.read_parquet(os.path.join(O, 'sel', 'feat.parquet')); X = np.load(os.path.join(O, 'sel', 'feat_feat.npy')).astype(np.float32)
F['row'] = np.arange(len(F))
seg = S.reset_index().rename(columns={'index': 'seg'})
D = F.merge(seg[['variant', 'st', 'n', 'c', 'seg']], on='variant')
D = D[(D.win >= D.st) & (D.win < D.st + D.n)].drop_duplicates('row')
print('risk windows', len(D), 'compositions', D.c.nunique())
Z = X[D.row.values]; Z = Z - Z.mean(0); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8
comp = D.c.values
dim = [np.array([c.split('|')[i] for c in comp]) for i in range(3)]
tok = D.variant.str.split('_')
nuis = {'clip': D.variant.values, 'weather': tok.str[-3].values, 'background traffic': tok.str[-2].values}
def purity(a, b):          # share of windows whose cluster's majority label (of b) equals their label
    t = pd.crosstab(a, b); return float(t.max(1).sum() / t.values.sum())
def row(lab, tag):
    d = dict(tag=tag, ARI=M.adjusted_rand_score(comp, lab), NMI=M.normalized_mutual_info_score(comp, lab), homogeneity=M.homogeneity_score(comp, lab),
             completeness=M.completeness_score(comp, lab), v_measure=M.v_measure_score(comp, lab), purity_cluster=purity(lab, comp), purity_comp=purity(comp, lab))
    for n, v in zip(('object type', 'behaviour', 'junction'), dim):
        d['NMI_' + n] = M.normalized_mutual_info_score(v, lab)
    for n, v in nuis.items():
        d['NMI_' + n] = M.normalized_mutual_info_score(v, lab)
    return d
res, rng = [], np.random.default_rng(0)
for s in range(3):
    km = KMeans(64, n_init=10, random_state=s).fit(Z)
    res.append(row(km.labels_, 'kmeans_s%d' % s))
    if s == 0:
        lab0 = km.labels_
res.append(row(rng.permutation(lab0), 'chance (shuffled clusters)'))
res.append(row(pd.factorize(D.variant)[0] % 64, 'clip id mod 64 (reference)'))
R = pd.DataFrame(res).set_index('tag')
pd.set_option('display.width', 250); pd.set_option('display.float_format', lambda x: '%.3f' % x)
print(R.T)
# per composition: how concentrated is it, and which cluster
t = pd.crosstab(comp, lab0)
per = pd.DataFrame({'windows': t.sum(1), 'top_cluster_share': t.max(1) / t.sum(1), 'clusters_for_90pct': t.apply(lambda r: int((r.sort_values(ascending=False).cumsum() / r.sum() < 0.9).sum() + 1), axis=1)})
cl = pd.DataFrame({'windows': t.sum(0), 'top_comp_share': t.max(0) / t.sum(0), 'n_comps_for_90pct': t.apply(lambda r: int((r.sort_values(ascending=False).cumsum() / r.sum() < 0.9).sum() + 1), axis=0)})
print('\nper composition: median top-cluster share %.2f, median clusters for 90%% %d' % (per.top_cluster_share.median(), per.clusters_for_90pct.median()))
print('per cluster: median top-composition share %.2f, median compositions for 90%% %d' % (cl.top_comp_share.median(), cl.n_comps_for_90pct.median()))
print(per.sort_values('top_cluster_share').head(5).to_string()); print(per.sort_values('top_cluster_share').tail(5).to_string())
os.makedirs(os.path.join(O, 'clu'), exist_ok=True)
json.dump(dict(summary=R.reset_index().to_dict('records'), per_comp=per.reset_index().rename(columns={'index': 'c'}).to_dict('records'), per_cluster=cl.reset_index().to_dict('records')),
          open(os.path.join(O, 'clu', 'results.json'), 'w'), indent=1)
