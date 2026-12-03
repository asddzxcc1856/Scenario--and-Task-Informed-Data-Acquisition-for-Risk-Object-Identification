import json, os, sys
sys.argv = sys.argv[:1]
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import sel_split as SS
O = os.path.join(SS.HERE, 'out'); S = SS.segments()
F = pd.read_parquet(os.path.join(O, 'sel', 'feat.parquet')); X = np.load(os.path.join(O, 'sel', 'feat_feat.npy')).astype(np.float32)
F['row'] = np.arange(len(F)); seg = S.reset_index().rename(columns={'index': 'seg'})
D = F.merge(seg[['variant', 'st', 'n', 'c']], on='variant'); D = D[(D.win >= D.st) & (D.win < D.st + D.n)].drop_duplicates('row')
Z = X[D.row.values]; Z = Z - Z.mean(0); Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8
lab = KMeans(64, n_init=10, random_state=0).fit(Z).labels_
t = pd.crosstab(D.c.values, lab)
D['cl'] = lab; D[['variant', 'win', 'c', 'cl']].to_parquet(os.path.join(O, 'clu', 'assign_s0.parquet'))
rn = t.div(t.sum(1), axis=0)                                  # share of each composition's windows per cluster
ro = rn.idxmax(axis=1).sort_values().index; co = rn.loc[ro].idxmax().sort_values().index
fig, ax = plt.subplots(figsize=(13, 11))
im = ax.imshow(rn.loc[ro, co].values, cmap='viridis', aspect='auto', vmin=0, vmax=0.6)
ax.set_yticks(range(64)); ax.set_yticklabels([c.replace('|', ' · ') for c in ro], fontsize=6); ax.set_xticks(range(0, 64, 4)); ax.set_xticklabels([str(i) for i in co[::4]], fontsize=7)
ax.set_xlabel('k-means cluster (64, ordered by dominant composition)'); ax.set_ylabel('true composition (ISO 34504: object type · behaviour · junction)')
ax.set_title('Share of each true composition\'s windows falling in each cluster (a perfect match would be 64 bright cells, one per row)', fontsize=10)
plt.colorbar(im, ax=ax, fraction=0.025, label='share of the composition\'s windows'); plt.tight_layout()
p = os.path.join(O, 'clu', 'heatmap_s0.png'); plt.savefig(p, dpi=130); print(p)
# the biggest clusters and what they contain
cs = t.sum(0).sort_values(ascending=False)
for k in cs.index[:6]:
    col = t[k].sort_values(ascending=False); tot = col.sum()
    print('cluster %2d (%d windows): ' % (k, tot) + '; '.join('%s %d%%' % (c, 100 * v / tot) for c, v in col.head(4).items()))
