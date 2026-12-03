"""RQ3b: where does round 2 improve over round 1 (+SCC), by image-feature third and ISO condition?  d = Y_arm - Y_R1+SCC per test object
(mean over 5 methods), arms Equal / Failure / Visual; event-cluster bootstrap CI as rq3_guided.py.  -> out/rq3/improve.json, static/rq3/feat_improve.png"""
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
import feat_img as FI, sel_split as SS, sel2_sens as S
import rq3_guided as G

def main():
    HO = set(SS.SP['held_out']); lab, F = S.load(); Y, fr = {}, []
    for arm, pat in G.ARMS.items():
        for m in G.METHODS:
            y, f = S.yobj(pat % m); Y[(arm, m)] = y; fr.append(f)
    o = S.objects(lab, F, pd.concat(fr).drop_duplicates())
    cuts = {f: np.percentile(o[f].values, [100/3, 200/3]) for f in FI.FEATS}
    ym = {a: np.nanmean(np.stack([Y[(a, m)].reindex(o.index).values.astype(float) for m in G.METHODS]), 0) for a in G.ARMS}
    rng = np.random.default_rng(1); res = {}
    for g in ('Equal', 'Failure', 'Visual'):
        d = ym[g] - ym['R1+SCC']; ev = o.event.values; ue = np.unique(ev)
        r = dict(mean=G.cell_ci(d, np.ones(len(d), bool), ev, ue, rng), feat={}, cond={})
        for f in FI.FEATS:
            v = o[f].values; t = np.ones(len(v), int); t[v >= cuts[f][1]] = 2; t[v <= cuts[f][0]] = 0
            r['feat'][f] = [G.cell_ci(d, t == k, ev, ue, rng) for k in range(3)]
        for dim in S.DIMS:
            r['cond'][dim] = {v: G.cell_ci(d, (o[dim] == v).values, ev, ue, rng) for v, n in o[dim].value_counts().items() if n >= 8}
        res[g] = r
    json.dump(res, open(os.path.join(G.OUT, 'improve.json'), 'w'))
    for g, r in res.items():
        print('\n==', g, '- R1+SCC  all %+.3f [%+.3f,%+.3f]' % (r['mean']['m'], r['mean']['lo'], r['mean']['hi']))
        for f, c in r['feat'].items():
            print('  %-9s' % f, '  '.join('%s %+.3f%s' % (nm, x['m'], '*' if x['lo'] > 0 or x['hi'] < 0 else ' ') for nm, x in zip(('low', 'mid', 'high'), c)))
    fig, ax = plt.subplots(1, 3, figsize=(15, 6.4), sharey=True)
    for a, g in zip(ax, res):
        M = np.array([[res[g]['feat'][f][k]['m'] for k in range(3)] for f in FI.FEATS])
        im = a.imshow(M, cmap='RdBu', vmin=-0.12, vmax=0.12, aspect='auto')
        for i, f in enumerate(FI.FEATS):
            for k in range(3):
                c = res[g]['feat'][f][k]; sig = c['lo'] > 0 or c['hi'] < 0
                a.text(k, i, '%+.3f%s' % (c['m'], '*' if sig else ''), ha='center', va='center', fontsize=9, fontweight='bold' if sig else 'normal')
        a.set_xticks(range(3)); a.set_xticklabels(['Low third', 'Middle third', 'High third']); a.set_title('Round 2 %s minus round 1 + SCC' % g)
    ax[0].set_yticks(range(len(FI.FEATS))); ax[0].set_yticklabels([G.NAMES[f] for f in FI.FEATS])
    fig.subplots_adjust(left=0.14, right=0.93, bottom=0.1, top=0.9, wspace=0.06)
    fig.colorbar(im, cax=fig.add_axes([0.945, 0.2, 0.01, 0.6]), label='Change in Risk-IoU')
    fig.suptitle('Where round 2 improves over round 1 + SCC, by image-feature third (all 50 test compositions, mean of 5 methods)', fontsize=11)
    fig.text(0.5, 0.01, 'How to read: blue = Risk-IoU went up for test objects in that third of the feature, red = went down. * = 95% interval (whole basic scenarios resampled) excludes 0.', ha='center', fontsize=9)
    fig.savefig(os.path.join(G.FIG, 'feat_improve.png'), dpi=130)
main()
