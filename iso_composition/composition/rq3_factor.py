"""RQ3c: how Risk-IoU changes along each image factor (quintiles of the 716 test objects) for R1+SCC / R2 Equal / Failure / Visual (seed 0, mean of 5 methods),
with event-cluster bootstrap 95% CI.  -> static/rq3/factor_perf.png (13 factors, most influential first), factor_size.png (object size, + gain over round 1),
out/rq3/factor.json.   The training-side distribution of a factor is NOT computed here: the image-feature table covers only 22% of the pool windows."""
import json, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import numpy as np, pandas as pd
import feat_img as FI, sel2_sens as S, rq3_guided as G

UNIT = {'size': 'px (sqrt of box area)', 'contrast': '0-1', 'visible': '0-1 (1 = not occluded)', 'pos_x': '0 = centre, 1 = edge', 'pos_y': '0-1 (1 = image bottom)', 'dist': 'm', 'flow': 'px/frame',
        'flow_lat': '0-1 (1 = across the image)', 'traj': 'deg', 'accel': 'm/s²', 'bright': '0-255', 'visib': '0-1', 'relvel': 'm/s'}
COL = {'R1+SCC': '#98A2B3', 'Equal': '#1C6FC4', 'Failure': '#D9480F', 'Visual': '#0F8B6D'}
LAB = {'R1+SCC': 'Round 1 + SCC', 'Equal': 'Round 2 equal SCC', 'Failure': 'Round 2 failure-guided', 'Visual': 'Round 2 visual-guided'}
HO = set(__import__('sel_split').SP['held_out'])
lab, F = S.load(); Y, fr = {}, []
for arm, pat in G.ARMS.items():
    for m in G.METHODS:
        y, f = S.yobj(pat % m); Y[(arm, m)] = y; fr.append(f)
o = S.objects(lab, F, pd.concat(fr).drop_duplicates()); ev = o.event.values; ue = np.unique(ev)
ym = {a: np.nanmean(np.stack([Y[(a, m)].reindex(o.index).values.astype(float) for m in G.METHODS]), 0) for a in G.ARMS}
rng = np.random.default_rng(2); NQ = 5; res = {}
for f in FI.FEATS:
    q = pd.qcut(o[f].rank(method='first'), NQ, labels=False).values        # equal-count fifths (rank breaks ties)
    med = [float(np.median(o[f].values[q == k])) for k in range(NQ)]; lo_ = [float(o[f].values[q == k].min()) for k in range(NQ)]; hi_ = [float(o[f].values[q == k].max()) for k in range(NQ)]
    res[f] = dict(med=med, lo=lo_, hi=hi_, n=[int((q == k).sum()) for k in range(NQ)], perf={}, gain={})
    for a in G.ARMS:
        res[f]['perf'][a] = [G.cell_ci(ym[a], q == k, ev, ue, rng) for k in range(NQ)]
        if a != 'R1+SCC': res[f]['gain'][a] = [G.cell_ci(ym[a] - ym['R1+SCC'], q == k, ev, ue, rng) for k in range(NQ)]
json.dump(res, open(G.OUT + '/factor.json', 'w'))
order = sorted(FI.FEATS, key=lambda f: -abs(res[f]['perf']['Equal'][-1]['m'] - res[f]['perf']['Equal'][0]['m']))
print('order by |Q5 - Q1| of the equal model:', [(f, round(res[f]['perf']['Equal'][-1]['m'] - res[f]['perf']['Equal'][0]['m'], 3)) for f in order])
fmt = lambda v: ('%.0f' % v) if abs(v) >= 100 else ('%.1f' % v) if abs(v) >= 10 else ('%.2f' % v)
def lines(ax, f, key, arms, off=0.0):
    for j, a in enumerate(arms):
        c = res[f][key][a]; xs = np.arange(NQ) + (j - (len(arms) - 1) / 2) * 0.06
        ax.errorbar(xs, [x['m'] for x in c], yerr=[[x['m'] - x['lo'] for x in c], [x['hi'] - x['m'] for x in c]], color=COL[a], marker='o', ms=4, lw=1.4, capsize=2, label=LAB[a])
fig, axs = plt.subplots(4, 4, figsize=(19, 15))
for ax, f in zip(axs.ravel(), order):
    lines(ax, f, 'perf', list(G.ARMS))
    ax.set_xticks(range(NQ)); ax.set_xticklabels([fmt(m) for m in res[f]['med']], fontsize=8)
    ax.set_title('%s' % G.NAMES[f], fontsize=10, fontweight='bold'); ax.set_xlabel('Fifth of test objects, median value (%s)' % UNIT[f], fontsize=8); ax.grid(alpha=.3)
for ax in axs.ravel()[len(order):]: ax.axis('off')
axs[0, 0].set_ylabel('Risk-IoU'); axs[1, 0].set_ylabel('Risk-IoU'); axs[2, 0].set_ylabel('Risk-IoU'); axs[3, 0].set_ylabel('Risk-IoU')
h, l = axs[0, 0].get_legend_handles_labels(); axs[3, 3].legend(h, l, loc='center', fontsize=11, title='Model'); 
fig.suptitle('How Risk-IoU changes along each factor (716 test objects split into fifths of the factor; mean of 5 methods, seed 0; bars = 95% interval)', fontsize=12)
fig.text(.5, .005, 'How to read: left to right = from the lowest to the highest fifth of the factor. A steep line = the factor strongly affects the model (panels are sorted from the strongest).\n'
         'Lines of different colours that sit apart = the models differ at that factor value; overlapping lines = guidance made no difference there.', ha='center', fontsize=9)
fig.tight_layout(rect=(0, .02, 1, .97)); fig.savefig(G.FIG + '/factor_perf.png', dpi=75); plt.close(fig)
# object size, two panels
f = 'size'; fig, ax = plt.subplots(1, 2, figsize=(15, 5.6))
lines(ax[0], f, 'perf', list(G.ARMS)); lines(ax[1], f, 'gain', ['Equal', 'Failure', 'Visual'])
tl = ['%s–%s px\nn=%d' % (fmt(res[f]['lo'][k]), fmt(res[f]['hi'][k]), res[f]['n'][k]) for k in range(NQ)]
for a in ax: a.set_xticks(range(NQ)); a.set_xticklabels(tl, fontsize=9); a.set_xlabel('Object size (sqrt of the 2-D box area, px): fifths of the test objects, small to large'); a.grid(alpha=.3)
ax[0].set_ylabel('Risk-IoU'); ax[0].set_title('Risk-IoU by object size'); ax[1].set_ylabel('Change in Risk-IoU vs round 1 + SCC'); ax[1].axhline(0, color='k', lw=.8); ax[1].set_title('Gain of round 2 over round 1 + SCC by object size')
ax[0].legend(fontsize=9)
fig.suptitle('Object size: performance and gain (716 test objects; mean of 5 methods, seed 0; bars = 95% interval)', fontsize=12)
fig.text(.5, .005, 'How to read: left = performance in each fifth of object size. Right = how much each round-2 model improves over round 1 + SCC in that size range; an interval that crosses 0 = no clear gain.', ha='center', fontsize=9)
fig.tight_layout(rect=(0, .03, 1, .95)); fig.savefig(G.FIG + '/factor_size.png', dpi=85); plt.close(fig)
for f in ('size', order[0], order[1]):
    print(f, 'ranges', [(fmt(a), fmt(b)) for a, b in zip(res[f]['lo'], res[f]['hi'])])
    for a in G.ARMS: print('  %-8s' % a, ' '.join('%.3f' % x['m'] for x in res[f]['perf'][a]))
    for a in ('Equal', 'Failure', 'Visual'): print('  gain %-8s' % a, ' '.join('%+.3f%s' % (x['m'], '*' if x['lo'] > 0 or x['hi'] < 0 else '') for x in res[f]['gain'][a]))
