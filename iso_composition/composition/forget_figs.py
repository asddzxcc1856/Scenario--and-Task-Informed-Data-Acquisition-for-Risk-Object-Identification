"""Figures for the failure-guided regression analysis and the visual-weight feature analysis (static/stage_scatter/{forget_groups,forget_methods,vis_features,vis_drop}.png)."""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); O = H + '/out/'
ST = '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/eval_framework/static/stage_scatter/'
D = pd.read_csv(O + 'forget/per_comp.csv'); M = ['RAND', 'UNC', 'LOSS', 'GRAD', 'KCG']
CA = {'eq': '#7B61FF', 'fail': '#D9480F', 'vis': '#0F8B6D'}; LA = {'eq': 'Equal SCC (W = 1)', 'fail': 'Failure-guided', 'vis': 'Visual-guided'}
rng = np.random.default_rng(0)
def ci(x):
    b = [rng.choice(x, len(x)).mean() for _ in range(2000)]; return np.percentile(b, [2.5, 97.5])
q33, q67 = D.groupby('method').r1.transform(lambda s: s.quantile(1 / 3)), D.groupby('method').r1.transform(lambda s: s.quantile(2 / 3))
G = [('Previously weak\n(bottom third of R1 +SCC)', D.r1 <= q33), ('Middle third', (D.r1 > q33) & (D.r1 < q67)), ('Previously successful\n(top third of R1 +SCC)', D.r1 >= q67)]
f, ax = plt.subplots(1, 2, figsize=(15, 5))
for k, (lab, mask) in enumerate(G):
    for j, a in enumerate(('eq', 'fail', 'vis')):
        x = D[mask]['d_' + a].values; lo, hi = ci(x); xs = k + (j - 1) * .26
        ax[0].bar(xs, x.mean(), .26, color=CA[a], label=LA[a] if k == 0 else None, yerr=[[x.mean() - lo], [hi - x.mean()]], capsize=3, edgecolor='k', linewidth=.3)
        ax[0].text(xs, x.mean() + (.004 if x.mean() >= 0 else -.012), '%+.3f' % x.mean(), ha='center', fontsize=8)
        s = 100 * (x < -.02).mean(); ax[1].bar(xs, s, .26, color=CA[a], edgecolor='k', linewidth=.3); ax[1].text(xs, s + .6, '%.0f%%' % s, ha='center', fontsize=8)
for A, t, y in ((ax[0], 'Mean change in Risk-IoU from R1 +SCC to round 2', 'mean change (95% bootstrap CI over compositions x methods)'), (ax[1], 'Share of compositions that got worse (change < -0.02)', '% of compositions')):
    A.set_xticks(range(3)); A.set_xticklabels([g[0] for g in G]); A.set_title(t, fontweight='bold', fontsize=10); A.set_ylabel(y, fontsize=8); A.grid(axis='y', alpha=.3)
ax[0].axhline(0, c='k', lw=.8); ax[0].legend(fontsize=8)
f.suptitle('Does round 2 weaken what was already good?  50 test compositions x 5 methods, seed 0; groups by each method\'s own R1 +SCC Risk-IoU', fontsize=10)
f.tight_layout(rect=[0, 0, 1, .95]); f.savefig(ST + 'forget_groups.png', dpi=90); plt.close(f)
# per method, previously successful
f, ax = plt.subplots(1, 2, figsize=(15, 4.6))
for j, a in enumerate(('eq', 'fail', 'vis')):
    v = [D[(D.method == me) & (D.r1 >= q67)]['d_' + a].mean() for me in M]; s = [100 * (D[(D.method == me) & (D.r1 >= q67)]['d_' + a] < -.02).mean() for me in M]
    ax[0].bar(np.arange(5) + (j - 1) * .27, v, .27, color=CA[a], label=LA[a], edgecolor='k', linewidth=.3); ax[1].bar(np.arange(5) + (j - 1) * .27, s, .27, color=CA[a], edgecolor='k', linewidth=.3)
for A, t in ((ax[0], 'Mean change on the previously successful compositions'), (ax[1], 'Share of them that got worse (< -0.02), %')):
    A.set_xticks(range(5)); A.set_xticklabels(['Random', 'Uncertainty', 'Loss', 'Gradient', 'K-center']); A.set_title(t, fontweight='bold', fontsize=10); A.grid(axis='y', alpha=.3)
ax[0].axhline(0, c='k', lw=.8); ax[0].legend(fontsize=8); f.tight_layout(); f.savefig(ST + 'forget_methods.png', dpi=90); plt.close(f)
# visual features
P = json.load(open(O + 'vabl/proxy.json')); F = list(P['RAND']['var_share'])
vs = np.array([[P[m]['var_share'][f] * 100 for f in F] for m in M]); order = np.argsort(-vs.mean(0))
C = np.array([[json.load(open(O + 'selv/weights_R1_%s_iso_s0.json' % m))['coef_main'][f] for f in F] for m in M])
f, ax = plt.subplots(1, 2, figsize=(15, 4.8))
ax[0].bar(range(13), vs.mean(0)[order], color='#1C6FC4'); [ax[0].scatter([i] * 5, vs[:, j], c='k', s=8, zorder=3) for i, j in enumerate(order)]
ax[0].set_xticks(range(13)); ax[0].set_xticklabels([F[j] for j in order], rotation=40, ha='right'); ax[0].set_ylabel('% of the variance of the main-effect part of V'); ax[0].set_title('Which features drive the visual weight (bar = mean of 5 methods, dots = each method)', fontsize=10, fontweight='bold'); ax[0].grid(axis='y', alpha=.3)
ax[1].bar(range(13), C.mean(0)[order], color=['#D9480F' if c > 0 else '#1C6FC4' for c in C.mean(0)[order]]); [ax[1].scatter([i] * 5, C[:, j], c='k', s=8, zorder=3) for i, j in enumerate(order)]
ax[1].axhline(0, c='k', lw=.8); ax[1].set_xticks(range(13)); ax[1].set_xticklabels([F[j] for j in order], rotation=40, ha='right'); ax[1].set_ylabel('ridge coefficient on failure (1 - Risk-IoU)'); ax[1].set_title('Direction: orange = larger value -> more failure; blue = less failure', fontsize=10, fontweight='bold'); ax[1].grid(axis='y', alpha=.3)
f.tight_layout(); f.savefig(ST + 'vis_features.png', dpi=90); plt.close(f)
# drop analysis
f, ax = plt.subplots(1, 2, figsize=(15, 4.8)); av = lambda g: np.mean([g(P[m]) for m in M])
lab = F; mv = [100 * av(lambda r: r['drop_feature'][x]['moved']) for x in F]; o2 = np.argsort(-np.array(mv))
ax[0].bar(range(13), np.array(mv)[o2], color='#475467'); ax[0].set_xticks(range(13)); ax[0].set_xticklabels(['-' + F[j] for j in o2], rotation=40, ha='right'); ax[0].set_ylabel('% of the 1,600 windows whose composition changes'); ax[0].set_title('Drop ONE feature from V: how much the quota moves (proxy, no refit)', fontsize=10, fontweight='bold'); ax[0].grid(axis='y', alpha=.3)
Gs = list(P['RAND']['drop_group']); sh = ['Geometry', 'Motion', 'Appearance', 'Visibility']
ax[1].bar(np.arange(4) - .2, [av(lambda r: r['drop_group'][g]['rho']) for g in Gs], .4, color='#475467', label='drop the group: rank corr. of V with full V'); ax[1].bar(np.arange(4) + .2, [av(lambda r: r['only_group'][g]['rho']) for g in Gs], .4, color='#1C6FC4', label='keep only the group: rank corr. with full V')
ax[1].set_xticks(range(4)); ax[1].set_xticklabels(sh); ax[1].set_ylim(0, 1.05); ax[1].legend(fontsize=8); ax[1].set_title('Feature groups (mean of 5 methods)', fontsize=10, fontweight='bold'); ax[1].grid(axis='y', alpha=.3)
f.tight_layout(); f.savefig(ST + 'vis_drop.png', dpi=90); plt.close(f)
print('ok')
