"""Bar plots of total performance per method: round 1 (R1 base vs R1 +SCC, mean +- sd of 3 seeds) and round 2 (R2 base, R2 equal SCC, R2 failure, R2 visual; seed 0).
Panels: held-out (28) | seen (22) | all 50 test compositions (macro Risk-IoU).  -> static/stage_scatter/{bars_round1,bars_round2}.png"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); O = H + '/out/'
ST = '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/eval_framework/static/stage_scatter/'
m = json.load(open(O + 'sel/metrics.json')); m.update(json.load(open(O + 'sel2/metrics.json')))
HO = set(json.load(open(O + 'sel/status.json'))['held_out'])
M = ['RAND', 'UNC', 'LOSS', 'GRAD', 'KCG']; MN = dict(RAND='Random', UNC='Uncertainty', LOSS='Loss', GRAD='Gradient', KCG='K-center')
def score(key, sub):
    r = m.get(key)
    if r is None: return np.nan
    pc = pd.Series(r['per_comp'])
    if sub == 'ho': pc = pc[[c in HO for c in pc.index]]
    elif sub == 'seen': pc = pc[[c not in HO for c in pc.index]]
    return pc.mean()
SUBS = [('ho', 'Held-out (28 compositions)'), ('seen', 'Seen (22 compositions)'), ('all', 'All 50 test compositions')]
def plot(arms, fname, title):
    f, ax = plt.subplots(1, 3, figsize=(20, 5.2), sharey=True)
    w = .8 / len(arms)
    for A, (sub, name) in zip(ax, SUBS):
        for j, (lab, col, keys) in enumerate(arms):
            v, e = [], []
            for me in M:
                x = [score(k % me, sub) for k in keys]; x = [a for a in x if not np.isnan(a)]
                v.append(np.mean(x) if x else np.nan); e.append(np.std(x) if len(x) > 1 else 0)
            xs = np.arange(len(M)) + (j - (len(arms) - 1) / 2) * w
            A.bar(xs, v, w, yerr=e, capsize=2, color=col, label=lab, edgecolor='k', linewidth=.3)
            for xx, vv in zip(xs, v): A.text(xx, vv + .006, '%.3f' % vv, ha='center', fontsize=7, rotation=90)
        A.set_xticks(range(len(M))); A.set_xticklabels([MN[x] for x in M]); A.set_title(name, fontweight='bold'); A.set_ylim(0, .56); A.grid(axis='y', alpha=.3)
    ax[0].set_ylabel('macro Risk-IoU'); ax[0].legend(fontsize=9, loc='upper left'); f.suptitle(title, fontsize=11)
    f.tight_layout(rect=[0, 0, 1, .95]); f.savefig(ST + fname, dpi=90); plt.close(f)
plot([('R1 base (method alone)', '#98A2B3', ['SEL_%%s_base_s%d' % s for s in (0, 1, 2)]), ('R1 +SCC (equal quota, 64 compositions)', '#1C6FC4', ['SEL_%%s_iso_s%d' % s for s in (0, 1, 2)])],
     'bars_round1.png', 'Round 1: total performance of each selection method (mean of 3 seeds, error bar = 1 sd)')
plot([('R2 base (from R1 base)', '#475467', ['SEL2N_%s_base_s0']), ('R2 equal SCC (from R1 +SCC)', '#7B61FF', ['SEL2NE_%s_iso_s0']),
      ('R2 failure weight (from R1 +SCC)', '#D9480F', ['SEL2N_%s_iso_s0']), ('R2 visual weight (from R1 +SCC)', '#0F8B6D', ['SEL2NV_%s_iso_s0'])],
     'bars_round2.png', 'Round 2: total performance of each selection method (seed 0; the four arms are parallel, not a sequence)')
plot([('R2 base (from R1 base)', '#475467', ['SEL2N_%s_base_s0']), ('R2 + SCC (from R1 + SCC, equal quota)', '#7B61FF', ['SEL2NE_%s_iso_s0'])],
     'bars_round2_two.png', 'Round 2: R1 base -> R2 base  vs  R1 + SCC -> R2 + SCC (seed 0)')
