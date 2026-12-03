"""RQ3 model sensitivity: where do the guided (failure / visual) round-2 models differ from the unguided (equal-weight SCC) round-2 model?
Arms (seed 0, 5 methods; all start from the arm's own R1+SCC model, 7,500 updates, no L0):
    R1+SCC  SEL_<M>_iso_s0      Equal  SEL2NE_<M>_iso_s0      Failure  SEL2N_<M>_iso_s0      Visual  SEL2NV_<M>_iso_s0
Unit       one test risk object; Y = its Risk-IoU (mean over its scored frames), averaged over the 5 methods; features = feat_img (13).
(1) sensitivity  per arm: rho_f = Spearman(feature, Y), gap_f = Y(high third) - Y(low third), S_feat = mean |rho_f|  (sel2_sens.run_stats,
                 per method, then averaged over the 5 methods)
(2) where        d = Y_guided - Y_equal per object (mean over methods); mean d per feature third (low / mid / high, cut points fixed on all
                 test objects) and per ISO condition value (>= 5 objects), with an event-cluster bootstrap 95 % CI (whole basic scenarios resampled)
    python rq3_guided.py  -> out/rq3/rq3.json, static/rq3/*.png
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

import feat_img as FI
import sel_split as SS
import sel2_sens as S

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out', 'rq3')
FIG = '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/eval_framework/static/rq3'
METHODS = ['RAND', 'UNC', 'LOSS', 'GRAD', 'KCG']
ARMS = {'R1+SCC': 'SEL_%s_iso_s0', 'Equal': 'SEL2NE_%s_iso_s0', 'Failure': 'SEL2N_%s_iso_s0', 'Visual': 'SEL2NV_%s_iso_s0'}
NB = 1000
NAMES = {'size': 'Object size', 'contrast': 'Contrast', 'visible': 'Visible ratio', 'pos_x': 'Horizontal eccentricity', 'pos_y': 'Vertical position',
         'dist': 'Distance', 'flow': 'Optical flow', 'flow_lat': 'Lateral flow share', 'traj': 'Heading change', 'accel': 'Acceleration',
         'bright': 'Frame brightness', 'visib': 'Frame contrast', 'relvel': 'Relative speed'}
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)


def cell_ci(d, mask, ev, ue, rng):
    """mean of d over mask with an event-cluster bootstrap CI"""
    n = int(mask.sum())
    if n < 8:
        return None
    se = pd.Series(np.where(mask, d, 0.0)).groupby(ev).sum().reindex(ue).values
    ne = pd.Series(mask.astype(float)).groupby(ev).sum().reindex(ue).values
    pt = float(se.sum() / ne.sum())
    k = rng.integers(0, len(ue), (NB, len(ue)))
    den = ne[k].sum(1)
    ok = den > 0
    bs = se[k].sum(1)[ok] / den[ok]
    return dict(m=pt, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=n)


def main():
    HO = set(SS.SP['held_out'])
    lab, F = S.load()
    Y, fr = {}, []
    for arm, pat in ARMS.items():
        for m in METHODS:
            y, f = S.yobj(pat % m)
            assert y is not None, pat % m
            Y[(arm, m)] = y
            fr.append(f)
    o = S.objects(lab, F, pd.concat(fr).drop_duplicates())
    cuts = {f: np.percentile(o[f].values, [100 / 3, 200 / 3]) for f in FI.FEATS}
    yv = {k: v.reindex(o.index).values.astype(float) for k, v in Y.items()}
    print('objects', len(o), 'nan per run max', max(int(np.isnan(v).sum()) for v in yv.values()))
    # (1) sensitivity per arm, averaged over methods
    sens = {}
    for arm in ARMS:
        rs = [S.run_stats(o, yv[(arm, m)], cuts, HO) for m in METHODS]
        sens[arm] = {}
        for sc in S.SCOPES:
            ok = [r[sc] for r in rs if sc in r]
            sens[arm][sc] = dict(y=float(np.mean([r['y'] for r in ok])), S_feat=float(np.mean([r['S_feat'] for r in ok])),
                                 S_cond=float(np.mean([r['S_cond'] for r in ok if r['S_cond'] is not None])),
                                 comp_worstq=float(np.mean([r['comp']['worstq'] for r in ok])), comp_sd=float(np.mean([r['comp']['sd'] for r in ok])),
                                 feat={f: dict(rho=float(np.mean([r['feat'][f]['rho'] for r in ok])),
                                               gap=float(np.nanmean([r['feat'][f]['gap'] if r['feat'][f]['gap'] is not None else np.nan for r in ok])),
                                               lo=float(np.nanmean([r['feat'][f]['lo'] if r['feat'][f]['lo'] is not None else np.nan for r in ok])),
                                               hi=float(np.nanmean([r['feat'][f]['hi'] if r['feat'][f]['hi'] is not None else np.nan for r in ok])))
                                       for f in FI.FEATS})
    # (2) where do guided models differ from equal
    ym = {arm: np.nanmean(np.stack([yv[(arm, m)] for m in METHODS]), 0) for arm in ARMS}
    rng = np.random.default_rng(0)
    where = {}
    for g in ('Failure', 'Visual'):
        d = ym[g] - ym['Equal']
        where[g] = {}
        for sc in S.SCOPES:
            sm = S.scope_mask(o, sc, HO) & ~np.isnan(d)
            s, dd = o[sm], d[sm]
            ev = s.event.values
            ue = np.unique(ev)
            res = dict(n=int(sm.sum()), mean=cell_ci(dd, np.ones(len(dd), bool), ev, ue, rng), feat={}, cond={}, corr={})
            for f in FI.FEATS:
                v = s[f].values
                t = np.ones(len(v), int)
                t[v >= cuts[f][1]] = 2
                t[v <= cuts[f][0]] = 0
                res['feat'][f] = [cell_ci(dd, t == k, ev, ue, rng) for k in range(3)]
                a, b = rankdata(v) - rankdata(v).mean(), rankdata(dd) - rankdata(dd).mean()
                res['corr'][f] = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())) if (a * a).sum() > 0 else 0.0
            for dim in S.DIMS:
                res['cond'][dim] = {}
                for val, n in s[dim].value_counts().items():
                    if n >= 8:
                        res['cond'][dim][val] = cell_ci(dd, (s[dim] == val).values, ev, ue, rng)
            where[g][sc] = res
    json.dump(dict(feats=FI.FEATS, names=NAMES, arms=list(ARMS), n_obj=len(o), sens=sens, where=where, nb=NB),
              open(os.path.join(OUT, 'rq3.json'), 'w'))
    for a in ARMS:
        print(a, 'all: Y %.3f  S_feat %.3f  S_cond %.3f  worst-quarter %.3f' % (sens[a]['all']['y'], sens[a]['all']['S_feat'], sens[a]['all']['S_cond'], sens[a]['all']['comp_worstq']))
    for g in where:
        print(g, '- Equal all', where[g]['all']['mean'])
    figs(sens, where)


def figs(sens, where):
    feats = FI.FEATS
    # fig 1: change in Risk-IoU (guided - equal) by feature third
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.4), sharey=True)
    for a, g in zip(ax, ('Failure', 'Visual')):
        M = np.array([[where[g]['all']['feat'][f][k]['m'] if where[g]['all']['feat'][f][k] else np.nan for k in range(3)] for f in feats])
        im = a.imshow(M, cmap='RdBu', vmin=-0.08, vmax=0.08, aspect='auto')
        for i, f in enumerate(feats):
            for k in range(3):
                c = where[g]['all']['feat'][f][k]
                if c:
                    sig = c['lo'] > 0 or c['hi'] < 0
                    a.text(k, i, '%+.3f%s' % (c['m'], '*' if sig else ''), ha='center', va='center', fontsize=9, fontweight='bold' if sig else 'normal')
        a.set_xticks(range(3))
        a.set_xticklabels(['Low third', 'Middle third', 'High third'])
        a.set_yticks(range(len(feats)))
        a.set_yticklabels([NAMES[f] for f in feats])
        a.set_title('%s-guided minus equal-weight SCC' % g)
    cax = fig.add_axes([0.93, 0.2, 0.012, 0.6])
    fig.colorbar(im, cax=cax, label='Change in Risk-IoU (guided - equal)')
    fig.suptitle('Where the guided models differ from the equal-weight model, by image-feature third (all 50 test compositions, mean of 5 methods)', fontsize=11)
    fig.text(0.5, 0.01, 'How to read: blue = the guided model is better than equal-weight SCC on test objects in that third of the feature, red = worse. * = 95% interval '
             '(whole basic scenarios resampled) excludes 0.', ha='center', fontsize=9)
    fig.subplots_adjust(left=0.17, right=0.91, bottom=0.1, top=0.9, wspace=0.08)
    fig.savefig(os.path.join(FIG, 'feat_change.png'), dpi=130)
    plt.close(fig)
    # fig 2: sensitivity gap per feature for each arm
    fig, ax = plt.subplots(figsize=(13, 5.2))
    w = 0.2
    cols = {'R1+SCC': '#98A2B3', 'Equal': '#1C6FC4', 'Failure': '#D9480F', 'Visual': '#0F8B6D'}
    for j, a in enumerate(ARMS):
        ax.bar(np.arange(len(feats)) + (j - 1.5) * w, [sens[a]['all']['feat'][f]['gap'] for f in feats], w, label=a, color=cols[a])
    ax.axhline(0, color='k', lw=.8)
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels([NAMES[f] for f in feats], rotation=35, ha='right')
    ax.set_ylabel('Risk-IoU of high third - low third')
    ax.legend(ncol=4, title='Model (round 1 + SCC, then round 2)')
    ax.set_title('Sensitivity to each image feature: Risk-IoU gap between the high and low third of the feature (all 50 compositions, mean of 5 methods)', fontsize=11)
    fig.text(0.5, 0.005, 'How to read: bars far from 0 = the model\'s performance depends strongly on that feature; a guided model that has shorter bars than Equal is less sensitive.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(FIG, 'feat_gap.png'), dpi=130)
    plt.close(fig)
    # fig 3: change by ISO condition value
    fig, axs = plt.subplots(1, 3, figsize=(15, 6), gridspec_kw=dict(width_ratios=[12, 6, 6]))
    for a, dim, ttl in zip(axs, S.DIMS, ('D1 object type', 'D2 behaviour', 'D3 junction')):
        vals = sorted(set(where['Failure']['all']['cond'][dim]) | set(where['Visual']['all']['cond'][dim]))
        y = np.arange(len(vals))
        for j, (g, c) in enumerate((('Failure', '#D9480F'), ('Visual', '#0F8B6D'))):
            for i, v in enumerate(vals):
                r = where[g]['all']['cond'][dim].get(v)
                if r:
                    a.errorbar(r['m'], i + (j - .5) * .3, xerr=[[r['m'] - r['lo']], [r['hi'] - r['m']]], fmt='o', color=c, ms=4, capsize=2,
                               label=g if i == 0 else None)
        a.axvline(0, color='k', lw=.8)
        a.set_yticks(y)
        a.set_yticklabels(vals, fontsize=8)
        a.invert_yaxis()
        a.set_title(ttl)
        a.set_xlabel('Risk-IoU change (guided - equal)')
    axs[0].legend(loc='lower right')
    fig.suptitle('Change in Risk-IoU by scenario condition value (95% interval; all 50 test compositions, mean of 5 methods)', fontsize=11)
    fig.text(0.5, 0.01, 'How to read: a point right of 0 = the guided model is better than equal-weight SCC for that condition, left = worse; an interval crossing 0 = not distinguishable from no change.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(os.path.join(FIG, 'cond_change.png'), dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    main()
