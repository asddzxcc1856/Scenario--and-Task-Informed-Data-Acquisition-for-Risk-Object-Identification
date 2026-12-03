"""學到／沒學到 decided by Risk-IoU (user 2026-11-08): ablation of the learned features (phase1/p1_ablate.py -> out/abl_<N>.parquet,
directions from zs_dirs.py).  For a test record i (variant x GT risk object, single-valued in dimension D, as the layer-1 probe):
    R_i^base      Risk-IoU, frame mean, unedited model
    R_i^abl       Risk-IoU with dimension D's class-mean subspace removed from h_ego / every object node
    R_i^k         same with the subspace of event-permuted labels k = 1..K (K = 19; same rank, no condition)
Per value c (mean over its test records):  drop_c = mean(R^base - R^abl),  drop_c^k = mean(R^base - R^k).
    學到 (learned and used)   <=>  permutation p = (1 + #{k : drop_c^k >= drop_c}) / (K + 1) <= 0.05
                                   (removing the condition costs more Risk-IoU than removing every one of 19 condition-free subspaces)
    反效果                     <=>  R^abl > R^base, event-bootstrap lower bound of mean(R^abl - R^base) > 0 (removing it HELPS)
    沒學到                      otherwise
    effect = drop_c - median_k drop_c^k (reported, with the control's 5-95 % range)
11-08: first version used 2 control draws and the bootstrap of (R^ctrl - R^abl); rejected: one control subspace alone costs 0.01-0.33
Risk-IoU depending on the draw, so the verdict followed the draw (record bootstrap ignores that variance).
Combined with the behaviour band of zs_probe (Risk-IoU itself, /iso/capability bands) into 'adiag'; written into out/zs/<N>_layer1.json
(abl = [effect, ctrl 5 %, ctrl 95 %], abl_p, abl_drop, abl_base / abl_abl / abl_ctrl, learned, adiag; dims[].abl_info).
    python zs_ablate.py F463 rb__r2x_tyF463last_gt"""
import json
import os
import sys

import numpy as np
import pandas as pd

from capability import boot
from diversity import OUT, load

P1 = ('/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis'
      '/six_layer/riskbench/phase1/out')
ADIAG = {('學到', 'good'): '已掌握', ('學到', 'fair'): '學到、表現中等', ('學到', 'poor'): '學到、表現差',
         ('沒學到', 'good'): '沒學到、但表現好', ('沒學到', 'fair'): '沒學到、表現中等', ('沒學到', 'poor'): '沒學到',
         ('反效果', 'good'): '反效果', ('反效果', 'fair'): '反效果', ('反效果', 'poor'): '反效果'}


def main(n, it):
    jf = os.path.join(OUT, 'zs', '%s_layer1.json' % n)
    J = json.load(open(jf))
    Dz = np.load(os.path.join(OUT, 'zs', '%s_dirs.npz' % n))
    dims = list(Dz['dims'])
    a = pd.read_parquet(os.path.join(P1, 'abl_%s.parquet' % n))
    R = a.groupby(['cond', 'variant', 'obj_id']).risk_iou.mean().unstack('cond')        # record x condition
    d = load(it)
    d = d[d.split == 'test']
    for D in J['dims']:
        if D['dim'] not in dims:
            continue
        i = dims.index(D['dim'])
        D['abl_info'] = [float(x) for x in Dz['info%d' % i]]
        rnd = [c for c in R.columns if c.startswith('rnd%d_' % i)]
        one = d[[len(v.get(D['dim'], ())) == 1 for v in d.v]]
        val = np.array([v[D['dim']][0] for v in one.v])
        for r in D['values']:
            t = one[val == r['value']]
            ix = pd.MultiIndex.from_arrays([t.variant, t.obj.astype(int)])
            ok = ix.isin(R.index)
            if not ok.any():
                continue
            rr = R.loc[ix[ok]]
            base, abl = rr['base'].values, rr['abl%d' % i].values
            ev = t.event.values[ok]
            drop = float(np.mean(base - abl))
            dk = np.array([np.mean(base - rr[c].values) for c in rnd])
            pval = (1 + int((dk >= drop).sum())) / (len(dk) + 1)
            lo, _ = boot(abl - base, ev)
            r['abl'] = [drop - float(np.median(dk)), *map(float, np.percentile(dk - np.median(dk), [5, 95]))]
            r['abl_p'], r['abl_drop'] = pval, drop
            r['abl_base'], r['abl_abl'], r['abl_ctrl'] = float(base.mean()), float(abl.mean()), float(np.mean(base) - np.median(dk))
            nev = len(set(ev))
            r['learned'] = None if nev < 3 else '學到' if pval <= 0.05 else '反效果' if np.isfinite(lo) and lo > 0 else '沒學到'
            r['adiag'] = '無法判定' if r['learned'] is None or r.get('beh') is None else ADIAG[(r['learned'], r['beh'])]
        print('%-60s %s' % (D['dim'][-60:], ' '.join('%s:%+.3f(p %.2f)%s' % (r['label'][:12], r['abl'][0], r['abl_p'], r['learned'] or '?') for r in D['values'] if 'abl' in r)))
    J['abl'] = dict(method='class-mean subspace mean-ablation of h_ego / object nodes; control = event-permuted labels x %d' % int(Dz['nrnd']),
                    rule='learned: permutation p <= 0.05 of drop vs %d permuted-label subspaces' % int(Dz['nrnd']))
    json.dump(J, open(jf, 'w'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main(*sys.argv[1:3])
