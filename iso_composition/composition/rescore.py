"""Re-score dumped CRTP outputs with a threshold that does NOT depend on the predicted risk category (user 2026-11-03).

Why: CRTP marks a cell when score >= 1 - q[predicted class], with q from the per-class SAOCP the checkpoint carries.  In the
experiment C / D runs the stage-1 classifier uses only 1-2 classes (stage-2 init = stage-1 best = epoch 0); train.py updates
class_cps[PREDICTED class] with every object (mostly non-risk), so a class that absorbs everything is calibrated on non-risk
objects and its threshold can exceed every score (K20_s1: class I, 1 - q = 0.73-0.88 > max score 0.72 -> zero cells).  Risk-IoU
differences across runs then reflect which class absorbed the risk objects, not the data.

Modes (both calibrated per horizon t on the run's OWN training-split dump, coverage 0.7 = train.py self.coverage, split-conformal
analogue of the online SAOCP; the confirmation test split is never used for calibration):
  pool   one shared calibrator for all classes, CRTP's own rule: q_t = 0.7-quantile of |s_t - g_t| over every object's cell
         (risk and non-risk, nc_method 'absolute'); mark s_t >= 1 - q_t
  risk   risk-conditional: thr_t = 0.3-quantile of s_t over GT-risk cells, i.e. 70 % of the training risk cells are marked
Matched-object rows get new p0-p7 / risk_iou / iou / tc / ba / covered / pred_vol (riou_core.object_metrics, as the dump);
'missed: no box' rows (nobox = 1) stay 0.  Output: phase1/out/rows_div_<N>_{conf,train}__<mode>/, model column '<model>__<mode>'
so capability.py --rows __<mode> --model <model>__<mode> builds a separate iteration.

    rescore.py K20_s1 [K40_s0 ...]            (no argument = every DIV_ run with dumps)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

P1 = ('/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis'
      '/six_layer/riskbench/phase1/out')
sys.path.append('/media/hcis-s25/data/wang/RiskBench/Brake/Conformal_Risk_Tube_Prediction')
import riou_core as R  # noqa: E402

COV = 0.7
S, G, P = ['s%d' % k for k in range(8)], ['g%d' % k for k in range(8)], ['p%d' % k for k in range(8)]


def read(d):
    return pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(d, '*.parquet')))], ignore_index=True)


def thresholds(tr):
    """per-horizon thresholds of both modes from the training dump (real model outputs only: nobox rows have no score)"""
    x = tr[tr.nobox.fillna(0) == 0]
    s, g = x[S].values.astype(float), x[G].fillna(0).values.astype(float)
    pool = 1 - np.array([np.nanquantile(np.abs(s[:, t] - g[:, t]), COV) for t in range(8)])
    risk = np.array([np.nanquantile(s[g[:, t] == 1, t], 1 - COV) for t in range(8)])
    return dict(pool=pool, risk=risk)


def apply(r, thr, model):
    r = r.copy()
    real = r.nobox.fillna(0).values == 0
    pm = (r[S].values >= thr[None, :]) & real[:, None]
    r[P] = pm.astype(int)
    r['pred_vol'] = pm.sum(1)
    r['model'] = model
    for i in np.where(real & (r.risk.values == 1))[0]:
        m = R.object_metrics(pm[i].astype(int), r.loc[i, G].fillna(0).values.astype(int))
        if m is None:
            continue
        r.loc[i, ['risk_iou', 'iou', 'tc', 'ba', 'covered', 'gt_vol']] = [m.riskiou, m.iou, m.tc, m.ba, int(m.covered), m.gt_volume]
    return r


def run(n):
    src = {sp: os.path.join(P1, 'rows_div_%s_%s' % (n, sp)) for sp in ('conf', 'train')}
    if not all(glob.glob(os.path.join(d, '*.parquet')) for d in src.values()):
        print(n, 'no dumps, skip')
        return
    D = {sp: read(d) for sp, d in src.items()}
    model = D['conf'].model.iloc[0]
    T = thresholds(D['train'])
    for mode, thr in T.items():
        for sp, r in D.items():
            out = src[sp] + '__' + mode
            os.makedirs(out, exist_ok=True)
            for f in glob.glob(os.path.join(out, '*.parquet')):
                os.remove(f)
            rr = apply(r, thr, model + '__' + mode)
            rr.to_parquet(os.path.join(out, 'chunk_0000.parquet'), index=False)
            if sp == 'conf':
                m = rr[rr.risk == 1]
        print('%s %-4s thr %s | test risk rows %d mean Risk-IoU %.3f pred-cell frac %.3f' % (
            n, mode, np.round(thr, 2), len(m), m.risk_iou.mean(), m[P].values.mean()))
    json.dump({k: v.tolist() for k, v in T.items()}, open(os.path.join(P1, 'rows_div_%s_thresholds.json' % n), 'w'))


if __name__ == '__main__':
    names = sys.argv[1:] or sorted({os.path.basename(d)[9:-5] for d in glob.glob(os.path.join(P1, 'rows_div_*_conf'))})
    for n in names:
        run(n)
