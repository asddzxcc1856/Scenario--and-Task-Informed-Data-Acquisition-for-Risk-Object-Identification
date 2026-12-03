"""Uncertainty-based failure prediction (user 11-19: "uncertainty-based的方式在每一個情境的每一個時間點做預測去看是否有某些時間點特別不確定，
利用這個訊息去代表該筆資料的可能失敗的程度會比較高，然後去看他的預測能力是否真的比較差").  No training: the three Full-64 DET seeds
(D3_FULL_N64, _t1, _t2; same data, training seed 0/1/2) already dumped on the fixed test split BPT_test (GT boxes).

Unit = object o at frame f of scenario (variant) v, with the 8 future steps t = 0..7: score s_t, prediction p_t = [s_t >= 0.5], GT g_t.
Error at a step: p_t != g_t (missed risk or false alarm).  Uncertainty at a step (seed 0 = the evaluated model):
  entropy   H(s_t) of the seed-0 score (single model, no extra cost; 1 bit = s_t = 0.5)
  ensemble  total H(mean_k s_t) over the 3 seeds; epistemic = mutual information H(mean) - mean_k H(s_k) (seed disagreement)
Levels (each: does high uncertainty mark worse predictions?):
  step       AUROC of uncertainty for error_t, per horizon t
  frame      per (v, f): max uncertainty over objects and steps vs any error in the frame; timeline relative to the GT risk interval
  scenario   per v (the evaluation unit): mean frame uncertainty vs scenario Risk-IoU (mean over its GT risk records, seed 0) and false
             alarm; Spearman, Risk-IoU per uncertainty quintile, selective evaluation (drop the most uncertain x % of scenarios)
Split: held-out compositions (28, never trained) vs ID test compositions.
    python unc_eval.py   -> out/d3h/unc/{summary.json, steps_auroc.csv, scenarios.csv, timeline.csv}"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from capability import P1
from diversity import OUT

UD = os.path.join(OUT, 'd3h', 'unc')
SEEDS = ['D3_FULL_N64', 'D3_FULL_N64_t1', 'D3_FULL_N64_t2']
T = 8
KEY = ['variant', 'frame', 'obj_id']


def H(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def load(run):
    fs = sorted(glob.glob(os.path.join(P1, 'rows_detd3_%s_test' % run, 'chunk_*.parquet')))
    return pd.concat([pd.read_parquet(f, columns=KEY + ['risk', 'risk_iou'] + ['s%d' % t for t in range(T)] + ['p%d' % t for t in range(T)] +
                                      ['g%d' % t for t in range(T)]) for f in fs])


def auroc(y, s):
    return float(roc_auc_score(y, s)) if 0 < np.mean(y) < 1 else None


def main():
    os.makedirs(UD, exist_ok=True)
    S = json.load(open(os.path.join(OUT, 'd3h', 'summary.json')))
    HO = set(S['holdout']['fixed'])
    rec = pd.read_parquet(os.path.join(OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test']
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    vc = rec.groupby('variant').c.agg(lambda x: set(x))
    held = {v: bool(c & HO) for v, c in vc.items()}
    X = [load(r) for r in SEEDS]
    x = X[0].merge(X[1][KEY + ['s%d' % t for t in range(T)]], on=KEY, suffixes=('', '_1')).merge(
        X[2][KEY + ['s%d' % t for t in range(T)]].rename(columns={'s%d' % t: 's%d_2' % t for t in range(T)}), on=KEY)
    x['held'] = x.variant.map(held).fillna(False)
    s0 = x[['s%d' % t for t in range(T)]].to_numpy()
    sk = np.stack([s0, x[['s%d_1' % t for t in range(T)]].to_numpy(), x[['s%d_2' % t for t in range(T)]].to_numpy()])
    P = x[['p%d' % t for t in range(T)]].to_numpy()
    G = x[['g%d' % t for t in range(T)]].to_numpy()
    E = (P != G).astype(int)
    U = dict(entropy=H(s0), ensemble_total=H(sk.mean(0)), ensemble_epistemic=H(sk.mean(0)) - H(sk).mean(0))
    out = dict(rows=len(x), scenarios=int(x.variant.nunique()), held_scenarios=int(x[x.held].variant.nunique()), error_rate=float(E.mean()),
               error_rate_risk_obj=float(E[x.risk == 1].mean()), measures=list(U))
    # step level
    st = []
    for nm, u in U.items():
        for grp, m in (('all', np.ones(len(x), bool)), ('held-out', x.held.to_numpy()), ('ID', ~x.held.to_numpy())):
            st.append(dict(measure=nm, split=grp, horizon='all', auroc=auroc(E[m].ravel(), u[m].ravel()), err=float(E[m].mean()), unc=float(u[m].mean())))
            for t in range(T):
                st.append(dict(measure=nm, split=grp, horizon=t, auroc=auroc(E[m, t], u[m, t]), err=float(E[m, t].mean()), unc=float(u[m, t].mean())))
            mr = m & (x.risk == 1).to_numpy()
            st.append(dict(measure=nm, split=grp, horizon='risk objects', auroc=auroc(E[mr].ravel(), u[mr].ravel()), err=float(E[mr].mean()), unc=float(u[mr].mean())))
    st = pd.DataFrame(st)
    st.to_csv(os.path.join(UD, 'steps_auroc.csv'), index=False)
    # frame level
    for nm, u in U.items():
        x['u_' + nm] = u.max(axis=1)
    x['err_any'] = E.max(axis=1)
    x['gt_any'] = G.max(axis=1)
    fr = x.groupby(['variant', 'frame']).agg(held=('held', 'first'), err=('err_any', 'max'), gtany=('gt_any', 'max'),
                                              **{'u_' + nm: ('u_' + nm, 'max') for nm in U}).reset_index()
    out['frame'] = {nm: dict(auroc=auroc(fr.err, fr['u_' + nm]), auroc_held=auroc(fr[fr.held].err, fr[fr.held]['u_' + nm])) for nm in U}
    # timeline: frame position relative to the first frame whose future contains GT risk
    fr['fi'] = fr.frame.astype(int)
    on = fr[fr.gtany == 1].groupby('variant').fi.min()
    fr['rel'] = fr.fi - fr.variant.map(on)
    tl = fr.dropna(subset=['rel']).assign(rel=lambda d: d.rel.clip(-10, 15).astype(int)).groupby('rel').agg(
        n=('err', 'size'), err=('err', 'mean'), **{'u_' + nm: ('u_' + nm, 'mean') for nm in U}).reset_index()
    tl.to_csv(os.path.join(UD, 'timeline.csv'), index=False)
    # scenario level (seed-0 performance)
    rk = x[x.risk == 1].groupby(['variant', 'obj_id']).risk_iou.mean().groupby('variant').mean().rename('riou')
    fa = x[x.risk == 0].assign(fa=lambda d: d[['p%d' % t for t in range(T)]].max(axis=1)).groupby('variant').fa.mean().rename('false_alarm')
    sc = fr.groupby('variant').agg(held=('held', 'first'), frames=('frame', 'size'), err_frames=('err', 'mean'),
                                   **{'u_' + nm: ('u_' + nm, 'mean') for nm in U}, **{'umax_' + nm: ('u_' + nm, 'max') for nm in U}).join(rk).join(fa).reset_index()
    sc.to_csv(os.path.join(UD, 'scenarios.csv'), index=False)
    out['scenario'] = {}
    rng = np.random.default_rng(0)
    for nm in U:
        o = {}
        for grp, d in (('all', sc), ('held-out', sc[sc.held]), ('ID', sc[~sc.held])):
            d = d.dropna(subset=['riou'])
            rho = stats.spearmanr(d['u_' + nm], d.riou)
            bs = []
            for _ in range(1000):
                b = d.sample(len(d), replace=True, random_state=int(rng.integers(1e9)))
                bs.append(stats.spearmanr(b['u_' + nm], b.riou).correlation)
            q = pd.qcut(d['u_' + nm].rank(method='first'), 5, labels=False)
            keep = {str(k): float(d[d['u_' + nm] <= d['u_' + nm].quantile(1 - k / 100)].riou.mean()) for k in (0, 10, 20, 30, 50)}
            o[grp] = dict(n=len(d), spearman_riou=float(rho.correlation), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], p=float(rho.pvalue),
                          spearman_err_frames=float(stats.spearmanr(d['u_' + nm], d.err_frames).correlation),
                          spearman_false_alarm=float(stats.spearmanr(d['u_' + nm], d.false_alarm, nan_policy='omit').correlation),
                          riou_by_quintile=[float(d.riou[q == i].mean()) for i in range(5)],
                          unc_by_quintile=[float(d['u_' + nm][q == i].mean()) for i in range(5)],
                          riou_after_dropping_top_pct=keep, mean_unc=float(d['u_' + nm].mean()))
        out['scenario'][nm] = o
    json.dump(out, open(os.path.join(UD, 'summary.json'), 'w'), indent=1)
    pd.set_option('display.width', 220)
    print(json.dumps({k: out[k] for k in ('rows', 'scenarios', 'held_scenarios', 'error_rate', 'error_rate_risk_obj')}))
    print(st[st.horizon.isin(['all', 'risk objects'])].round(3).to_string(index=False))
    print(st[(st.split == 'all') & (st.measure == 'entropy') & ~st.horizon.isin(['all', 'risk objects'])][['horizon', 'auroc', 'err', 'unc']].round(3).to_string(index=False))
    print('frame', json.dumps(out['frame']))
    print(tl.round(3).to_string(index=False))
    for nm in U:
        for grp in ('all', 'held-out', 'ID'):
            o = out['scenario'][nm][grp]
            print('%-20s %-8s n %3d rho %+.2f [%+.2f, %+.2f] err_frames %+.2f FA %+.2f quint %s drop %s' % (nm, grp, o['n'], o['spearman_riou'], o['ci'][0], o['ci'][1],
                  o['spearman_err_frames'], o['spearman_false_alarm'], np.round(o['riou_by_quintile'], 3), {k: round(v, 3) for k, v in o['riou_after_dropping_top_pct'].items()}))


if __name__ == '__main__':
    main()
