"""Three-dimension composition sampling, Phase 2A results = Held-out Pairwise Coverage Analysis + data reduction vs Full-64
(user 11-17 "fix all": pre-registered rules in out/d3h/preregistration.json; nothing here may change them after results are seen).

Runs: out/d3h/pilot.json (Full-64 + 12 pilots) + D3_FULL_N64_t1/_t2 (training seeds 1/2) + D3_FULL_N87 (ceiling: trains on 23 of the
held-out compositions, so its held-out score is NOT out-of-distribution).  Runs without a finished dump are skipped (listed as pending).
Dumps: six_layer/riskbench/phase1/out/rows_detd3_<run>_test (BPT_test, GT boxes) and rows_detd3ni_<run>_test (BPT_testni).
  record r       mean per-frame Risk-IoU of a GT risk object (variant, obj) over its risk frames (as cs_analyze.py)
  composition    r_c = mean over the composition's test events of the event's mean record Risk-IoU
  P (macro)      mean r_c over the 28 fixed held-out compositions (primary);  weighted = mean over their records
  ID             macro over the test compositions the run trained on
  k(C)           seen pairs (D1D2, D1D3, D2D3) of held-out C in the run's training compositions, 0..3
  Delta          P_S - P_full, P_full = mean over the available Full-64 seeds; 95 % interval = paired bootstrap (held-out compositions,
                 then events within each; same draws for every run) widened by the Full-64 seed variance s2 * (1 + 1/n_seeds);
                 non-inferior iff lower bound > -0.10 * P_full (provisional while < 2 Full seeds)
  data ratio     risk windows / 19,387 (the 10,974 non-interactive windows of every run not counted); DRR = 1 - ratio
  AUROC          object-frame, score = max_t s_t over the 8 steps, label = GT risk object, on held-out composition clips
  false alarm    share of BPT_testni clips with any predicted tube (pred_vol > 0)
    python d3_analyze.py   -> out/d3h/results.json"""
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from capability import P1
from diversity import OUT

D3 = os.path.join(OUT, 'd3h')
NB = 2000
EPS = 0.10
FULL = 'D3_FULL_N64'
PAIRS = list(itertools.combinations(range(3), 2))


def pairs_of(c):
    return [(i, c[i], j, c[j]) for i, j in PAIRS]


def load(run):
    fs = sorted(glob.glob(os.path.join(P1, 'rows_detd3_%s_test' % run, 'chunk_*.parquet')))
    if not fs or not os.path.exists(os.path.join(P1, 'rows_detd3_%s_test' % run, 'done')):
        return None
    return pd.concat([pd.read_parquet(f, columns=['variant', 'obj_id', 'risk', 'risk_iou', 'ba'] + ['s%d' % i for i in range(8)]) for f in fs])


def false_alarm(run):
    d = os.path.join(P1, 'rows_detd3ni_%s_test' % run)
    fs = sorted(glob.glob(os.path.join(d, 'chunk_*.parquet')))
    if not fs or not os.path.exists(os.path.join(d, 'done')):
        return None
    y = pd.concat([pd.read_parquet(f, columns=['variant', 'pred_vol']) for f in fs])
    return float((y.pred_vol > 0).groupby(y.variant).any().mean())


def main():
    S = json.load(open(os.path.join(D3, 'summary.json')))
    pl = json.load(open(os.path.join(D3, 'pilot.json')))['runs']
    HO = S['holdout']['fixed']
    full = next(r for r in pl if r['name'] == FULL)
    runs = [dict(r, kind='Full-64' if r['name'] == FULL else 'pilot') for r in pl]
    runs += [dict(full, name=FULL + '_t%d' % s, training_seed=s, kind='Full-64') for s in (1, 2)]
    d3 = pd.read_csv(os.path.join(OUT, 'd3', 'composition_statistics.csv'))
    all87 = d3[d3.training_windows > 0].composition.tolist()
    runs.append(dict(name='D3_FULL_N87', N=87, strategy='Full-87', training_seed=0, risk_windows=24521, compositions=all87, kind='Full-87'))
    rec = pd.read_parquet(os.path.join(OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].copy()
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    T = rec[['variant', 'obj', 'event', 'c']]
    th = T[T.c.isin(HO)]
    hv = set(th.variant)
    # fixed bootstrap draws: compositions, then events within each composition
    rng = np.random.default_rng(0)
    ev = {c: sorted(th[th.c == c].event.unique()) for c in HO}
    draws = []
    for _ in range(NB):
        cs = rng.choice(len(HO), len(HO))
        draws.append([(HO[i], list(rng.choice(ev[HO[i]], len(ev[HO[i]])))) for i in cs])
    out, pending, rcs = [], [], {}
    for r in runs:
        x = load(r['name'])
        if x is None:
            pending.append(r['name'])
            continue
        s = x[x.risk == 1].groupby(['variant', 'obj_id']).agg(riou=('risk_iou', 'mean'), ba=('ba', 'mean')).reset_index().rename(columns={'obj_id': 'obj'})
        t = T.merge(s, on=['variant', 'obj'], how='left')
        cover = float(t[t.c.isin(HO)].riou.notna().mean())
        t = t.dropna(subset=['riou'])
        e = t.groupby(['c', 'event']).riou.mean()
        rc = e.groupby(level=0).mean()
        sel = set(r['compositions'])
        tp = {p for c in sel for p in pairs_of(c.split('|'))}
        k = {c: sum(p in tp for p in pairs_of(c.split('|'))) for c in HO}
        ho = t[t.c.isin(HO)]
        idc = [c for c in rc.index if c in sel and c not in HO]
        xa = x[x.variant.isin(hv)]
        auroc = float(roc_auc_score(xa.risk, xa[['s%d' % i for i in range(8)]].max(axis=1))) if xa.risk.nunique() == 2 else None
        rcs[r['name']] = (rc, e)
        out.append(dict(name=r['name'], kind=r['kind'], N=r['N'], strategy=r['strategy'], training_seed=r.get('training_seed', 0),
                        risk_windows=int(r['risk_windows']), data_ratio=round(r['risk_windows'] / S['holdout']['windows_after'], 4),
                        held_coverage=round(cover, 4), P_macro=float(rc.reindex(HO).mean()), P_weighted=float(ho.riou.mean()),
                        BA_macro=float(ho.groupby(['c', 'event']).ba.mean().groupby(level=0).mean().mean()),
                        P_ID=float(rc[idc].mean()) if idc else None, n_ID=len(idc), AUROC=auroc, false_alarm_clips=false_alarm(r['name']),
                        held_trained=len([c for c in HO if c in sel]),
                        k_counts={str(j): sum(v == j for v in k.values()) for j in range(4)},
                        P_by_k={str(j): (float(rc.reindex([c for c in HO if k[c] == j]).mean()) if any(v == j for v in k.values()) else None) for j in range(4)},
                        per_comp={c: dict(r=None if pd.isna(rc.get(c)) else float(rc[c]), k=k[c]) for c in HO}))

    def bstat(name):
        rc, e = rcs[name]
        em = e.to_dict()
        return np.array([np.mean([np.mean([em[(c, v)] for v in vs]) for c, vs in dr]) for dr in draws])

    fulls = [o for o in out if o['kind'] == 'Full-64']
    res = dict(prereg=json.load(open(os.path.join(D3, 'preregistration.json'))), pending=pending, held_out=len(HO), runs=out)
    if fulls:
        Pf = float(np.mean([o['P_macro'] for o in fulls]))
        s2 = float(np.var([o['P_macro'] for o in fulls], ddof=1)) if len(fulls) > 1 else 0.0
        bf = np.mean([bstat(o['name']) for o in fulls], axis=0)
        for o in out:
            o['retention'] = o['P_macro'] / Pf
            o['DRR'] = round(1 - o['data_ratio'], 4)
            if o['kind'] == 'pilot':
                dlt = bstat(o['name']) - bf
                sd = float(np.sqrt(dlt.var(ddof=1) + s2 * (1 + 1 / len(fulls))))
                D = o['P_macro'] - Pf
                o['delta'], o['delta_lo'], o['delta_hi'] = D, D - 1.96 * sd, D + 1.96 * sd
                o['non_inferior'] = bool(o['delta_lo'] > -EPS * Pf)
        res['full'] = dict(P_full=Pf, seeds=[o['training_seed'] for o in fulls], seed_P=[o['P_macro'] for o in fulls], seed_sd=float(np.sqrt(s2)),
                           margin=EPS * Pf, provisional=len(fulls) < 2)
        summ = []
        for m in ('Single-Condition', 'Pairwise', 'Random'):
            xs = sorted([o for o in out if o['strategy'] == m], key=lambda o: o['N'])
            ni = [o for o in xs if o.get('non_inferior')]
            pts = [(o['N'], o['retention']) for o in xs] + [(64, 1.0)]
            grid = [16, 24, 32, 48, 64]
            aulc = float(np.trapz([p[1] for p in pts], [p[0] for p in pts]) / 48) if [p[0] for p in pts] == grid else None
            summ.append(dict(strategy=m, runs=len(xs), min_data_ratio=min([o['data_ratio'] for o in ni], default=None),
                             min_N=min([o['N'] for o in ni], default=None), max_DRR=max([o['DRR'] for o in ni], default=None), AULC=aulc))
        res['strategies'] = summ
    # pooled k analysis: within-composition deviation of r_c from the composition's mean over pilot runs, by k
    pil = [o for o in out if o['kind'] == 'pilot']
    if len(pil) > 1:
        L = pd.DataFrame([dict(run=o['name'], c=c, r=v['r'], k=v['k']) for o in pil for c, v in o['per_comp'].items() if v['r'] is not None])
        L['dev'] = L.r - L.groupby('c').r.transform('mean')
        res['k_pooled'] = [dict(k=int(j), n=int(len(g)), comps=int(g.c.nunique()), mean_r=float(g.r.mean()), within_dev=float(g.dev.mean()))
                           for j, g in L.groupby('k')]
    json.dump(res, open(os.path.join(D3, 'results.json'), 'w'), indent=1)
    print('pending:', pending)
    for o in out:
        print('%-18s N %2d ratio %.2f cover %.2f | P %.3f ID %s k %s %s' % (o['name'], o['N'], o['data_ratio'], o['held_coverage'], o['P_macro'],
              '%.3f' % o['P_ID'] if o['P_ID'] is not None else '-', o['k_counts'],
              ('Δ %+.3f [%+.3f, %+.3f] NI=%s' % (o['delta'], o['delta_lo'], o['delta_hi'], o['non_inferior'])) if 'delta' in o else ''))
    if 'full' in res:
        print('P_full %.3f seeds %s margin %.3f provisional %s' % (res['full']['P_full'], res['full']['seeds'], res['full']['margin'], res['full']['provisional']))


if __name__ == '__main__':
    main()
