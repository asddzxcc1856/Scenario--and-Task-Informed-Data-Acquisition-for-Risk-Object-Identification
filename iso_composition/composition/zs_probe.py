"""Layer 1 of PROTOCOL_progressive.md on the LEARNED FEATURES (user 2026-11-08): for every ISO 34504 condition value, does the trained
model's scenario representation Z_S encode it (representation), and does the model handle scenarios with it (behaviour)?  Together they
separate what the model learned from what it did not, and say what to improve.

Z_S comes from p1_dump.py --zs (rows_zs_<N>_{conf,train}/chunk_NNNN.zs.npz): per matched GT-risk row (one target frame) h_ego / h_risk
(512, LSTM states) / x_risk (128, pre-head) / pool (512, attention-pooled scene); a record (variant x risk object, as records.csv) is
the mean over its frames.

Representation (probe): per ISO dimension, records with exactly one value in it; values with >= MIN_EV training AND test events.
Standardised multinomial logistic regression, C chosen by GroupKFold over training events, fitted on the TRAINING records, scored on
the TEST records (events never in training) -> per value one-vs-rest AUROC with an event-bootstrap 95 % interval, against a null
of NPERM label permutations (refit on permuted training labels).  represented = AUROC >= REP_AUC and lower bound > null 95th pct.
Behaviour (user 11-08: the official risk-tube metrics, not AUROC): per test record the CRTP metrics of capability.per_record --
Risk-IoU, Coverage, Tube Volume, Time Consistency, Boundary Alignment -- frame means over the record; per value the record mean with
an event-bootstrap 95 % interval.  Judged on Risk-IoU with the /iso/capability bands (capability.JUDGE, BANDS):
good = lower bound >= 0.5, poor = upper bound < 0.3, fair otherwise.  The other four metrics are reported (which part fails).
Diagnosis (representation x behaviour band): 已掌握 (rep, good) / 有表示、部分轉移 (rep, fair) / 有表示、沒轉移 (rep, poor) /
沒表示、但表現好 (no rep, good: the condition need not be encoded, or the probe misses it) / 沒表示、表現中等 (no rep, fair) /
沒學到 (no rep, poor) / 無法判定 (< MIN_EV events).
    python zs_probe.py F463 rb__r2x_tyF463last_gt      -> out/zs/<N>_layer1.json
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from capability import BANDS, boot, per_record
from diversity import CORE, OUT, load, short

P1 = ('/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis'
      '/six_layer/riskbench/phase1/out')
FEATS = {'ego+risk': ('h_ego', 'h_risk'), 'h_ego': ('h_ego',), 'h_risk': ('h_risk',), 'x_risk': ('x_risk',), 'pool': ('pool',)}
MAIN = 'ego+risk'
MIN_EV, REP_AUC, NPERM, NB = 3, 0.75, 20, 1000
METS = ('riou', 'cov', 'tv', 'tc', 'ba')         # Risk-IoU, Coverage, Tube Volume, Time Consistency, Boundary Alignment
DCOLS = ['variant', 'frame', 'obj_id', 'risk', 'risk_iou', 'covered', 'tc', 'ba', 'pred_vol', 'gt_vol'] + \
        ['%s%d' % (c, k) for c in 'psg' for k in range(8)]


def zs_records(n):
    """(variant, obj) -> {vector name: frame mean}"""
    acc = defaultdict(lambda: defaultdict(list))
    for sp in ('conf', 'train'):
        for f in sorted(glob.glob(os.path.join(P1, 'rows_zs_%s_%s*' % (n, sp), 'chunk_*.parquet'))):
            r = pd.read_parquet(f, columns=['variant', 'obj_id'])
            z = np.load(f[:-8] + '.zs.npz')
            h = np.where(z['has'])[0]
            sel = slice(None) if 'idx' in z.files else h            # 11-08 files hold the risk rows only (idx); older ones every row
            arr = {v: z[v][sel].astype(np.float32) for v in ('h_ego', 'h_risk', 'x_risk', 'pool')}   # read each array once
            for j, i in enumerate(h):
                k = (r.variant.iat[i], int(r.obj_id.iat[i]))
                for v in arr:
                    acc[k][v].append(arr[v][j])
    return {k: {v: np.mean(np.asarray(x, np.float32), 0) for v, x in d.items()} for k, d in acc.items()}


def metrics(n):
    """(variant, obj) -> official per-record metrics of the test record (conf dump; chunks without risk rows lack the metric columns)"""
    import pyarrow.parquet as pq
    fs = sorted(glob.glob(os.path.join(P1, 'rows_zs_%s_conf' % n, 'chunk_*.parquet')))
    r = pd.concat(pd.read_parquet(f, columns=[c for c in DCOLS if c in pq.read_schema(f).names]).reindex(columns=DCOLS) for f in fs)
    m, _, _ = per_record(r, lambda f: int(f) / 20)                  # RiskBench 20 FPS (only for ps/pe, unused here)
    return m[list(METS)]


def boot_auc(y, s, ev, seed=0):
    u, inv = np.unique(ev, return_inverse=True)
    rng, b = np.random.default_rng(seed), []
    idx = [np.where(inv == j)[0] for j in range(len(u))]
    for _ in range(NB):
        i = np.concatenate([idx[j] for j in rng.integers(0, len(u), len(u))])
        if 0 < y[i].sum() < len(i):
            b.append(roc_auc_score(y[i], s[i]))
    return [float(roc_auc_score(y, s)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def fit(X, y, g):
    best = None
    for C in (0.001, 0.01, 0.1):
        sc = []
        for a, b in GroupKFold(min(5, len(set(g)))).split(X, y, g):
            if len(set(y[a])) < len(set(y)):
                continue
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X[a], y[a])
            sc.append(np.mean(m.predict(X[b]) == y[b]))
        if sc and (best is None or np.mean(sc) > best[0]):
            best = (np.mean(sc), C)
    C = best[1] if best else 0.01
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X, y), C


def main(n, it):
    Z = zs_records(n)
    d = load(it)
    d = d[[(v, int(o)) in Z for v, o in zip(d.variant, d.obj)]].reset_index(drop=True)
    M = metrics(n)
    for k in METS:
        d[k] = M[k].reindex(pd.MultiIndex.from_arrays([d.variant, d.obj.astype(int)])).values
    print(n, 'records with Z_S', len(d), d.split.value_counts().to_dict())
    dims = sorted({k for v in d.v for k in v})
    out = dict(model=n, it=it, n_records=len(d), params=dict(MIN_EV=MIN_EV, REP_AUC=REP_AUC, NPERM=NPERM, BANDS=BANDS, JUDGE='riou'),
               overall={k: float(np.nanmean(d[k][d.split == 'test'])) for k in METS}, dims=[])
    for dim in dims:
        one = d[[len(v.get(dim, ())) == 1 for v in d.v]]
        val = np.array([v[dim][0] for v in one.v])
        tr, te = (one.split == 'train').values, (one.split == 'test').values
        evs = {x: (one.event[tr & (val == x)].nunique(), one.event[te & (val == x)].nunique()) for x in set(val)}
        keep = sorted(x for x, (a, b) in evs.items() if a >= MIN_EV and b >= MIN_EV)
        D = dict(dim=dim, core=dim in CORE, values=[], probe={})
        rows = {x: dict(value=x, label=short(x), train_events=evs[x][0], test_events=evs[x][1]) for x in sorted(evs)}
        # behaviour per value (every value with test events, also the ones too rare to probe)
        for x in rows:
            t = one[te & (val == x)]
            rows[x]['beh_n'] = int(t.dropna(subset=['riou']).event.nunique())
            for k in METS:
                rows[x][k] = [float(t[k].mean()) if t[k].notna().any() else None, *map(float, boot(t[k].values, t.event.values))]
        if len(keep) >= 2:
            m = np.isin(val, keep)
            for fname, parts in FEATS.items():
                X = np.stack([np.concatenate([Z[(a, int(b))][p] for p in parts]) for a, b in zip(one.variant[m], one.obj[m])])
                y, g, trm, tem = val[m], one.event.values[m], tr[m], te[m]
                clf, C = fit(X[trm], y[trm], g[trm])
                P = clf.predict_proba(X[tem]); cls = list(clf.classes_)
                bal = float(np.mean([np.mean(clf.predict(X[tem])[y[tem] == x] == x) for x in keep]))
                null = defaultdict(list)
                if fname == MAIN:
                    rng = np.random.default_rng(1)
                    for _ in range(NPERM):
                        yp = y[trm].copy()
                        # permute labels between training EVENTS (records of one event keep one label)
                        ue = np.unique(g[trm]); lab = {e: yp[g[trm] == e][0] for e in ue}; perm = dict(zip(ue, rng.permutation([lab[e] for e in ue])))
                        yp = np.array([perm[e] for e in g[trm]])
                        if len(set(yp)) < len(keep):
                            continue
                        Pp = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X[trm], yp).predict_proba(X[tem])
                        for x in keep:
                            null[x].append(roc_auc_score(y[tem] == x, Pp[:, cls.index(x)]))
                D['probe'][fname] = dict(C=C, bal_acc=bal, chance=1 / len(keep), n_train=int(trm.sum()), n_test=int(tem.sum()))
                for x in keep:
                    a = boot_auc((y[tem] == x).astype(int), P[:, cls.index(x)], g[tem])
                    rows[x].setdefault('auc', {})[fname] = a
                    if fname == MAIN:
                        rows[x]['null95'] = float(np.percentile(null[x], 95)) if null[x] else 0.5
        for x, r in rows.items():
            a = r.get('auc', {}).get(MAIN)
            r['rep'] = None if a is None else bool(a[0] >= REP_AUC and a[1] > r['null95'])
            lo, hi = r['riou'][1], r['riou'][2]
            r['beh'] = None if r['beh_n'] < MIN_EV or not np.isfinite(lo) else \
                'good' if lo >= BANDS[1] else 'poor' if hi < BANDS[0] else 'fair'
            if r['rep'] is None or r['beh'] is None:
                r['diag'] = '無法判定'
            else:
                r['diag'] = {(True, 'good'): '已掌握', (True, 'fair'): '有表示、部分轉移', (True, 'poor'): '有表示、沒轉移',
                             (False, 'good'): '沒表示、但表現好', (False, 'fair'): '沒表示、表現中等', (False, 'poor'): '沒學到'}[(r['rep'], r['beh'])]
            D['values'].append(r)
        out['dims'].append(D)
        pm = D['probe'].get(MAIN)
        print('%-70s probe %s | %s' % (dim[:70], 'bal %.2f (chance %.2f)' % (pm['bal_acc'], pm['chance']) if pm else '—',
                                       ' '.join('%s:%s' % (r['label'][:14], r['diag']) for r in D['values'] if r['diag'] != '無法判定')))
    os.makedirs(os.path.join(OUT, 'zs'), exist_ok=True)
    json.dump(out, open(os.path.join(OUT, 'zs', '%s_layer1.json' % n), 'w'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main(*sys.argv[1:3])
