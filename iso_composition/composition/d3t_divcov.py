"""Diversity vs coverage vs amount on D3T (user 11-23: "I don't want 'more data is better'; I want to know whether more DIVERSE data is
better, and whether having seen more of the target's pairs / single values is better").  Exploratory, D3T runs with a finished dump.

D3T fixes the total at 6,000 risk windows, so every model has the same amount overall; per (run r, held-out target t):
  amount    shared_k   windows (per 1k) of training compositions sharing >= 1 of D1-D3 with t   (data relevant to t)
  coverage  sc_t       target's 3 single values seen in training (0-3)
            k_t        target's 3 value pairs seen in training (0-3)
  diversity n_src      number of distinct training compositions sharing >= 1 dimension with t   (richness of the relevant data)
            even_src   evenness of shared_k over those compositions = exp(entropy) / n_src         (balance of the relevant data)
            eff_n      effective number of compositions of the WHOLE training set = exp(entropy)  (run-level, table T1)
y = held-out Risk-IoU of t in run r (record -> event -> target mean, d3t_analyze.outcomes).
Pooled  within-target regressions (target fixed effects; SE clustered by complementary pair, d3t_analyze.fit):
        A amount | B amount + coverage | C amount + diversity | D amount + whole-set diversity | E everything
        -> does coverage / diversity explain Risk-IoU beyond the amount of relevant data?  within-target R2 per model
Per target  across the runs: y ~ measure + shared_k (partial slope of the measure, amount held fixed), run bootstrap CI, BH over targets
    python d3t_divcov.py   -> out/d3h/transfer/divcov.json"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

import d3t_analyze as A

TD = A.TD
rng = np.random.default_rng(0)
NB = 1000
MEAS = ['sc_t', 'k_t', 'n_src', 'even_src', 'eff_n']
NAMES = {'shared_k': '相關資料量（共享 ≥ 1 維的 windows，千）', 'sc_t': '看過的單一值數（0–3）', 'k_t': '看過的配對數（0–3）',
         'n_src': '相關組合數（共享 ≥ 1 維的不同組合）', 'even_src': '相關資料的均勻度', 'eff_n': '整體有效組合數'}
MODELS = {'A 只有資料量': ['shared_k'], 'B 資料量 ＋ 覆蓋': ['shared_k', 'sc_t', 'k_t'], 'C 資料量 ＋ 相關資料多元': ['shared_k', 'n_src', 'even_src'],
          'D 資料量 ＋ 整體多元': ['shared_k', 'eff_n'], 'E 全部': ['shared_k', 'sc_t', 'k_t', 'n_src', 'even_src', 'eff_n']}


def table():
    D = json.load(open(os.path.join(TD, 'design.json')))
    tg = pd.read_csv(os.path.join(TD, 'targets.csv'))
    K = pd.DataFrame(json.load(open(os.path.join(TD, 'd3t_rank.json')))['models'])
    eff = K[K.pattern == 'all'].drop_duplicates('model').set_index('model').effective_n.to_dict()
    rows = []
    for r in D['runs']:
        used = {tuple(c.split('|')): x / 1000 for c, x in r['used_compositions'].items() if x > 0}
        q = np.array(list(used.values())); q = q / q.sum()
        eff_r = eff.get(r['name'], float(np.exp(-(q * np.log(q)).sum())))
        for t in tg.target:
            tt = tuple(t.split('|'))
            sh = {c: x for c, x in used.items() if A.shared(c, tt)}
            w = np.array(list(sh.values()))
            p = w / w.sum() if len(w) else w
            rows.append(dict(run=r['name'], pair=r['pair'], target=t, shared_k=float(w.sum()), n_src=len(sh),
                             even_src=float(np.exp(-(p * np.log(p)).sum()) / len(p)) if len(p) > 1 else np.nan,
                             sc_t=sum(any(c[j] == tt[j] for c in used) for j in range(3)),
                             k_t=sum(any(c[i] == tt[i] and c[j] == tt[j] for c in used) for i, j in [(0, 1), (0, 2), (1, 2)]), eff_n=eff_r))
    X = pd.DataFrame(rows)
    rec = pd.read_parquet(os.path.join(A.OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].copy()
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    T = rec[rec.c.isin(set(X.target))][['variant', 'obj', 'event', 'c']]
    return X.merge(A.outcomes(D['runs'], T), on=['run', 'target'])


def within_r2(L, cols):
    dm = lambda v: v - v.groupby(L.target).transform('mean')
    Xd = np.column_stack([dm(L[c]) for c in cols]); yd = dm(L.y).to_numpy()
    b = np.linalg.lstsq(Xd, yd, rcond=None)[0]
    return float(1 - ((yd - Xd @ b) ** 2).sum() / (yd ** 2).sum())


def per_target(L):
    out = []
    for t, g in L.groupby('target'):
        row = dict(target=t, runs=len(g), events=None, y=float(g.y.mean()), y_sd=float(g.y.std()))
        y = g.y.to_numpy(); a = g.shared_k.to_numpy()
        for m in MEAS:
            x = g[m].to_numpy(float)
            if np.isnan(x).any() or len(np.unique(x)) < 2 or (len(np.unique(x)) <= 4 and min(np.unique(x, return_counts=True)[1]) < 3):
                continue
            Z = np.c_[np.ones(len(y)), x, a]
            b = np.linalg.lstsq(Z, y, rcond=None)[0]
            res = y - Z @ b
            V = np.linalg.pinv(Z.T @ Z) * (res @ res) / (len(y) - 3)
            se = float(np.sqrt(V[1, 1])); p = float(2 * stats.t.sf(abs(b[1] / se), len(y) - 3)) if se > 0 else np.nan
            bs = []
            for _ in range(NB):
                i = rng.integers(0, len(y), len(y))
                if len(np.unique(x[i])) > 1:
                    bs.append(np.linalg.lstsq(Z[i], y[i], rcond=None)[0][1])
            # partial Spearman: rank residuals of measure and y after removing the amount
            rx = stats.rankdata(x); ry = stats.rankdata(y); ra = stats.rankdata(a)
            ex = rx - np.polyval(np.polyfit(ra, rx, 1), ra); ey = ry - np.polyval(np.polyfit(ra, ry, 1), ra)
            row[m] = dict(b=float(b[1]), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], p=p,
                          prho=float(np.corrcoef(ex, ey)[0, 1]), sd=float(x.std()))
        out.append(row)
    for m in MEAS:
        idx = [i for i, r in enumerate(out) if m in r]
        for i, q in zip(idx, A.bh([out[i][m]['p'] for i in idx])):
            out[i][m]['q'] = q
    return out


def main():
    L = table()
    tg = pd.read_csv(os.path.join(TD, 'targets.csv'))
    print('runs', L.run.nunique(), 'rows', len(L))
    pooled = {}
    for nm, cols in MODELS.items():
        Lm = L.dropna(subset=cols)
        f = A.fit(Lm, None, cols)
        f['cols'] = cols; f['within_r2'] = within_r2(Lm, cols); f['rows'] = len(Lm)
        f['within_sd'] = [float(Lm.groupby('target')[c].std().mean()) for c in cols]
        pooled[nm] = f
        print(nm, 'R2 %.3f' % f['within_r2'], {c: (round(b, 4), round(p, 4)) for c, b, p in zip(cols, f['beta'], f['p']) if b is not None})
    noleak = L[L.target != A.LEAK].dropna(subset=MODELS['E 全部'])
    fe = A.fit(noleak, None, MODELS['E 全部']); fe['cols'] = MODELS['E 全部']
    dm = L.copy()
    for c in ['shared_k'] + MEAS:
        dm[c] = dm[c] - dm.groupby('target')[c].transform('mean')
    corr = dm[['shared_k'] + MEAS].corr().round(3).to_dict()
    pt = per_target(L)
    ev = dict(zip(tg.target, tg.test_events.astype(int)))
    for r in pt:
        r['events'] = ev.get(r['target'])
    summ = {m: dict(n=sum(m in r for r in pt), sig=sum(m in r and r[m]['q'] < .05 for r in pt), pos=sum(m in r and r[m]['b'] > 0 for r in pt),
                    med_prho=float(np.median([r[m]['prho'] for r in pt if m in r])) if any(m in r for r in pt) else None) for m in MEAS}
    print('per-target', summ)
    desc = {c: dict(mean=float(L[c].mean()), within_sd=float(L.groupby('target')[c].std().mean()), lo=float(L[c].min()), hi=float(L[c].max())) for c in ['shared_k'] + MEAS}
    json.dump(A_clean(dict(runs=int(L.run.nunique()), runs_total=40, pairs=int(L.pair.nunique()), names=NAMES, pooled=pooled, noleak_E=fe,
                           within_corr=corr, desc=desc, per_target=pt, summary=summ, k_dist=L.k_t.value_counts().sort_index().to_dict(),
                           sc_dist=L.sc_t.value_counts().sort_index().to_dict())), open(os.path.join(TD, 'divcov.json'), 'w'))


def A_clean(o):
    if isinstance(o, dict):
        return {str(k): A_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [A_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


if __name__ == '__main__':
    main()
