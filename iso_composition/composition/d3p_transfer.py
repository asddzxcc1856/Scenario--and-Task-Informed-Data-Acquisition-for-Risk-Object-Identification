"""Transfer ability of the Phase 2A models (user 11-19: "Phase 2A的實驗模型應該也要先評估一次Transfer 的能力").
EXPLORATORY: not pre-registered, does not change out/d3h/transfer/preregistration.json (D3T stays the confirmatory test).
Results are worded as transfer ability learned from source compositions (user 11-17).

Same outcome and exposure as d3t_analyze.py, applied to the finished Phase 2A runs (12 pilots + Full-64 seeds 0/1/2; Full-87 left out:
it trains on 23 of the targets).
  y[r,t]    held-out Risk-IoU of target t in run r (record -> event mean -> target mean)
  x_M[r,t]  run r's risk windows (per 1,000) from single-composition training variants whose composition shares exactly pattern M with t
  x_none    windows from compositions sharing nothing with t
Difference from D3T: run size is not fixed (3.9k-19.4k windows) and selection is by strategy, not random, so exposure moves with total
data.  Two models, target fixed effects, standard errors clustered by training set (the 3 Full-64 seeds = one cluster):
  A  y ~ x_M (6) + x_none       beta_M = gain per 1k windows of pattern M
  B  y ~ x_M (6) + total         gamma_M = beta_M - beta_none = gain of shared-pattern windows over the same amount of unrelated windows
     (transfer beyond 'more data'); BH over the 6 gamma_M
  LOTO  leave one target out, model B coefficients rank that target's runs (Spearman)
    python d3p_transfer.py   -> out/d3h/transfer/phase2a_transfer.json
11-19 (user: the same transfer analysis must also be shown on D3T, to see whether it agrees with D3): TR_SET=d3t runs every step on the
D3T runs instead (design.json; clusters = complementary pairs, training set = run; Full-64 seeds kept only as the reference / Full
columns, not in the regressions) and writes d3t_* files; nothing is estimated before MINPAIRS complete pairs (ready = false).
    TR_SET=d3t python d3p_transfer.py   -> out/d3h/transfer/d3t_transfer.json
11-20 (user: D3T must consider Single-Condition and Pairwise coverage): every run gets SC / PC of the compositions it actually trained on
(d3_feasibility.py definitions over the 64 scope compositions); every (run, target) gets cov_D1..cov_D3 (the target's value of that
dimension occurs in training), cov_D1D2 / cov_D1D3 / cov_D2D3 (the target's pair occurs), sc_t = sum of the three value indicators, k_t =
sum of the three pair indicators (= k of the held-out pairwise coverage analysis).
11-20 (user: coverage must be confirmed on the held-out set): per run also held_SC = mean over the 28 held-out targets of sc_t / 3,
held_PC = mean of k_t / 3, held_k0..3 = number of targets with k_t = 0..3, and set versions held_SC_set / held_PC_set = share of the
distinct held-out values (pairs) of each dimension (pair of dimensions) that occur in training.  For Phase 2A held_k is checked against
pilot.json (written by d3_pilot.py from the selected compositions) and any mismatch is reported."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from bpt_space import where_map
from d3t_analyze import PATS, LEAK, TD, bh, fit, outcomes, shared
from diversity import OUT

D3 = os.path.join(OUT, 'd3h')
SET = os.environ.get('TR_SET', 'phase2a')
PFX = SET + '_'
MINPAIRS = int(os.environ.get('TR_MINPAIRS', 4))
FULLS = ['D3_FULL_N64', 'D3_FULL_N64_t1', 'D3_FULL_N64_t2']


def build():
    """-> HO, runs, U (run, design, target, source, pattern, windows/1k of single-composition variants), L (run x target pattern exposure + y)"""
    S = json.load(open(os.path.join(D3, 'summary.json')))
    HO = S['holdout']['fixed']
    pl = json.load(open(os.path.join(D3, 'pilot.json')))['runs']
    full = next(r for r in pl if r['name'] == 'D3_FULL_N64')
    fulls = [dict(full, design='D3_FULL_N64', trainset='D3_FULL_N64')] + [dict(full, name='D3_FULL_N64_t%d' % s, design='D3_FULL_N64', trainset='D3_FULL_N64') for s in (1, 2)]
    if SET == 'd3t':
        DT = json.load(open(os.path.join(TD, 'design.json')))
        runs = [dict(name=r['name'], design='P%02d' % r['pair'], trainset=r['name'], strategy='D3T', N=len(r['selected']), risk_windows=r['risk_windows'],
                     train_variants=r['variants']) for r in DT['runs']] + fulls
    else:
        runs = [dict(r, design=r['name'], trainset=r['name']) for r in pl if r['name'] != 'D3_FULL_N64'] + fulls
    rec = pd.read_parquet(os.path.join(OUT, 'bpt', 'records.parquet'))
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    cs = rec[rec.cs_split == 'train'].groupby('variant').c.agg(lambda x: frozenset(x))
    w = where_map()
    win = {}
    scope = [tuple(c.split('|')) for c in json.load(open(os.path.join(D3, 'sampling_config.json')))['scope']]
    VS = [{c[j] for c in scope} for j in range(3)]
    PP = [(0, 1), (0, 2), (1, 2)]
    PS = {(i, j): {(c[i], c[j]) for c in scope} for i, j in PP}
    X, U = [], []
    for r in runs:
        used = {}
        for v in r['train_variants']:
            if len(cs[v]) == 1:
                if v not in win:
                    win[v] = len(os.listdir(os.path.join(w[v], 'rgb_front'))) - 2
                c = next(iter(cs[v]))
                used[c] = used.get(c, 0) + win[v]
        uc = [tuple(c.split('|')) for c in used]
        r['SC'] = float(np.mean([len({c[j] for c in uc} & VS[j]) / len(VS[j]) for j in range(3)]))
        r['PC'] = float(np.mean([len({(c[i], c[j]) for c in uc} & PS[(i, j)]) / len(PS[(i, j)]) for i, j in PP]))
        sv = [{c[j] for c in uc} for j in range(3)]
        sp = {(i, j): {(c[i], c[j]) for c in uc} for i, j in PP}
        for t in HO:
            tt = tuple(t.split('|'))
            row = dict(run=r['name'], pair=r['design'], trainset=r['trainset'], target=t, SC=r['SC'], PC=r['PC'], **{p: 0.0 for p in PATS + ['none']},
                       **{'cov_D%d' % (j + 1): int(tt[j] in sv[j]) for j in range(3)},
                       **{'cov_D%dD%d' % (i + 1, j + 1): int((tt[i], tt[j]) in sp[(i, j)]) for i, j in PP})
            row['sc_t'] = row['cov_D1'] + row['cov_D2'] + row['cov_D3']
            row['k_t'] = row['cov_D1D2'] + row['cov_D1D3'] + row['cov_D2D3']
            for c, x in used.items():
                m = shared(tuple(c.split('|')), tt) or 'none'
                row[m] += x / 1000
                U.append(dict(run=r['name'], pair=r['design'], target=t, source=c, pattern=m, x=x / 1000))
            X.append(row)
    X = pd.DataFrame(X)
    X['total'] = X[PATS + ['none']].sum(axis=1)
    hv = [{t.split('|')[j] for t in HO} for j in range(3)]
    hp = {(i, j): {(t.split('|')[i], t.split('|')[j]) for t in HO} for i, j in PP}
    for r in runs:
        g = X[X.run == r['name']]
        r['held_SC'], r['held_PC'] = float(g.sc_t.mean() / 3), float(g.k_t.mean() / 3)
        for k in range(4):
            r['held_k%d_calc' % k] = int((g.k_t == k).sum())
        uc = [tuple(c.split('|')) for c in {u['source'] for u in U if u['run'] == r['name']}]
        r['held_SC_set'] = float(np.mean([len({c[j] for c in uc} & hv[j]) / len(hv[j]) for j in range(3)]))
        r['held_PC_set'] = float(np.mean([len({(c[i], c[j]) for c in uc} & hp[(i, j)]) / len(hp[(i, j)]) for i, j in PP]))
        if 'held_k0' in r and [r['held_k%d' % k] for k in range(4)] != [r['held_k%d_calc' % k] for k in range(4)]:
            print('WARNING held_k mismatch %s: pilot.json %s vs trained compositions %s' % (r['name'], [r['held_k%d' % k] for k in range(4)],
                                                                                          [r['held_k%d_calc' % k] for k in range(4)]))
    for c in ('held_SC', 'held_PC', 'held_SC_set', 'held_PC_set'):
        X[c] = X.run.map({r['name']: r[c] for r in runs})
    te = rec[rec.cs_split == 'test']
    T = te[te.c.isin(HO)][['variant', 'obj', 'event', 'c']]
    w_of = te[te.c.isin(HO)].groupby('c').event.nunique().to_dict()
    Y = outcomes([dict(name=r['name']) for r in runs], T)
    L = X.merge(Y, on=['run', 'target']) if len(Y) else X.iloc[:0].assign(y=[])
    if SET == 'd3t':
        L = L[~L.run.isin(FULLS)]
    return HO, runs, pd.DataFrame(U), X, L, w_of


def ready(L):
    """enough complete pairs (D3T) / clusters to estimate anything"""
    if SET != 'd3t':
        return L.pair.nunique() >= MINPAIRS
    return int((L.groupby('pair').run.nunique() == 2).sum()) >= MINPAIRS


def not_ready(L, fn):
    pc = int((L.groupby('pair').run.nunique() == 2).sum()) if len(L) else 0
    json.dump(dict(ready=False, set=SET, runs=sorted(L.run.unique()), pairs_complete=pc, min_pairs=MINPAIRS), open(os.path.join(TD, PFX + fn), 'w'), indent=1)
    print('%s: %d runs, %d complete pairs -- need %d' % (SET, L.run.nunique(), pc, MINPAIRS))


def main():
    HO, runs, U, X, L, w_of = build()
    if not ready(L):
        return not_ready(L, 'transfer.json')
    if SET == 'd3t':
        L = L[L.pair.isin(L.groupby('pair').run.nunique().loc[lambda s: s == 2].index)]
    out = dict(ready=True, set=SET, exploratory=True, runs=sorted(L.run.unique()), pending=sorted(set(X.run) - set(L.run)), clusters=int(L.pair.nunique()),
               targets=int(L.target.nunique()), patterns=PATS)
    dm = L[PATS + ['none', 'total']] - L.groupby('target')[PATS + ['none', 'total']].transform('mean')
    out['within_target_sd'] = dm.std().round(3).to_dict()
    out['within_target_corr_with_total'] = dm.corr()['total'].round(2).to_dict()
    res = {}
    for sub, Ls in (('all', L), ('no_leak_target', L[L.target != LEAK])):
        r_ = {}
        for nm, wt in (('macro', None), ('event_weighted', Ls.target.map(w_of).to_numpy(float))):
            a = fit(Ls, wt, cols=PATS + ['none'])
            b = fit(Ls, wt, cols=PATS + ['total'])
            b['p_bh'] = bh(b['p'][:6]) + [None]
            r_[nm] = dict(A=a, B=b)
        rho = {}
        for t in sorted(Ls.target.unique()):
            bt = fit(Ls[Ls.target != t], cols=PATS + ['total'])['beta']
            g = Ls[Ls.target == t]
            pr = sum((bt[i] or 0) * g[c].to_numpy() for i, c in enumerate(PATS + ['total']))
            pt = sum((bt[i] or 0) * g[c].to_numpy() for i, c in enumerate(PATS))
            rho[t] = (float(stats.spearmanr(pr, g.y).correlation) if np.std(pr) > 0 and g.y.std() > 0 else None,
                      float(stats.spearmanr(pt, g.y - (bt[6] or 0) * g.total).correlation) if np.std(pt) > 0 else None)
        rv = np.array([v[0] for v in rho.values() if v[0] is not None])
        rp = np.array([v[1] for v in rho.values() if v[1] is not None])
        rng = np.random.default_rng(0)
        ci = lambda a_: [float(np.percentile([np.median(rng.choice(a_, len(a_))) for _ in range(2000)], q)) for q in (2.5, 97.5)]
        r_['loto'] = dict(full_model=dict(median=float(np.median(rv)), ci=ci(rv)), shared_part_only=dict(median=float(np.median(rp)), ci=ci(rp)))
        res[sub] = r_
    out.update(res)
    json.dump(out, open(os.path.join(TD, PFX + 'transfer.json'), 'w'), indent=1)
    print('runs %d (pending %s), clusters %d, targets %d' % (len(out['runs']), out['pending'], out['clusters'], out['targets']))
    print('within-target sd (1k windows)', out['within_target_sd'])
    print('within-target corr with total', out['within_target_corr_with_total'])
    for sub in ('all', 'no_leak_target'):
        print('==', sub)
        for nm in ('macro', 'event_weighted'):
            A, B = res[sub][nm]['A'], res[sub][nm]['B']
            print(' ', nm, ' A: beta_none %+.4f [%+.4f, %+.4f]' % (A['beta'][6], A['ci_lo'][6], A['ci_hi'][6]))
            for i, p in enumerate(PATS):
                f = lambda m, j: ('%+.4f [%+.4f, %+.4f]' % (m['beta'][j], m['ci_lo'][j], m['ci_hi'][j])) if m['beta'][j] is not None else 'n/a'
                print('    %-6s A beta %s | B gamma %s p_BH %.3g' % (p, f(A, i), f(B, i), B['p_bh'][i]))
        print('  LOTO', res[sub]['loto'])


if __name__ == '__main__':
    main()
