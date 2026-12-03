"""Composition-sampling experiment, step 2: the experiment matrix (user 2026-11-10 pasted plan, sections 4-6, 8).

Reads out/cs/space.json + records.parquet (cs_space.py).  Training pool = the TRAINING variants (event x weather preset) whose risk
objects all have a composition in K; a variant enters a run iff every composition of its risk objects is selected (variants that mix
a selected and an unselected composition are left out, so no OOD composition is ever trained on).  Every run also gets all official
non-interactive training events (no risk object; same for every run).  Test = every variant of the test events (one fixed set, all K
compositions); ID / OOD per run = whether the test composition was selected for that run.

Strategies
  A  Full       C_train = K (one run; no OOD)
  B  Pairwise   greedy set cover of every value pair (two different dimensions) that occurs among the K compositions, then reverse
                deletion of redundant compositions; seeds 0-2 break ties (three different covering sets)
  C  Random     N in {16, 32, ..., < K} compositions (user 11-10: from 16) drawn uniformly, seeds 0-4; plus N = |B| (size-matched to Pairwise) seeds 0-4,
                the fair comparison for RQ2.  N = K is A.
Per run: compositions, events, variants (risk + non-interactive), records, estimated training hours (fit on the Exp C / D runs:
h = 1.8 + 0.0133 x variants, both stages), value / pair / triple coverage (against the pairs in K and the legal pairs of
cs_space.py), the pair frequency table F_pq(a, b) as compositions / training events / training records, and for every test
composition its exposure profile: per dimension pair seen or not and its training record count, number of seen pairs (of 15) and
triples (of 20), and the novelty order (smallest k whose k-tuple of the composition is unseen; 7 = composition seen).

    python cs_design.py                 -> out/cs/design.json
    python cs_design.py --materialize   -> also subset_probe_mcr/CS_<run>/train and CS_test/test (symlinks; nothing is trained)
Space (user 11-13): CS_SPACE=bpt -> the Behavior x Spatial x Temporal space of bpt_space.py (5 dimensions): out/bpt/design.json,
subset_probe_mcr/BPT_<run>/train and BPT_test/test; the number of dimensions is read from space.json."""
import argparse
import itertools
import json
import math
import os
import random
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from cs_space import CS as CS6
from diversity import OUT
from diversity import clean
from div_subsets import N463, R, RBC

ROOTS = [R + '/../crtp_rb_full_mcr/train', R + '/../crtp_rb_mcr/test', N463]
B_SEEDS, C_SEEDS = (0, 1, 2), (0, 1, 2, 3, 4)
H0, H1 = 1.8, 0.0133
SPACE = os.environ.get('CS_SPACE', 'cs')                  # 'cs' (6-dim ISO, 11-10) or 'bpt' (Behavior x Spatial x Temporal, 11-13)
CS = CS6 if SPACE == 'cs' else os.path.join(OUT, SPACE)
PRE = 'CS_' if SPACE == 'cs' else SPACE.upper() + '_'
ND = len(json.load(open(os.path.join(CS, 'space.json')))['dims'])
PAIRS = list(itertools.combinations(range(ND), 2))
TRIPLES = list(itertools.combinations(range(ND), 3))


def eff(cnt):
    n = sum(cnt.values())
    return math.exp(-sum(c / n * math.log(c / n) for c in cnt.values() if c)) if n else 0.0


def cover(K, seed):
    """greedy pairwise covering of the pairs occurring among K, then reverse deletion"""
    rng = random.Random(seed)
    P = {c: {(i, c[i], j, c[j]) for i, j in PAIRS} for c in K}
    need = set().union(*P.values())
    left, sel = set(need), []
    while left:
        best = max(len(P[c] & left) for c in K if c not in sel)
        c = rng.choice([c for c in K if c not in sel and len(P[c] & left) == best])
        sel.append(c)
        left -= P[c]
    for c in sorted(sel, key=lambda c: rng.random()):
        rest = [x for x in sel if x != c]
        if set().union(*(P[x] for x in rest)) >= need:
            sel = rest
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--materialize', action='store_true')
    a = ap.parse_args()
    S = json.load(open(os.path.join(CS, 'space.json')))
    d = pd.read_parquet(os.path.join(CS, 'records.parquet'))
    d['c'] = d.comp.str.split('|').apply(tuple)
    K = sorted(tuple(c['c']) for c in S['comps'] if c['in_K'])
    Ks = set(K)
    tr, te = d[d.cs_split == 'train'], d[d.cs_split == 'test']
    var_c = tr.groupby('variant').c.agg(set).to_dict()
    var_ev = dict(zip(tr.variant, tr.event))
    excl = {k for k, cs in var_c.items() if not cs <= Ks}
    # non-interactive training events: official training variants without any risk-object record (unknown-class events excluded too)
    bid = dict(pd.read_parquet(RBC, columns=['key', 'basic_id']).values)
    allrec = set(pd.read_csv(os.path.join(CS, '..', 'cap', S['it'], 'records.csv'), usecols=['variant']).variant)
    ni = sorted(k for k in os.listdir(N463) if k not in allrec)
    test_var = sorted(set(te.variant))
    where = {}
    for r in ROOTS:
        for k in os.listdir(r):
            where.setdefault(k, os.path.realpath(os.path.join(r, k)))
    miss = [k for k in list(var_c) + ni + test_var if k not in where]
    print('training variants %d (excluded, a composition outside K: %d) | non-interactive %d (%d events) | test variants %d | unresolved %d'
          % (len(var_c), len(excl), len(ni), len({bid.get(k, k) for k in ni}), len(test_var), len(miss)))
    legal = {(p[0][0], p[0][1], p[1][0], p[1][1]) for p in S['legal_pairs']}
    kpairs = {(i, c[i], j, c[j]) for c in K for i, j in PAIRS}
    ktrip = {tuple(x for i in t for x in (i, c[i])) for c in K for t in TRIPLES}
    test_comps = sorted(set(te.c) & Ks)

    UNI = S.get('uniform')                 # bpt (user 11-13): per-composition ordered variant lists, equal total budget for every run
    WIN = S.get('windows')                 # training windows of each listed variant
    CAT = S.get('category')                # RiskBench scenario type of each composition
    BUDGET = [S.get('w_budget')]
    TOL = 0.07                             # user 11-13 (control 3): category shares of every run within +- TOL of the pool's

    def pick(sel, seed=None):
        """equal total budget: BUDGET[0] training windows split evenly over the selected compositions; each takes the prefix of its
        round-robin list, in order, adding a variant whenever it brings the composition's window count closer to BUDGET[0] / N
        (variants are 3-56 windows long, so a pure prefix can over- or undershoot; walking the whole list keeps the event order
        preference and gets within about half a short variant of the target)"""
        tgt = BUDGET[0] / len(sel)
        out = []
        for c in sorted('|'.join(c) for c in sel):
            acc = 0
            for v, w in zip(UNI[c], WIN[c]):
                if abs(acc + w - tgt) < abs(acc - tgt):
                    out.append(v); acc += w
            PICKDEV.append(acc / tgt - 1)
        return sorted(out)

    PICKDEV = []                           # per composition: (windows taken / target) - 1
    pool_share = Counter(CAT['|'.join(c)] for c in K) if UNI else None

    def cat_ok(sel):
        n = len(sel)
        sh = Counter(CAT['|'.join(c)] for c in sel)
        return all(abs(sh[k] / n - pool_share[k] / len(K)) <= TOL for k in pool_share)

    def run(name, strat, sel, seed=None):
        sel = set(sel)
        vs = pick(sel, seed) if UNI else sorted(k for k, cs in var_c.items() if k not in excl and cs <= sel)
        r = tr[tr.variant.isin(vs)]
        f_comp, f_ev, f_rec = Counter(), defaultdict(set), Counter()
        for c, e in zip(r.c, r.event):
            for i, j in PAIRS:
                k = (i, c[i], j, c[j])
                f_ev[k].add(e)
                f_rec[k] += 1
        for c in sel:
            for i, j in PAIRS:
                f_comp[(i, c[i], j, c[j])] += 1
        seen1 = {(i, c[i]) for c in sel for i in range(ND)}
        seen2 = set(f_comp)
        seen3 = {tuple(x for i in t for x in (i, c[i])) for c in sel for t in TRIPLES}
        expo = []
        for c in test_comps:
            p = [(i, c[i], j, c[j]) for i, j in PAIRS]
            t3 = [tuple(x for i in t for x in (i, c[i])) for t in TRIPLES]
            nu = 1 if any((i, c[i]) not in seen1 for i in range(ND)) else 2 if any(k not in seen2 for k in p) else \
                3 if any(k not in seen3 for k in t3) else 7 if c in sel else 4      # 4 = every triple seen, composition not (4- and 5-tuples not split)
            expo.append(dict(c='|'.join(c), id=c in sel, seen=[int(k in seen2) for k in p], rec=[f_rec[k] for k in p],
                             n_pairs=sum(k in seen2 for k in p), n_triples=sum(k in seen3 for k in t3), nu=nu))
        nv = len(vs) + len(ni)
        extra = {}
        if UNI:
            wv = dict(v for c in sel for v in zip(UNI['|'.join(c)], WIN['|'.join(c)]))
            extra = dict(windows=int(sum(wv[v] for v in vs)), cat_share={k: v / len(sel) for k, v in Counter(CAT['|'.join(c)] for c in sel).items()})
        return dict(name=name, strategy=strat, seed=seed, N=len(sel), comps=sorted('|'.join(c) for c in sel), **extra,
                    events=int(r.event.nunique()), variants=len(vs), variants_total=nv, records=len(r), hours=round(H0 + H1 * nv, 1),
                    eff_comps=eff(Counter(r.c)), cov1=len(seen1) / len({(i, c[i]) for c in K for i in range(ND)}),
                    cov2_K=len(seen2 & kpairs) / len(kpairs), cov2_legal=len(seen2 & legal) / len(legal), cov3_K=len(seen3 & ktrip) / len(ktrip),
                    n_id=sum(e['id'] for e in expo), n_ood=sum(not e['id'] for e in expo),
                    freq={'%d|%s|%d|%s' % k: [f_comp[k], len(f_ev[k]), f_rec[k]] for k in f_comp}, exposure=expo)
    if UNI:
        # user 11-13 (controls): one common pool K; equal windows; category mix of every run within +- TOL of the pool (Pairwise: the
        # first 3 cover seeds that satisfy it; Random: the first seeded draws that do); random sizes from N_MIN (lower pair coverage)
        covers, cs_ = {}, 0
        while len(covers) < len(B_SEEDS):
            c = cover(K, cs_)
            if cat_ok(c) and all(set(c) != set(x) for x in covers.values()):
                covers[len(covers)] = c
                print('Pairwise %d = cover seed %d (N %d)' % (len(covers) - 1, cs_, len(c)))
            cs_ += 1
        print('pool %d compositions, categories %s | budget %d windows per run' % (len(K), dict(pool_share), BUDGET[0]))
    else:
        covers = {s: cover(K, s) for s in B_SEEDS}
    runs = [run('A_full', 'A', K)]
    for s in B_SEEDS:
        runs.append(run('B_pair_s%d' % s, 'B', covers[s], s))
    nb = runs[1]['N']
    sizes = [2 ** i for i in range(4, 20) if 2 ** i < len(K)]           # user 11-10: from N = 16 (N <= 8 has 1-94 training records)
    if UNI:
        n0 = S['n_min']
        sizes = sorted({n0, round((n0 + nb) / 2), round((nb + len(K)) / 2)} - {nb, len(K)})
    for n in sizes + ([nb] if nb not in sizes else []):
        for s in C_SEEDS:
            g = random.Random(1000 * n + s)
            sel = g.sample(K, n)
            if UNI:
                tries = 1
                while not cat_ok(sel):
                    sel = g.sample(K, n); tries += 1
            elif SPACE != 'cs' and n == nb:
                # 11-13 (bpt, superseded): records matched to B
                lo, hi = 0.9 * min(r['records'] for r in runs[1:4]), 1.1 * max(r['records'] for r in runs[1:4])
                for tries in range(1, 20001):
                    sel = g.sample(K, n)
                    vs = [k for k, cs in var_c.items() if k not in excl and cs <= set(sel)]
                    if lo <= int(tr.variant.isin(vs).sum()) <= hi:
                        break
            runs.append(run('C_rand_N%d_s%d' % (n, s), 'C' if n in sizes else 'C@B', sel, s))
    # user 11-13 (control 2): training-seed replicates (same data, train seeds 1, 2) of one Pairwise and one size-matched Random run
    if UNI:
        dv = np.abs(PICKDEV)
        print('per-composition windows vs target: median |dev| %.1f %%, 90th pct %.1f %%, max %.1f %%' % (100 * np.median(dv), 100 * np.percentile(dv, 90), 100 * dv.max()))
    reps = [dict(name='%s_t%d' % (b, t), base=b, train_seed=t) for b in ('B_pair_s0', 'C_rand_N%d_s0' % nb) for t in (1, 2)] if UNI else []
    for r in runs:
        print('%-16s N %3d | events %3d variants %4d+%d records %4d windows %s | cov pairs(K) %.2f triples %.2f | test comps ID %3d OOD %3d %s'
              % (r['name'], r['N'], r['events'], r['variants'], len(ni), r['records'], r.get('windows', '-'), r['cov2_K'], r['cov3_K'], r['n_id'], r['n_ood'],
                 ' '.join('%s %.2f' % (k[:3], v) for k, v in sorted(r.get('cat_share', {}).items()))))
    tot = sum(r['hours'] for r in runs)
    print('%d runs, %.0f GPU-hours (~%.1f days on 2 GPUs)' % (len(runs), tot, tot / 48))
    out = dict(space=SPACE, budget=BUDGET[0], K=len(K), K_legal=S['K_legal'], dims=S['dims'], values=S['values'], pairs=PAIRS, legal_pairs=sorted('%d|%s|%d|%s' % k for k in legal),
               kpairs=sorted('%d|%s|%d|%s' % k for k in kpairs), test_comps=['|'.join(c) for c in test_comps],
               test_events={'|'.join(c): int(n) for c, n in te[te.c.isin(Ks)].groupby('c').event.nunique().items()},
               train_events={'|'.join(c): int(n) for c, n in tr[tr.c.isin(Ks)].groupby('c').event.nunique().items()},
               ni_variants=len(ni), test_variants=len(test_var), excluded_variants=len(excl), hours=tot, runs=runs, replicates=reps,
               pool_category={k: v for k, v in (pool_share or {}).items()})
    json.dump(clean(out), open(os.path.join(CS, 'design.json'), 'w'), ensure_ascii=False)
    if a.materialize:
        assert not miss, miss[:5]
        for r in runs:
            dst = os.path.join(R, PRE + r['name'], 'train')
            os.makedirs(dst, exist_ok=True)
            keys = (pick([tuple(c.split('|')) for c in r['comps']], r['seed']) if UNI else
                    [k for k, cs in var_c.items() if k not in excl and cs <= {tuple(c.split('|')) for c in r['comps']}]) + ni
            for k in keys:
                if not os.path.lexists(os.path.join(dst, k)):
                    os.symlink(where[k], os.path.join(dst, k))
        dst = os.path.join(R, PRE + 'test', 'test')
        os.makedirs(dst, exist_ok=True)
        for k in test_var:
            if not os.path.lexists(os.path.join(dst, k)):
                os.symlink(where[k], os.path.join(dst, k))
        print('materialized %d training sets + %stest under %s' % (len(runs), PRE, R))


if __name__ == '__main__':
    main()
