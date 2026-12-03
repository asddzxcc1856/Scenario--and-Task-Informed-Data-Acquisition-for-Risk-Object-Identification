"""Coverage vs data-volume experiment (user 11-26: "whole dataset fine-tuning vs different coverage levels vs random selection";
"every method's data volume must be fixed so a new seed never changes it"; "test data must not be peeked: 28 compositions are test,
the 64 compositions are all the training data"; "8 vs 16 vs 32 vs 64").
Universe   train split of the 64 D3 scope compositions (19,387 risk windows, single-composition clips); test = the fixed D3 test root
           BPT_test, primary = the 28 held-out compositions (never trained, never used for selection or checkpoints).
Arms (v2, user 11-26 'pairwise or single coverage-based vs random vs full-64')
           SC<N> / PC<N> / RC<N>, N = 8 / 16 / 32: compositions picked by greedy single-value coverage / greedy value-pair coverage /
                                 at random (nested over N per seed); C64 = all 64.  Each: EXACTLY B risk windows (water-filling: equal share per composition, capped at what it
                                 has, the rest spread over the others); sets nested per seed (C8 in C16 in C32 in C64 = all)
           R                     EXACTLY B risk windows drawn at random from the whole 64-composition pool (clips in a seeded order;
                                 the natural, imbalanced composition mix)
           FULL                  all 19,387 risk windows (+ all non-interactive windows); the same data for every seed
           B = 1,600 risk windows + NI = exactly 2,928 (1.83 x, the Random32 ratio) for every non-FULL arm and seed.
Seeds      0, 1, 2: change which compositions / windows, never how many.  C8 needs >= B windows in its 8 compositions: the seed's
           permutation is redrawn until its first 8 can hold B (documented bias toward data-rich compositions at N = 8).
Clips      the last clip taken in a composition is cut to the remaining n windows, contiguous and centred on its risk interval.
    python cc_split.py -> out/cc/split.json
B = 3,200 (user 11-27 "try 3,200 windows"): python cc_split.py 3200 -> out/cc_b3200/split.json, same seeds / rules, arm keys prefixed
'B3200_' (FULL not repeated: it does not depend on B); NI = round(1.83 x 3,200)."""
import json
import os
import random
import sys

import numpy as np
import pandas as pd

import d3_transfer as DT
import d3t_analyze as A
from bpt_space import where_map
from div_subsets import R as ROOT

B = int(sys.argv[1]) if len(sys.argv) > 1 else 1600
TAG = '' if B == 1600 else 'B%d_' % B
NI_RATIO, SEEDS, LEVELS = 10974 / 6000, (0, 1, 2), (8, 16, 32, 64)


def waterfill(avail, comps, budget):
    alloc, left, act = {c: 0 for c in comps}, budget, [c for c in comps]
    while left > 0 and act:
        share = max(1, left // len(act))
        for c in list(act):
            take = min(share, avail[c] - alloc[c], left)
            alloc[c] += take
            left -= take
            if alloc[c] >= avail[c]:
                act.remove(c)
            if left == 0:
                break
    assert left == 0, 'infeasible'
    return alloc


def greedy(scope, meth, rng):
    """full greedy order of the 64 compositions: each step takes the composition adding the most new single values (SC: type,
    behaviour, junction) or new value pairs (PC: type x behaviour, type x junction, behaviour x junction); ties by a seeded random
    order (so after full coverage the order is random)"""
    unit = (lambda c: {(d, c.split('|')[d]) for d in range(3)}) if meth == 'SC' else \
        (lambda c: {(i, j, c.split('|')[i], c.split('|')[j]) for i, j in ((0, 1), (0, 2), (1, 2))})
    tie = scope[:]
    rng.shuffle(tie)
    rank = {c: i for i, c in enumerate(tie)}
    cov, out = set(), []
    while len(out) < len(scope):
        c = min((c for c in scope if c not in out), key=lambda c: (-len(unit(c) - cov), rank[c]))
        out.append(c)
        cov |= unit(c)
    return out


def main():
    cfg = json.load(open(os.path.join(DT.D3, 'sampling_config.json')))
    scope = sorted(cfg['scope'])
    HO = sorted(pd.read_csv(os.path.join(A.TD, 'targets.csv')).target)
    assert not set(scope) & set(HO)
    rec = pd.read_parquet(os.path.join(A.OUT, 'bpt', 'records.parquet'))
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    w = where_map()
    tr = rec[rec.cs_split == 'train']
    vc = tr.groupby('variant').c.agg(frozenset)
    clips = {v: next(iter(c)) for v, c in vc.items() if len(c) == 1 and next(iter(c)) in scope}
    win = {v: len(os.listdir(os.path.join(w[v], 'rgb_front'))) - 2 for v in clips}
    mid = rec.groupby('variant').apply(lambda q: ((q.risk_s.min() + q.risk_e.max()) / 2 - 1) / 5)
    avail = pd.Series(win).groupby(pd.Series(clips)).sum().to_dict()
    # no training clip may come from a held-out composition or from the test split
    assert all(clips[v] in scope for v in clips) and set(clips) <= set(tr.variant)
    test_vars = set(rec[rec.cs_split == 'test'].variant)
    assert not set(clips) & test_vars

    def cut(v, n):
        return [v, int(n), int(min(max(round(mid[v]) - 2 - n // 2, 0), win[v] - n))]

    def take_comp(c, n, seed):
        vs = sorted(v for v in clips if clips[v] == c)
        random.Random(1000 + seed).shuffle(vs)
        out, left = [], n
        for v in vs:
            if left <= 0:
                break
            k = min(win[v], left)
            out.append(cut(v, k))
            left -= k
        return out

    arms = {}
    for s in SEEDS:
        rng = random.Random(s)
        while True:
            perm = scope[:]
            rng.shuffle(perm)
            if sum(avail[c] for c in perm[:8]) >= B:
                break
        # user 11-26 "pairwise or single coverage-based vs random vs full-64": at N = 8 / 16 / 32 three ways to pick the N
        # compositions, each nested over N within a seed; N = 64 is all compositions for every method (one arm C64)
        orders = {'RC': perm}
        for meth in ('SC', 'PC'):
            for attempt in range(5000):
                orders[meth] = greedy(scope, meth, random.Random(100 * s + attempt + (0 if meth == 'SC' else 50000)))
                if sum(avail[c] for c in orders[meth][:8]) >= B:
                    break
            else:
                raise RuntimeError('no feasible %s order' % meth)
        for N in LEVELS:
            for meth, order in orders.items():
                if N == 64 and meth != 'RC':
                    continue
                comps = sorted(order[:N])
                al = waterfill(avail, comps, B)
                key = TAG + (('C64_s%d' % s) if N == 64 else '%s%d_s%d' % (meth, N, s))
                arms[key] = dict(arm='C64' if N == 64 else '%s%d' % (meth, N), method='ALL' if N == 64 else meth, N=N, seed=s,
                                 compositions=comps, alloc=al, clips=[x for c in comps for x in take_comp(c, al[c], s)])
        vs = sorted(clips)
        random.Random(2000 + s).shuffle(vs)
        out, left, per = [], B, {}
        for v in vs:
            if left <= 0:
                break
            k = min(win[v], left)
            out.append(cut(v, k))
            per[clips[v]] = per.get(clips[v], 0) + k
            left -= k
        arms[TAG + 'RW_s%d' % s] = dict(arm='RW', method='RW', N=None, seed=s, compositions=sorted(per), alloc=per, clips=out)
    if not TAG:
        arms['FULL'] = dict(arm='FULL', method='FULL', N=64, seed=None, compositions=scope, alloc={c: int(avail[c]) for c in scope},
                            clips=[[v, win[v], 0] for v in sorted(clips)])
    for k, a in arms.items():
        a['risk_windows'] = int(sum(n for _, n, _ in a['clips']))
        assert k == 'FULL' or a['risk_windows'] == B, (k, a['risk_windows'])
        a['n_comps'] = len([c for c, n in a['alloc'].items() if n > 0])
        sv = [{c.split('|')[d] for c in a['compositions'] if a['alloc'].get(c, 0) > 0} for d in range(3)]
        hv = [{c.split('|')[d] for c in HO} for d in range(3)]
        a['held_out_values_seen'] = [len(hv[d] & sv[d]) for d in range(3)]
        used = [c for c in a['compositions'] if a['alloc'].get(c, 0) > 0]
        a['single_cov'] = len({(d, c.split('|')[d]) for c in used for d in range(3)}) / len({(d, c.split('|')[d]) for c in scope for d in range(3)})
        pr = lambda cs: {(i, j, c.split('|')[i], c.split('|')[j]) for c in cs for i, j in ((0, 1), (0, 2), (1, 2))}
        a['pair_cov'] = len(pr(used)) / len(pr(scope))
    ni = sorted(k for k in os.listdir(os.path.join(ROOT, 'BPT_A_full', 'train'))
                if k not in set(rec.variant))
    random.Random(2).shuffle(ni)
    out = dict(B=B, tag=TAG, ni_windows=int(round(NI_RATIO * B)), seeds=list(SEEDS), levels=list(LEVELS), scope=scope, held_out=HO,
               pool_windows=int(sum(avail.values())), avail={c: int(avail[c]) for c in scope}, ni_order=ni, arms=arms)
    od = os.path.join(A.OUT, 'cc' if not TAG else 'cc_b%d' % B)
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, 'split.json'), 'w'), ensure_ascii=False, indent=1)
    for k, a in arms.items():
        print(k.ljust(9), 'comps %2d  risk windows %5d  single cov %.2f  pair cov %.2f  held-out values seen %s  clips %d' % (a['n_comps'], a['risk_windows'], a['single_cov'], a['pair_cov'], a['held_out_values_seen'], len(a['clips'])))


if __name__ == '__main__':
    main()
