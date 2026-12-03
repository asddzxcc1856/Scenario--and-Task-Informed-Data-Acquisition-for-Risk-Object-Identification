"""Controlled composition-diversity experiment (user 2026-11-01, approved: 80 risk events, K = 10 / 20 / 40 / 80 core compositions,
2 seeds; these runs go before the not-yet-started baseline jobs).

Fixed training amount, only the number of distinct core compositions changes.  Controls:
  - pool = RiskBench training events (N463) with exactly one core composition whose values lie in a value universe V that a
    10-composition subset can still cover (7 risk-object types, 4 ego lateral actions, 4 junction types; all directions / risk
    lateral actions).  Every subset covers EVERY value of V that occurs in the pool -> factor-value (t = 1) coverage is identical.
  - 80 risk events per subset, spread as evenly as possible over its K compositions (capped by what the pool has).
  - the same 32 non-interactive events (no risk object, ~ the N463 share) in every subset.
  - same recipe as F463 (official two-stage CRTP), same val and test sets, last checkpoint evaluated.
Every subset's diversity is reported at the three levels the study separates: factor values (t = 1), value pairs (t = 2) and
core compositions -- count and effective number exp(H), event-weighted.  Pairwise diversity rises with K in this design; that
confound is reported, not removed.

    python div_subsets.py            -> /media/hcis-s25/data/wang/RiskBench/subset_probe_mcr/DIV_K<K>_s<seed>/train (symlinks)
                                        + out/div_exp/subsets.json
"""
import json
import math
import os
import random
from collections import Counter, defaultdict

import pandas as pd

from diversity import CORE, OUT, comp, load, tuples

R = '/media/hcis-s25/data/wang/RiskBench/subset_probe_mcr'
N463 = R + '/N463/train'
RBC = ('/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis'
       '/eval_framework/cache/rb_variants.parquet')
V = [{'Construction equipment', 'Passenger car', 'Adult', '—', 'Motorcycle', 'Bicyclist', 'Truck'}, None, None,
     {'Left', 'Right', 'Following lane', 'Other'}, {'—', 'T-junction', 'Crossroad', 'Y-junction'}]
KS, SEEDS, BUDGET, N_NI = (10, 20, 40, 80), (0, 1), 80, 32


def eff(counter):
    n = sum(counter.values())
    return math.exp(-sum(c / n * math.log(c / n) for c in counter.values())) if n else 0.0


def pick(K, seed, by_comp, need):
    """K compositions covering every value in `need`, with >= BUDGET events in total; randomised greedy, many tries"""
    rng = random.Random(1000 * K + seed)
    comps = list(by_comp)
    for _ in range(20000):
        chosen, cov = [], set()
        # greedy cover first: favour compositions that add uncovered values, ties broken at random, weighted by size when K is small
        while need - cov and len(chosen) < K:
            gain = [(len({(i, x) for i, x in enumerate(c)} & need - cov), rng.random(), c) for c in comps if c not in chosen]
            best = max(g[0] for g in gain)
            cand = [g for g in gain if g[0] == best]
            if K <= 20:
                cand.sort(key=lambda g: -len(by_comp[g[2]]) * (0.5 + g[1]))
                c = cand[0][2]
            else:
                c = rng.choice(cand)[2]
            chosen.append(c)
            cov |= {(i, x) for i, x in enumerate(c)}
        if need - cov:
            continue
        rest = [c for c in comps if c not in chosen]
        rng.shuffle(rest)
        if K <= 20:
            rest.sort(key=lambda c: -len(by_comp[c]) * (0.5 + rng.random()))
        chosen += rest[:K - len(chosen)]
        if len(chosen) == K and sum(len(by_comp[c]) for c in chosen) >= BUDGET:
            return chosen
    raise SystemExit('no feasible subset for K=%d seed=%d' % (K, seed))


def allocate(chosen, by_comp, rng):
    """BUDGET events spread as evenly as possible (water-filling), events drawn at random inside each composition"""
    cap = {c: len(by_comp[c]) for c in chosen}
    take = {c: 0 for c in chosen}
    left = BUDGET
    while left:
        open_ = [c for c in chosen if take[c] < cap[c]]
        open_.sort(key=lambda c: (take[c], rng.random()))
        take[open_[0]] += 1
        left -= 1
    ev = []
    for c in chosen:
        ev += rng.sample(sorted(by_comp[c]), take[c])
    return ev


def main():
    d = load('rb__r2x_tyF463last_gt')
    tr = d[d.split == 'train']
    ev_comp, ev_vals, ev_var = defaultdict(set), defaultdict(list), defaultdict(set)
    for v, e, k in zip(tr.v, tr.event, tr.variant):
        ev_comp[e].add(comp(v, CORE))
        ev_vals[e].append(v)
        ev_var[e].add(k)
    pool = {e: next(iter(s)) for e, s in ev_comp.items()
            if len(s) == 1 and all(V[i] is None or next(iter(s))[i] in V[i] for i in range(5))}
    by_comp = defaultdict(set)
    for e, c in pool.items():
        by_comp[c].add(e)
    need = {(i, x) for c in by_comp for i, x in enumerate(c)}
    # non-interactive events: N463 variants without any risk-object record
    bid = dict(pd.read_parquet(RBC, columns=['key', 'basic_id']).values)
    n463 = sorted(os.listdir(N463))
    risk_var = set(tr.variant)
    ni_ev = defaultdict(set)
    for k in n463:
        e = bid.get(k, k)
        if e not in ev_var:
            ni_ev[e].add(k)
    ni = random.Random(7).sample(sorted(ni_ev), N_NI)
    dims = sorted({k for vs in ev_vals.values() for v in vs for k in v})
    vals = {e: {t for v in ev_vals[e] for t in tuples(v, dims, 1)} for e in pool}
    # factor-value control over ALL dimensions, not only the core five: U = the single values of a first K = 10 draw; the pool
    # keeps only events whose values lie inside U, and every subset must cover all of U
    U = set().union(*(vals[e] for e in allocate(pick(10, 0, by_comp, need), by_comp, random.Random(0))))
    pool = {e: c for e, c in pool.items() if vals[e] <= U}
    by_comp = defaultdict(set)
    for e, c in pool.items():
        by_comp[c].add(e)
    need = {(i, x) for c in by_comp for i, x in enumerate(c)}
    U = set().union(*(vals[e] for e in pool))
    print('pool after U restriction: %d events, %d compositions, %d single values' % (len(pool), len(by_comp), len(U)))
    out = []
    for K in KS:
        for s in SEEDS:
            for t in range(400):
                rng = random.Random(100 * K + s + 7919 * t)
                chosen = pick(K, s + 10 * t, by_comp, need)
                evs = allocate(chosen, by_comp, rng)
                if set().union(*(vals[e] for e in evs)) == U:
                    break
            else:
                raise SystemExit('K=%d seed=%d: no subset covers all %d values' % (K, s, len(U)))
            name = 'DIV_K%d_s%d' % (K, s)
            dst = os.path.join(R, name, 'train')
            os.makedirs(dst, exist_ok=True)
            keys = sorted({k for e in evs for k in ev_var[e]} | {k for e in ni for k in ni_ev[e]})
            for k in keys:
                p = os.path.join(dst, k)
                if not os.path.lexists(p):
                    os.symlink(os.path.realpath(os.path.join(N463, k)), p)
            # diversity of this subset at three levels (event-weighted: an event counts once per value / pair / composition)
            c1, c2, cc = Counter(), Counter(), Counter()
            for e in evs:
                s1, s2 = set(), set()
                for v in ev_vals[e]:
                    s1.update(tuples(v, dims, 1))
                    s2.update(tuples(v, dims, 2))
                c1.update(s1)
                c2.update(s2)
                cc[pool[e]] += 1
            out.append(dict(name=name, K=K, seed=s, risk_events=len(evs), ni_events=len(ni), variants=len(keys),
                            core_values=len({(i, x) for c in chosen for i, x in enumerate(c)}), core_values_pool=len(need),
                            d1=dict(n=len(c1), eff=eff(c1)), d2=dict(n=len(c2), eff=eff(c2)), dc=dict(n=len(cc), eff=eff(cc)),
                            per_comp=sorted(cc.values(), reverse=True), events=sorted(evs), ni=sorted(ni)))
            print('%-12s K=%-3d events %d+%d variants %4d | t1 %3d (eff %.1f) | t2 %4d (eff %.1f) | comps %3d (eff %.1f) | per comp %s'
                  % (name, K, len(evs), len(ni), len(keys), len(c1), eff(c1), len(c2), eff(c2), len(cc), eff(cc), sorted(cc.values(), reverse=True)[:12]))
    os.makedirs(os.path.join(OUT, 'div_exp'), exist_ok=True)
    json.dump(dict(V=[sorted(x) if x else None for x in V], U=len(U), pool_events=len(pool), pool_comps=len(by_comp), subsets=out),
              open(os.path.join(OUT, 'div_exp', 'subsets.json'), 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
