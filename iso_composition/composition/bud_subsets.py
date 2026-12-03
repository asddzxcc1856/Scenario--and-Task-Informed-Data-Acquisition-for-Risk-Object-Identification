"""Fixed-budget composition-coverage experiment (experiment D, user 2026-11-02): with the SAME number of added training events, does
choosing events that fill missing condition pairs generalise better than choosing them at random?

F463 has 330 risk events, so "250 base + 80" would leave a pool of exactly 80 and both arms would pick the same events.  Instead:
  base     170 risk events drawn at random from F463's training events (random.Random(11)), shared by every run
  pool     the other 160 risk events
  Random   base + 80 pool events at random                                  (seeds 0, 1 = two draws)
  Targeted base + 80 pool events, greedy: each step takes the event with the largest gain = |P_missing \ covered  &  P(e)|,
           P_missing = condition pairs (t = 2, every ISO dimension) that occur in the pool but not in the base, P(e) = the pairs of
           the event's records; covered is updated after every pick; ties broken at random (seeds 0, 1); once no event adds a
           missing pair, the rest is filled at random
  Base     base alone (170 risk events), the reference "no added data" run
Every run also has all 133 non-interactive F463 events (no risk object), so the non-interactive share stays as in F463.
Selection uses only training-split information (no test labels); how many test pairs each arm happens to fill is reported.
Reported per run (the pasted plan's controls): events, videos, records, single-value coverage and effective number, pair coverage,
missing pairs filled, core compositions and their effective number, per-value event counts (to check the value distribution did not
shift).

    python bud_subsets.py  ->  /media/hcis-s25/data/wang/RiskBench/subset_probe_mcr/DIV_B<arm>/train (symlinks) + out/div_exp/budget.json
"""
import json
import math
import os
import random
from collections import Counter, defaultdict

import pandas as pd

from diversity import CORE, OUT, comp, load, tuples
from div_subsets import N463, R, RBC, eff

N_BASE, BUDGET, SEEDS = 170, 80, (0, 1)


def main():
    d = load('rb__r2x_tyF463last_gt')
    dims = sorted({k for v in d.v for k in v})
    tr, te = d[d.split == 'train'], d[d.split == 'test']
    ev_var, ev_pairs, ev_vals, ev_comp, ev_rec = defaultdict(set), defaultdict(set), defaultdict(set), defaultdict(set), Counter()
    for v, e, k in zip(tr.v, tr.event, tr.variant):
        ev_var[e].add(k)
        ev_pairs[e].update(tuples(v, dims, 2))
        ev_vals[e].update(tuples(v, dims, 1))
        ev_comp[e].add(comp(v, CORE))
        ev_rec[e] += 1
    risk = sorted(ev_var)
    base = sorted(random.Random(11).sample(risk, N_BASE))
    pool = sorted(set(risk) - set(base))
    pb = set().union(*(ev_pairs[e] for e in base))
    missing = set().union(*(ev_pairs[e] for e in pool)) - pb
    test_pairs = {t for v in te.v for t in tuples(v, dims, 2)}
    test_missing = test_pairs - pb
    # non-interactive events: N463 variants without any risk-object record (as div_subsets.py), all of them
    bid = dict(pd.read_parquet(RBC, columns=['key', 'basic_id']).values)
    ni_ev = defaultdict(set)
    for k in sorted(os.listdir(N463)):
        e = bid.get(k, k)
        if e not in ev_var:
            ni_ev[e].add(k)
    ni = sorted(ni_ev)
    print('risk events %d: base %d, pool %d | pairs in base %d, missing pairs in pool %d (of them in test %d) | test pairs missing from base %d | NI events %d'
          % (len(risk), len(base), len(pool), len(pb), len(missing), len(missing & test_pairs), len(test_missing), len(ni)))

    def targeted(seed):
        rng, chosen, cov, left = random.Random(seed), [], set(), list(pool)
        while len(chosen) < BUDGET:
            gain = [(len((ev_pairs[e] & missing) - cov), rng.random(), e) for e in left]
            g, _, e = max(gain)
            if g == 0:
                chosen += rng.sample(left, BUDGET - len(chosen))
                break
            chosen.append(e)
            left.remove(e)
            cov |= ev_pairs[e] & missing
        return sorted(chosen)

    arms = [('Bbase', 'Base', None, [])]
    for s in SEEDS:
        arms.append(('Brand_s%d' % s, 'Random', s, sorted(random.Random(100 + s).sample(pool, BUDGET))))
    for s in SEEDS:
        arms.append(('Btgt_s%d' % s, 'Targeted', s, targeted(s)))
    out = []
    for name, arm, s, add in arms:
        evs = base + add
        keys = sorted({k for e in evs for k in ev_var[e]} | {k for e in ni for k in ni_ev[e]})
        dst = os.path.join(R, 'DIV_' + name, 'train')
        os.makedirs(dst, exist_ok=True)
        for k in keys:
            p = os.path.join(dst, k)
            if not os.path.lexists(p):
                os.symlink(os.path.realpath(os.path.join(N463, k)), p)
        c1, c2, cc = Counter(), Counter(), Counter()
        for e in evs:
            c1.update(ev_vals[e])
            c2.update(ev_pairs[e])
            cc.update(ev_comp[e])
        pairs = set(c2)
        r = dict(name=name, arm=arm, seed=s, base_events=len(base), added_events=len(add), risk_events=len(evs), ni_events=len(ni),
                 variants=len(keys), risk_variants=len({k for e in evs for k in ev_var[e]}), records=sum(ev_rec[e] for e in evs),
                 d1=dict(n=len(c1), eff=eff(c1)), d2=dict(n=len(c2), eff=eff(c2)), dc=dict(n=len(cc), eff=eff(cc)),
                 missing_filled=len(pairs & missing), missing_total=len(missing),
                 test_pairs_covered=len(pairs & test_pairs), test_pairs=len(test_pairs),
                 test_missing_filled=len(pairs & test_missing), test_missing_total=len(test_missing),
                 overlap_with=None, values={' = '.join(t[0]) if isinstance(t[0], tuple) else str(t): n for t, n in sorted(c1.items(), key=str)},
                 added=add)
        out.append(r)
        print('%-10s %-8s +%2d ev | videos %4d (risk %4d) records %4d | t1 %d (eff %.1f) | t2 %d | missing pairs filled %3d/%d | '
              'test-missing filled %3d/%d | core comps %d (eff %.1f)'
              % (name, arm, len(add), len(keys), r['risk_variants'], r['records'], len(c1), eff(c1), len(c2), r['missing_filled'],
                 len(missing), r['test_missing_filled'], len(test_missing), len(cc), eff(cc)))
    # how different are the added sets?  shared added events between arms
    for a in out:
        a['overlap_with'] = {b['name']: len(set(a['added']) & set(b['added'])) for b in out if b['name'] != a['name'] and b['added']}
    for a in out[1:]:
        print(a['name'], 'shared added events', a['overlap_with'])
    os.makedirs(os.path.join(OUT, 'div_exp'), exist_ok=True)
    json.dump(dict(n_base=N_BASE, budget=BUDGET, base=base, pool=pool, ni=ni, missing=len(missing), test_missing=len(test_missing), runs=out),
              open(os.path.join(OUT, 'div_exp', 'budget.json'), 'w'), ensure_ascii=False, indent=1, default=str)


if __name__ == '__main__':
    main()
