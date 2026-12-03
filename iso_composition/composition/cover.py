"""Step 3b: complete scenarios that together contain every allowed value pair (constrained pairwise covering array, greedy AETG-style).
A complete scenario assigns every one of the 67 dimensions a value or "none"; it must pass every rule in rules.py in complete mode
('__all__': a missing dimension means none).  Pairs observed in RiskBench / MCR are covered first-class too, so the set also says which
complete scenarios re-create existing data and which are new.
  --runnable   only values CARLA makes with built-in content or custom scripts (no custom map) -> CARLA test set.  Scenery values that the
               map index (map_index.jsonl, 8 shipped towns) knows must also hold together at ONE waypoint: the scenario keeps the set of
               waypoints still matching (bitmask) and a value that would empty it is not allowed; a seed pair that never co-occurs on the
               maps is recorded in cover_runnable_mapless.json (needs a custom map)
Writes out/cover[_runnable].jsonl (one scenario per line: {dim: path}) and prints the size.  Run: CRTP python cover.py [--runnable]"""
import argparse
import json
import os
import random
from collections import defaultdict

import pandas as pd

import needs as NEEDS
import rules as R

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
R.load_ugen(os.path.join(OUT, 'values.csv'))


# categories a failing whole-scenario rule can be repaired through (set, change or clear one of their dimensions)
JCT = ('Junctions', 'Drivable area type', 'Special structures')
REPAIR = {'S3': JCT + ('Lateral action',), 'S8': JCT + ('State or initial state',), 'D16': ('Junctions', 'State or initial state', 'Lane specification'),
          'D18': ('Longitudinal action', 'Collision information', 'Road user type'), 'D14': ('State or initial state',),
          'D25': ('Drivable area type', 'Special structures', 'Lane specification', 'Mixed action'), 'E6': ('Drivable area surface', 'Weather'),
          'D26': ('State or initial state', 'Longitudinal action', 'Lateral action'), 'D27': ('State or initial state', 'Longitudinal action', 'Collision information')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runnable', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rnd = random.Random(a.seed)
    V = pd.read_csv(os.path.join(OUT, 'value_space.csv'))
    V = V[V.ok]
    if a.runnable:
        V = V[V.how.str.startswith(('內建', '自訂腳本'))]
    vals = list(zip(V.dim, V.path))
    idx = {v: i for i, v in enumerate(vals)}
    by_dim = defaultdict(list)
    for i, (d, _) in enumerate(vals):
        by_dim[d].append(i)
    dims = sorted(by_dim)
    wmask, ALLW = {}, 0
    if a.runnable:                                   # bitmask of map-index waypoints carrying each Scenery value
        for n, line in enumerate(open(os.path.join(OUT, 'map_index.jsonl'))):
            for v in json.loads(line)['v']:
                wmask[v] = wmask.get(v, 0) | (1 << n)
            ALLW |= 1 << n
    def any_of(*ks):
        m = 0
        for k in ks:
            m |= wmask.get(k, 0)
        return m

    def de_mask(p):
        """waypoints where a Dynamic-entity value can be acted out (lanes, opposite lane, junction, sidewalk), None = anywhere"""
        t = p.split(' > ')
        if 'Changing lane' in t:
            return wmask.get('need:same3' if 'Double' in t[-1] else 'need:same2', 0)
        if 'Turning' in t:
            return wmask.get('need:junction', 0)
        if t[-1] == 'Oncoming':
            return wmask.get('need:opp', 0)
        if 'Crossing' in t:
            return any_of('need:junction', 'need:sidewalk')
        if t[-1] in ('In the adjacent lane', 'Next to the adjacent lane'):     # right of the ego = same direction (right-hand traffic)
            k = 'need:same2' if t[-1] == 'In the adjacent lane' else 'need:same3'
            return wmask.get(k, 0)
        return None
    mk = {i: (wmask.get(p) if p.startswith('Scenery') else de_mask(p) if a.runnable else None) for i, (d, p) in enumerate(vals)}   # None = no map constraint
    mapless = []

    def mfit(m, v):
        return m if mk[v] is None else m & mk[v]
    bad = set()
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            if vals[i][0] != vals[j][0] and R.violations(dict([vals[i], vals[j]])):
                bad.add((i, j))
    unc = {(i, j) for i in range(len(vals)) for j in range(i + 1, len(vals)) if vals[i][0] != vals[j][0] and (i, j) not in bad}
    total = len(unc)
    print('values %d in %d dimensions; allowed pairs %d (conflicting %d)' % (len(vals), len(dims), total, len(bad)))
    key = lambda i, j: (i, j) if i < j else (j, i)
    out, infeasible = [], []
    while unc:
        # seed: an uncovered pair, then fill the other dimensions greedily (most new pairs; ties -> none)
        i, j = min(unc)
        S = {vals[i][0]: i, vals[j][0]: j}
        msk = mfit(mfit(ALLW, i), j) if a.runnable else 1
        if not msk:
            unc.discard((i, j)); bad.add((i, j)); mapless.append((vals[i], vals[j]))
            continue
        order = [d for d in dims if d not in S]
        rnd.shuffle(order)
        for d in order:
            best, gain = None, 0
            for v in by_dim[d]:
                if any(key(v, u) in bad for u in S.values()) or (a.runnable and not mfit(msk, v)):
                    continue
                gn = sum(1 for u in S.values() if key(v, u) in unc)
                if gn > gain:
                    best, gain = v, gn
            if best is not None:
                S[d] = best
                if a.runnable:
                    msk = mfit(msk, best)
        sc = {vals[v][0]: vals[v][1] for v in S.values()}
        sc['__all__'] = 1
        if a.runnable:                               # the road users' needs (lanes, junction) must hold at one of the remaining waypoints
            for _ in range(6):
                nm = msk
                for k in NEEDS.need_keys(sc):
                    nm &= wmask.get(k, 0)
                if nm:
                    break
                drop = [d for d in sc if d.startswith('risk|Dynamic entity > State or initial state') or d.endswith('Lateral action')]
                drop = [d for d in drop if d not in (vals[i][0], vals[j][0])]
                if not drop:
                    break
                sc.pop(drop[0])
            else:
                nm = 0
            if not nm:
                unc.discard((i, j)); bad.add((i, j)); mapless.append((vals[i], vals[j]))
                continue
        viol = R.violations(sc)
        tries = 0
        while viol and tries < 5:                    # repair rules that need the whole scenario (e.g. turning needs a junction)
            tries += 1
            fixed = False
            cand = [d for d in dims if any(d.split('|', 1)[1].split(' > ')[1] in REPAIR.get(r, ()) for r in viol)] or \
                [d for d in sc if d != '__all__']          # rule without a repair entry: try changing / clearing any set dimension
            for d in cand:
                if d in (vals[i][0], vals[j][0]):          # never touch the seed pair
                    continue
                for v in [None] + by_dim[d]:
                    t = dict(sc)
                    if v is None:
                        if d not in t:
                            continue
                        t.pop(d)
                    else:
                        if any(key(v, idx[(dd, pp)]) in bad for dd, pp in t.items() if dd != '__all__' and dd != d):
                            continue
                        t[d] = vals[v][1]
                        if a.runnable:
                            mm = ALLW
                            for dd, pp in t.items():
                                if dd != '__all__':
                                    mm = mfit(mm, idx[(dd, pp)])
                            if not mm:
                                continue
                    if len(R.violations(t)) < len(viol):
                        sc, viol, fixed = t, R.violations(t), True
                        break
                if fixed:
                    break
            if not fixed:
                break
        if viol:                                     # no complete scenario found for this seed pair: record it as infeasible
            unc.discard((i, j)); bad.add((i, j)); infeasible.append((vals[i], vals[j], viol))
            continue
        ids = [idx[(d, p)] for d, p in sc.items() if d != '__all__']
        new = sum(1 for x in ids for y in ids if x < y and (x, y) in unc)
        if not new:                                  # nothing gained (should not happen): retire the seed pair
            unc.discard((i, j)); bad.add((i, j))
            continue
        for x in ids:
            for y in ids:
                if x < y:
                    unc.discard((x, y))
        sc.pop('__all__')
        out.append(sc)
        if len(out) % 100 == 0:
            print('  %d scenarios, %d pairs left' % (len(out), len(unc)))
    name = 'cover_runnable' if a.runnable else 'cover'
    with open(os.path.join(OUT, name + '.jsonl'), 'w') as f:
        for s in out:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')
    with open(os.path.join(OUT, name + '_infeasible.json'), 'w') as f:
        json.dump(infeasible, f, ensure_ascii=False, indent=0)
    print('seed pairs with no valid complete scenario: %d' % len(infeasible))
    if a.runnable:
        json.dump(mapless, open(os.path.join(OUT, name + '_mapless.json'), 'w'), ensure_ascii=False, indent=0)
        print('pairs that never occur together on the 8 shipped maps (need a custom map): %d' % len(mapless))
    nd = [len(s) for s in out]
    print('%s: %d complete scenarios cover all %d allowed pairs; dimensions set per scenario: mean %.1f (max %d of %d)' % (
        name, len(out), total, sum(nd) / len(nd), max(nd), len(dims)))


if __name__ == '__main__':
    main()
