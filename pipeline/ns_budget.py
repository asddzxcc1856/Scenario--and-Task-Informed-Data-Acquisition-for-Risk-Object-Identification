"""[12-03 later: budget unit changed to TOTAL FRAMES, see below]
Final experiment design (user 12-03): selection unit = complete scenario, budget unit = 3-frame windows (stride 1), fixed total windows,
scenario integrity preserved (a scenario is taken whole or not at all), scenario length variable.
B_p = round(p% x total train windows) = 8,011 / 16,021 / 24,032 windows (p = 10/20/30; total 80,107 over the 4,314 labelled train scenarios).
Whole scenarios cannot hit B exactly: the chosen set is the ranked prefix whose total is NEAREST to B (|total - B| <= half the longest scenario,
<= 28 windows = 0.35% of B_10); the actual total is always reported."""
import json, os, numpy as np
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'newsplit')
POOL = {r['name']: r for r in json.load(open(O + '/pool.json'))}
TRAIN = sorted(n for n, r in POOL.items() if r['split'] == 'train')
TOTAL = sum(POOL[n]['windows'] for n in TRAIN)
BUDGET = {p: int(round(TOTAL * p / 100.0)) for p in (10, 20, 30)}


def win(names):
    return sum(POOL[n]['windows'] for n in names)


def nearest_prefix(order, B, start=()):
    """Extend `start` (already selected, kept) with scenarios from `order` (priority order); stop at the prefix whose total windows is nearest to B."""
    chosen = list(start)
    cum = win(chosen)
    best = (abs(cum - B), len(order) and 0, 0)
    cums = [cum]
    seen = set(chosen)
    rest = [n for n in order if n not in seen]
    for n in rest:
        cum += POOL[n]['windows']
        cums.append(cum)
    k = int(np.argmin([abs(c - B) for c in cums]))
    return chosen + rest[:k]


if __name__ == '__main__':
    print('total', TOTAL, 'budgets', BUDGET)
    rng = np.random.RandomState(0)
    perm = [TRAIN[i] for i in rng.permutation(len(TRAIN))]
    prev = json.load(open(O + '/sel/random_s0_10.json'))   # stage-1 set already training as ns_rand10_s0 (431 scenarios = prefix of this permutation)
    assert set(prev) == set(perm[:len(prev)])
    s10 = prev
    print('S10', len(s10), win(s10), 'B', BUDGET[10], 'dev %.3f%%' % (100 * (win(s10) - BUDGET[10]) / BUDGET[10]))
    order = [n for n in perm if n not in set(s10)]
    s20 = nearest_prefix(order, BUDGET[20], start=s10)
    s30 = nearest_prefix(order, BUDGET[30], start=s20)
    for p, s in ((20, s20), (30, s30)):
        os.replace(O + '/sel/random_s0_%d.json' % p, O + '/sel/random_s0_%d_scenariocount.json' % p)
        json.dump(sorted(s), open(O + '/sel/random_s0_%d.json' % p, 'w'))
        print('S%d' % p, len(s), win(s), 'B', BUDGET[p], 'dev %.3f%%' % (100 * (win(s) - BUDGET[p]) / BUDGET[p]))
    assert set(s10) <= set(s20) <= set(s30)


# ---------------------------------------------------------------------------------------------------------------------------------
# Budget unit = total FRAMES (user 12-03, second revision).  F_i = number of frames of scenario i = windows_i + 2 (3-frame windows, stride 1);
# the constraint is  sum_{selected} F_i <= B_p  with B_p = round(p% x total train frames); windows are recorded as an auxiliary statistic only.
# The chosen set is the longest ranked prefix that still satisfies the constraint (never above B).
FR = {n: POOL[n]['windows'] + 2 for n in POOL}
TOTAL_F = sum(FR[n] for n in TRAIN)
BUDGET_F = {p: int(round(TOTAL_F * p / 100.0)) for p in (10, 20, 30)}


def frames(names):
    return sum(FR[n] for n in names)


def prefix_leq(order, B, start=()):
    """Extend `start` with scenarios from `order` (priority order) while the total number of frames stays <= B; stop at the first scenario that does not fit."""
    chosen = list(start)
    cum = frames(chosen)
    seen = set(chosen)
    for n in order:
        if n in seen:
            continue
        if cum + FR[n] > B:
            break
        chosen.append(n)
        cum += FR[n]
    return chosen
