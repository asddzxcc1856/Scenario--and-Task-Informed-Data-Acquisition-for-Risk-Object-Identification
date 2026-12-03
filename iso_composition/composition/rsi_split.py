"""RSI pilot split (user 11-25: "start from 8 compositions up to 40, the other 52 compositions are testing data"; "limit the data volume, start from a lower threshold" -> W = 50).
92 compositions = the 64 scope + 28 held-out of D3 (the 2 extra ones in records are excluded as before).
Pool (40)   of 20,000 seeded random draws that contain every single value, the one closest to the test set in single-value shares (i.i.d. in single conditions), from ALL 92 compositions (user 11-25: "every composition should be able to get in"), stratified
            static / moving; a pool composition contributes min(W, its windows): W for most, all it has for the few smaller ones.
Test (52)   all other compositions; ALL their clips (train and test split) are test data and are never trained on.
            Clips that contain both a pool and a test composition are dropped from training and from test.
Initial-8   per seed s in {0, 1, 2}: 8 pool compositions drawn with seed s; rounds add K = 8 (8 -> 16 -> 24 -> 32 -> 40).
NI          non-interactive clips at the Random32 ratio (10,974 / 6,000 = 1.83 x the risk windows), a nested prefix of one seeded shuffle.
    python rsi_split.py   -> out/rsi/split.json"""
import json
import os
import random

import numpy as np
import pandas as pd

import d3_transfer as DT
import d3t_analyze as A
from bpt_space import where_map
from div_subsets import R as ROOT

W, NPOOL, NINIT, K, SEEDS = 50, 40, 8, 8, (0, 1, 2)


def main():
    cfg = json.load(open(os.path.join(DT.D3, 'sampling_config.json')))
    HO = set(pd.read_csv(os.path.join(A.TD, 'targets.csv')).target)
    comps = sorted(set(cfg['scope']) | HO)
    rec = pd.read_parquet(os.path.join(A.OUT, 'bpt', 'records.parquet'))
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    rec = rec[rec.c.isin(comps)]
    w = where_map()
    vc = rec.groupby('variant').c.agg(lambda x: frozenset(x))
    win = {v: len(os.listdir(os.path.join(w[v], 'rgb_front'))) - 2 for v in vc.index}
    single = {v: next(iter(c)) for v, c in vc.items() if len(c) == 1}
    tot = pd.Series(win)[list(single)].groupby(pd.Series(single)).sum()
    elig = sorted(c for c in comps if tot.get(c, 0) > 0)
    st = [c for c in elig if '|Static|' in c]
    mv = [c for c in elig if '|Static|' not in c]
    rng = random.Random(0)
    n_st = round(NPOOL * len(st) / len(elig))
    # user 11-25: every single condition value must be seen in training, and train / test should be i.i.d. in the single conditions ->
    # draw 20,000 random pools (seeded, static / moving stratified), keep those that contain every type, behaviour and junction value,
    # and take the one whose per-dimension value shares are closest to the test set's (mean total-variation distance over the 3 dimensions)
    allv = [sorted({c.split('|')[k] for c in comps}) for k in range(3)]
    share = lambda cs, k: np.array([sum(c.split('|')[k] == v for c in cs) / len(cs) for v in allv[k]])
    best, n_ok = None, 0
    for _ in range(20000):
        p = sorted(rng.sample(st, n_st) + rng.sample(mv, NPOOL - n_st))
        if not all({c.split('|')[k] for c in p} >= set(allv[k]) for k in range(3)):
            continue
        n_ok += 1
        t = sorted(set(comps) - set(p))
        tv = float(np.mean([.5 * np.abs(share(p, k) - share(t, k)).sum() for k in range(3)]))
        if best is None or tv < best[0]:
            best = (tv, p)
    tries, (tv_best, pool) = n_ok, best
    test = sorted(set(comps) - set(pool))
    # W windows per pool composition: whole clips in a seeded order; the last clip is cut to the remaining n windows, centred on the
    # labelled risk interval (images are every 5 frames: frame f -> image (f - 1) / 5; window i = images i..i+2) -> [clip, n, first window]
    mid = rec.groupby('variant').apply(lambda q: ((q.risk_s.min() + q.risk_e.max()) / 2 - 1) / 5)
    train = {}
    for c in pool:
        vs = sorted(v for v, cc in single.items() if cc == c)
        random.Random(1).shuffle(vs)
        left, take = W, []
        for v in vs:
            if left <= 0:
                break
            n = int(min(win[v], left))
            st = int(min(max(round(mid[v]) - 2 - n // 2, 0), win[v] - n))
            take.append([v, n, st])
            left -= n
        train[c] = take
    test_clips = sorted(v for v, cc in vc.items() if cc <= set(test))
    mixed = sorted(v for v, cc in vc.items() if cc & set(test) and cc & set(pool))
    a = os.path.join(ROOT, 'BPT_A_full', 'train')
    ni = sorted(k for k in os.listdir(a) if k not in set(rec.variant) | set(pd.read_parquet(os.path.join(A.OUT, 'bpt', 'records.parquet')).variant))
    random.Random(2).shuffle(ni)
    init = {s: sorted(random.Random(s).sample(pool, NINIT)) for s in SEEDS}
    sv = lambda cs, k: {c.split('|')[k] for c in cs}
    pairs = lambda cs: {(i, j, c.split('|')[i], c.split('|')[j]) for c in cs for i, j in ((0, 1), (0, 2), (1, 2))}
    out = dict(covering_draws=tries, tv_distance=tv_best, W=W, K=K, rounds=[NINIT + K * r for r in range(5)], seeds=list(SEEDS), pool=pool, test=test, initial=init,
               train_clips=train, test_clips=test_clips, dropped_mixed_clips=mixed, ni_order=ni, ni_ratio=10974 / 6000,
               stats=dict(eligible=len(elig), pool_static=n_st, test_static=sum('|Static|' in c for c in test),
                          test_windows=int(sum(win[v] for v in test_clips)), test_events=int(rec[rec.variant.isin(test_clips)].event.nunique()),
                          test_values_seen=[len(sv(test, k) & sv(pool, k)) for k in range(3)], test_values=[len(sv(test, k)) for k in range(3)],
                          test_pairs_seen=len(pairs(test) & pairs(pool)), test_pairs=len(pairs(test)),
                          test_comps_below_W=int(sum(tot.get(c, 0) < W for c in test)),
                          pool_comps_below_W={c: int(tot[c]) for c in pool if tot[c] < W}))
    os.makedirs(os.path.join(A.OUT, 'rsi'), exist_ok=True)
    json.dump(out, open(os.path.join(A.OUT, 'rsi', 'split.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out['stats']))
    print('initial', json.dumps(init, ensure_ascii=False))


if __name__ == '__main__':
    main()
