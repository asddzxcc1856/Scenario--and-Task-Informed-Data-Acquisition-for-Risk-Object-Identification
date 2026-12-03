"""Composition-sampling experiment, step 1: the scenario-condition composition space and the event-level split
(user 2026-11-10, pasted plan "Scenario Condition Composition Sampling and Generalization Evaluation", sections 2-3).

Six dimensions, mapped onto the RiskBench ISO 34504 tags (records.csv of the F463 capability iteration = every scenario x GT risk object):
  D1 risk object class      risk|Road user type; multi-tag objects -> the most specific tag (Stationary vehicle > special vehicle >
                            Truck / Passenger car: 'Fire truck + Truck' -> Fire truck); objects without a type tag -> not in the space
  D2 risk behaviour / state risk|Lateral action; no lateral action and (Standing still or a static class) -> Static
  D3 road structure         scene|Junctions; none -> No junction ('Crossroad + T-junction' -> Crossroad)
  D4 road surface           scene|Drivable area induced surface condition: Standing water -> Wet, none -> Dry
  D5 illumination           the CARLA sun preset in the variant name (Noon / Sunset); the ISO 'Time of the day' tag is Daytime everywhere
  D6 weather                rainfall if it rains (Moderate rain / Heavy rain), else cloudiness (Clear / Partly cloudy)
D4-D6 come from the 10 CARLA weather presets of RiskBench ({Clear, Cloudy, Wet, MidRain, HardRain} x {Noon, Sunset}): one recording
EVENT is replayed under several presets, so D1-D3 are properties of the event and D4-D6 of the variant.

Legal space (section 2):  D1 x D2 x D3 triples that no conflict rule of rules.py rejects (pairs and the triple), times the legal
environments: D4 x D5 x D6 minus rain on a dry surface (physics).  K_legal is the size of that space; K_data the compositions that
have at least one record; K = K_eval the compositions with >= 1 training AND >= 1 test event after the split (only those can be ID
for one strategy and OOD for another, so the experiment runs on them).  Pair coverage (section 5) is reported against the legal
pairs and against the pairs that exist in the data.

Split (section 3): unit = recording event (all variants and risk objects of an event go to one side).  Validation = the official
RiskBench val events (57, no risk-object records, shared by every run).  The risk events are split train / test: start from iterative
stratification (Sechidis et al., ECML 2011) on their six-dimension compositions (target test share TEST_FRAC per composition), then a
swap search that maximises K (compositions with >= 1 train and >= 1 test event) with the test share of events held at TEST_FRAC +- 0.03.
Compositions with one event cannot be on both sides; they stay outside K.

    python cs_space.py   ->  out/cs/space.json, out/cs/records.parquet"""
import itertools
import json
import os
import random
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

import rules as RL
from diversity import OUT, clean, load, short

IT = 'rb__r2x_tyF463last_gt'
CS = os.path.join(OUT, 'cs')
TEST_FRAC = 0.25                       # official RiskBench split: 125 / 455 risk events = 0.27
SEED = 0
DIMS = ['D1 風險物件類別', 'D2 風險物件行為', 'D3 道路結構', 'D4 路面', 'D5 光照', 'D6 天氣']
K_TYPE = 'risk|Dynamic entity > Road user type'
K_LAT = 'risk|Dynamic entity > Lateral action'
K_LON = 'risk|Dynamic entity > Longitudinal action'
K_JCT = 'scene|Scenery > Junctions'
K_SURF = 'scene|Scenery > Drivable area surface > Drivable area induced surface condition'
K_RAIN = 'scene|Environment conditions > Weather > Precipitation > Rainfall'
K_CLOUD = 'scene|Environment conditions > Illumination > Cloudiness'
STATIC = {'Construction equipment', 'Stationary vehicle', 'Debris'}
GENERIC = ('Passenger car', 'Truck')
ENV = [('Dry', 'Wet'), ('Noon', 'Sunset'), ('Clear', 'Partly cloudy', 'Moderate rain', 'Heavy rain')]


def d1(v):
    t = [short(x) for x in v.get(K_TYPE, ())]
    if not t:
        return None, None
    if 'Stationary vehicle' in t:
        return 'Stationary vehicle', next(x for x in v[K_TYPE] if short(x) == 'Stationary vehicle')
    s = [x for x in v[K_TYPE] if short(x) not in GENERIC] or list(v[K_TYPE])
    return short(s[0]), s[0]


def comp6(v, variant):
    """six-dimension composition of one record, plus the ISO paths that the conflict rules read; None if the class is unknown"""
    c1, p1 = d1(v)
    if c1 is None:
        return None, None
    lat = v.get(K_LAT, ())
    c2 = short(lat[0]) if len(lat) == 1 else ('Static' if (v.get(K_LON) or c1 in STATIC) else None)
    if c2 is None:
        return None, None
    j = [short(x) for x in v.get(K_JCT, ())]
    c3 = 'Crossroad' if len(j) > 1 else (j[0] if j else 'No junction')
    c4 = 'Wet' if v.get(K_SURF) else 'Dry'
    m = re.search(r'(Noon|Sunset)_', variant)
    c5 = m.group(1)
    rain = short(v[K_RAIN][0])
    c6 = rain if rain != 'No rain' else short(v[K_CLOUD][0])
    S = {K_TYPE: p1}
    if len(lat) == 1:
        S[K_LAT] = lat[0]
    if j:
        S[K_JCT] = next(x for x in v[K_JCT] if short(x) == c3)
    return (c1, c2, c3, c4, c5, c6), S


def env_legal(c4, c5, c6):
    return not (c4 == 'Dry' and 'rain' in c6)


def search(ev_comps, side, frac, seed, iters=200000, tol=0.03):
    """swap search from a starting split: maximise the number of compositions with >= 1 train and >= 1 test event, keeping the test
    share of events within frac +- tol; a move flips one event (or swaps a train and a test event); equal-score moves are accepted
    (random walk on plateaus)"""
    rng = random.Random(seed)
    cnt = defaultdict(lambda: [0, 0])
    for e, s in side.items():
        for c in ev_comps[e]:
            cnt[c][s == 'test'] += 1
    ok = lambda c: cnt[c][0] > 0 and cnt[c][1] > 0
    E = sorted(ev_comps)
    nte = sum(s == 'test' for s in side.values())
    lo, hi = (frac - tol) * len(E), (frac + tol) * len(E)

    def flip(e):
        a = side[e] == 'test'
        delta = 0
        for c in ev_comps[e]:
            before = ok(c)
            cnt[c][a] -= 1; cnt[c][not a] += 1
            delta += ok(c) - before
        side[e] = 'train' if a else 'test'
        return delta
    score = sum(ok(c) for c in cnt)
    for _ in range(iters):
        e1 = rng.choice(E)
        moved = [e1]
        dl = flip(e1)
        nte2 = nte + (1 if side[e1] == 'test' else -1)
        if not lo <= nte2 <= hi and abs(nte2 - (lo + hi) / 2) > abs(nte - (lo + hi) / 2):     # out of range and moving away
            e2 = rng.choice([e for e in E if side[e] == side[e1] and e != e1])
            dl += flip(e2); moved.append(e2); nte2 = nte
        if dl >= 0 or (not lo <= nte <= hi and nte2 != nte):
            score += dl; nte = nte2
        else:
            for e in reversed(moved):
                flip(e)
    return side


def stratify(ev_comps, frac, seed):
    """iterative stratification over multi-label events: label = composition; returns {event: 'train' | 'test'}"""
    rng = random.Random(seed)
    by_c = defaultdict(set)
    for e, cs in ev_comps.items():
        for c in cs:
            by_c[c].add(e)
    want = {c: {'test': frac * len(es), 'train': (1 - frac) * len(es)} for c, es in by_c.items()}
    glob = {'test': frac * len(ev_comps), 'train': (1 - frac) * len(ev_comps)}
    free, side = set(ev_comps), {}
    while free:
        left = {c: len(es & free) for c, es in by_c.items() if es & free}
        c = min(left, key=lambda c: (left[c], rng.random()))
        for e in sorted(by_c[c] & free, key=lambda e: rng.random()):
            w = want[c]
            s = max(('test', 'train'), key=lambda s: (w[s], glob[s], rng.random()))
            side[e] = s
            free.discard(e)
            glob[s] -= 1
            for c2 in ev_comps[e]:
                want[c2][s] -= 1
    return side


def main():
    os.makedirs(CS, exist_ok=True)
    d = load(IT)
    cs, ss = zip(*[comp6(v, k) for v, k in zip(d.v, d.variant)])
    d['comp'] = list(cs)
    paths = {}
    for c, S in zip(cs, ss):
        if c is not None:
            paths.setdefault(c[:3], S)
    drop = d.comp.isna()
    print('records without a six-dimension composition (unknown class / behaviour): %d of %d (%d events)'
          % (drop.sum(), len(d), d.event[drop].nunique()))
    d = d[~drop].copy()
    # ---- legal space
    vals = [sorted({c[i] for c in d.comp}) for i in range(3)] + [list(x) for x in ENV]
    cpath = {}                                                  # value -> an ISO path for the rule check (from the data)
    for c, S in paths.items():
        cpath.setdefault((0, c[0]), {K_TYPE: S[K_TYPE]})
        if K_LAT in S:
            cpath.setdefault((1, c[1]), {K_LAT: S[K_LAT]})
        if K_JCT in S:
            cpath.setdefault((2, c[2]), {K_JCT: S[K_JCT]})
    legal3 = []
    for t in itertools.product(*vals[:3]):
        S = {}
        for i, x in enumerate(t):
            S.update(cpath.get((i, x), {}))
        if not RL.violations(S) and not (t[0] in STATIC and t[1] not in ('Static',)):
            legal3.append(t)
    legal_env = [e for e in itertools.product(*vals[3:]) if env_legal(*e)]
    K_legal = len(legal3) * len(legal_env)
    legal_pairs = set()
    for t in legal3:
        for e in legal_env:
            c = t + e
            legal_pairs.update(((i, c[i]), (j, c[j])) for i, j in itertools.combinations(range(6), 2))
    # ---- split
    ev_comps = d.groupby('event').comp.agg(set).to_dict()
    side = search(ev_comps, stratify(ev_comps, TEST_FRAC, SEED), TEST_FRAC, SEED)
    d['cs_split'] = d.event.map(side)
    n = d.groupby(['comp', 'cs_split']).event.nunique().unstack(fill_value=0)
    n['all'] = n.sum(1)
    K_eval = n[(n.train >= 1) & (n.test >= 1)].index.tolist()
    # the official split for comparison
    o = d.groupby(['comp', 'split']).event.nunique().unstack(fill_value=0)
    k_off = int(((o.train >= 1) & (o.test >= 1)).sum())
    d['in_K'] = d.comp.isin(set(K_eval))
    data_pairs = {p for c in n.index for p in itertools.combinations(list(enumerate(c)), 2)}
    print('K_legal %d (D1-D3 legal %d x environments %d) | K_data %d | K (>= 1 train and >= 1 test event) %d | official split would give %d'
          % (K_legal, len(legal3), len(legal_env), len(n), len(K_eval), k_off))
    print('events train %d test %d | records in K: train %d test %d | legal pairs %d, pairs in data %d'
          % (sum(s == 'train' for s in side.values()), sum(s == 'test' for s in side.values()),
             (d.in_K & (d.cs_split == 'train')).sum(), (d.in_K & (d.cs_split == 'test')).sum(), len(legal_pairs), len(data_pairs)))
    nd = n.to_dict('index')
    comps = [dict(c=list(c), train_events=int(nd[c]['train']), test_events=int(nd[c]['test']),
                  train_records=int(((d.comp == c) & (d.cs_split == 'train')).sum()), test_records=int(((d.comp == c) & (d.cs_split == 'test')).sum()),
                  in_K=c in set(K_eval)) for c in n.index]
    out = dict(it=IT, dims=DIMS, values=vals, test_frac=TEST_FRAC, seed=SEED, K_legal=K_legal, K_data=len(n), K=len(K_eval),
               K_official=k_off, legal3=len(legal3), legal_env=[list(e) for e in legal_env],
               legal_pairs=sorted([[list(a), list(b)] for a, b in legal_pairs]), data_pairs=len(data_pairs),
               events=dict(train=sum(s == 'train' for s in side.values()), test=sum(s == 'test' for s in side.values())),
               split={e: s for e, s in sorted(side.items())}, comps=comps,
               hist={k: int(v) for k, v in Counter(min(nd[c]['test'], 5) for c in K_eval).items()})
    json.dump(clean(out), open(os.path.join(CS, 'space.json'), 'w'), ensure_ascii=False)
    d['comp'] = d.comp.apply(lambda c: '|'.join(c))
    d.drop(columns=['v']).to_parquet(os.path.join(CS, 'records.parquet'))


if __name__ == '__main__':
    main()
