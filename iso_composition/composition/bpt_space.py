"""Behavior x Spatial x Temporal scenario composition space and split, in the SAME design as the composition-sampling experiment of
/iso/cs (cs_space.py -> cs_design.py -> cs_analyze.py): Full / Pairwise covering / Random(N) training compositions, one fixed test set
of all K compositions, ID / OOD per run (user 2026-11-13: "use the same /iso/cs method to build the evaluation table and setup, so I
know how knowing all condition pairs compares with pairwise-covered and with random").  User decisions 11-13: Temporal keeps 4 levels
(small Middle / Late documented as a limit); B / P folded into the existing tags; runs with DET after the running CS runs.

Dimensions per GT risk record (variant x risk object), from the RiskBench ISO 34504 tags (records.csv of the F463 capability iteration)
and the raw variant files.  Facets (user 11-14): B = D1 type + D2 behaviour, P = D3 road geometry, T = D4 risk onset + D5 risk duration (lane count dropped).
  D1 type        risk|Road user type, most specific tag (cs_space.d1); untyped records (367, 57 events) excluded
  D2 behaviour   the single ISO Lateral action of a moving object; Static for Standing still or a static class (ISO Longitudinal action
                 is only ever 'Standing still' in RiskBench, so motion state is folded in here)
  D3 junction    Junctions (Crossroad + T-junction -> Crossroad); no junction -> 'No junction, straight' when the Drivable area geometry
                 tag says Straight (that tag only ever occurs without a junction), else 'No junction, unspecified'
  (lanes)        Number of lanes; untagged -> Unspecified -- NOT a dimension since 11-14 (kept as a record column)
  D4 onset      (user 11-14: "risk objects are not all visible from the first frame only by construction -- use the risk interval's start and
                 end") relative risk ONSET r_s = (s - f0) / (fL - f0), [s, e] = the physically defined risk interval of the object
                 (six_layer/riskbench/out/risk_intervals_final_view.json: distance-rule onset, merged with the ego behaviour interval,
                 clipped to camera visibility; raw frame numbers), f0 / fL = first / last saved frame of the variant.  At start = s before
                 the second saved frame; else Early [0, 0.33) / Middle [0.33, 0.67) / Late [0.67, 1].
  D5 duration    relative risk DURATION (e - s) / (fL - f0): Short < 0.5, Long >= 0.5 (0.5 ~ the median over events).  Records without a
                 final_view interval (never visible / left the view before becoming risky) are excluded.
                 NOTE: the training / evaluation labels (crtp_rb_full_mcr, rule 10-28) still start at the first visible frame; D5 / D6
                 describe WHEN the scenario becomes risky, they do not change the labels.  (11-13 version: D5 = T_app, first visible
                 frame -> 359 / 446 events 'Pre-existing'; kept in bpt_space.py.bak_tapp, outputs in out/bpt_oldT_1114.)
Legal space: every D1..D5 value combination, except a static class with a non-Static behaviour.
Training amount (user 11-13: every composition equally represented; Full, Pairwise and Random get the SAME total; then "control the
remaining variables" 1-3): the unit is the training WINDOW (3-frame clip = one training sample of a variant; a variant of F frames gives
F - 2).  A training variant is usable only if all its risk objects have one composition.  One common pool for every strategy: K keeps the
compositions with >= 1 test event and >= W_BUDGET / N_MIN usable training windows, so that even the smallest random set (N_MIN
compositions) can take an equal share from any pool composition (no strategy is restricted to a privileged subset).  Each composition's
usable variants are ordered once (seeded, round-robin over its events); a run takes, per selected composition, the first variants of that
list until W_BUDGET / N windows (cs_design.py).  The category (collision / interactive / obstacle, RiskBench's scenario type) of each
composition is stored for the category-balanced draws of cs_design.py.
Split: unit = recording event;
iterative stratification + swap search maximising K (compositions with >= 1 train and >= 1 test event), test share 0.25 +- 0.03, as
cs_space.py; validation = the official val (57 events) for every run.
    PYTHONHASHSEED=0 python bpt_space.py   ->  out/bpt/space.json   (the hash seed fixes set order in the stratification), out/bpt/records.parquet   (then CS_SPACE=bpt cs_design.py / cs_analyze.py)"""
import itertools
import json
import os
import random
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

from cs_space import STATIC, d1, search, stratify
from diversity import OUT, clean, load, short
from div_subsets import N463, R

IT = 'rb__r2x_tyF463last_gt'
BPT = os.path.join(OUT, 'bpt')
ROOTS = [R + '/../crtp_rb_full_mcr/train', R + '/../crtp_rb_mcr/test', N463]
TEST_FRAC, SEED = 0.25, 0
W_BUDGET, N_MIN = 1700, 17             # user 11-13: training windows per run (risk variants; + the same non-interactive set) and the
                                       # smallest random set; pool = compositions with >= W_BUDGET / N_MIN = 100 usable windows
RBV = ('/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/'
       'six_layer/riskbench/rb_variants.parquet')
K_LAT = 'risk|Dynamic entity > Lateral action'
K_LON = 'risk|Dynamic entity > Longitudinal action'
K_JCT = 'scene|Scenery > Junctions'
K_LANE = 'scene|Scenery > Lane specification > Number of lanes'
K_GEOM = 'scene|Scenery > Drivable area geometry > Horizontal plane'
# user 11-14: "風險物件類別 × 風險物件行為 × 道路幾何空間 × 風險時間區間的開始時間點和時間長短" -> lane count dropped (column 'lanes' kept in records)
DIMS = ['D1 風險物件類別', 'D2 風險物件行為', 'D3 路口／道路幾何', 'D4 風險開始時間', 'D5 風險持續長度']
COLS = ['type', 'behaviour', 'junction', 'onset', 'dur']
T_LEVELS = ['At start', 'Early', 'Middle', 'Late', 'Short', 'Long']
IVF = ('/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/'
       'six_layer/riskbench/out/risk_intervals_final_view.json')
DUR_SPLIT = 0.5


def where_map():
    w = {}
    for r in ROOTS:
        for k in os.listdir(r):
            w.setdefault(k, os.path.realpath(os.path.join(r, k)))
    return w


def appear(job):
    """first visible frame index and number of frames of each risk object of one variant"""
    d, v, objs = job
    st = sorted(f[:4] for f in os.listdir(os.path.join(d, '2d_bbs_front')))
    first = {o: -1 for o in objs}
    for t, s in enumerate(st):
        b = np.load(os.path.join(d, '2d_bbs_front', s + '.npy'), allow_pickle=True).item()
        for c, l in b.items():
            if not isinstance(l, list):
                continue
            for i, bb in l:
                if int(i) in first and first[int(i)] < 0 and bb[1][0] > bb[0][0] and bb[1][1] > bb[0][1]:
                    first[int(i)] = t
    raw = [int(x) for x in st]
    return [(v, o, len(st), first[o], raw[0], raw[1] if len(raw) > 1 else raw[0], raw[-1]) for o in objs]


def onset_cat(s, f0, f1, fl):
    if s is None:
        return None
    if s < f1:
        return 'At start'
    x = (s - f0) / max(1, fl - f0)
    return 'Early' if x < 0.33 else 'Middle' if x < 0.67 else 'Late'


def tcat(f, n):
    if f < 0:
        return None
    if f == 0:
        return 'Pre-existing'
    x = f / max(1, n - 1)
    return 'Early' if x < 0.33 else 'Middle' if x < 0.67 else 'Late'


def table(w):
    d = load(IT)
    rows = []
    for v, var in zip(d.v, d.variant):
        t, _ = d1(v)
        lat = v.get(K_LAT, ())
        motion = 'Static' if (v.get(K_LON) or t in STATIC) else 'Moving' if len(lat) == 1 else None
        j = [short(x) for x in v.get(K_JCT, ())]
        jct = 'Crossroad' if len(j) > 1 else j[0] if j else ('No junction, straight' if v.get(K_GEOM) else 'No junction, unspecified')
        ln = [short(x) for x in v.get(K_LANE, ())]
        rows.append(dict(type=t, motion=motion, lateral=short(lat[0]) if motion == 'Moving' else 'None', junction=jct,
                         lanes=ln[0] if len(ln) == 1 else 'Unspecified'))
    d = pd.concat([d.drop(columns=['v']).reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    jobs = [(w[v], v, sorted(set(int(o) for o in g.obj))) for v, g in d.groupby('variant')]
    with Pool(16) as p:
        ap = {(v, o): (n, f, f0, f1, fl) for rs in p.imap_unordered(appear, jobs, chunksize=4) for v, o, n, f, f0, f1, fl in rs}
    d['n_frames'] = [ap[(v, int(o))][0] for v, o in zip(d.variant, d.obj)]
    d['first_vis'] = [ap[(v, int(o))][1] for v, o in zip(d.variant, d.obj)]
    d['t_app'] = np.where(d.first_vis >= 0, d.first_vis / (d.n_frames - 1).clip(lower=1), np.nan)
    d['T'] = [tcat(f, n) for f, n in zip(d.first_vis, d.n_frames)]
    d['behaviour'] = np.where(d.motion == 'Static', 'Static', d.lateral)
    iv = json.load(open(IVF))
    se = [iv.get(v, {}).get(str(int(o))) for v, o in zip(d.variant, d.obj)]
    d['risk_s'] = [x[0] if x else np.nan for x in se]
    d['risk_e'] = [x[1] if x else np.nan for x in se]
    f0 = np.array([ap[(v, int(o))][2] for v, o in zip(d.variant, d.obj)], float)
    f1 = np.array([ap[(v, int(o))][3] for v, o in zip(d.variant, d.obj)], float)
    fl = np.array([ap[(v, int(o))][4] for v, o in zip(d.variant, d.obj)], float)
    span = np.maximum(1, fl - f0)
    d['r_onset'] = ((d.risk_s - f0) / span).clip(0, 1)
    d['r_dur'] = ((d.risk_e - d.risk_s) / span).clip(0, 1)
    d['onset'] = [onset_cat(None if np.isnan(s) else s, a, b, c) for s, a, b, c in zip(d.risk_s, f0, f1, fl)]
    d['dur'] = [None if np.isnan(x) else 'Short' if x < DUR_SPLIT else 'Long' for x in d.r_dur]
    return d


def main():
    os.makedirs(BPT, exist_ok=True)
    w = where_map()
    d = table(w)
    bad = d.type.isna() | d.motion.isna() | d.onset.isna() | d.dur.isna()
    print('records %d | excluded (untyped / no risk interval): %d records (%d events)' % (len(d), bad.sum(), d.event[bad].nunique()))
    d = d[~bad].copy()
    d['comp'] = list(zip(*[d[c] for c in COLS]))
    for c, nm in zip(COLS, DIMS):
        print('  %-14s events per value: %s' % (nm, dict(d.groupby(c).event.nunique().sort_values(ascending=False))))
    vals = [sorted(d[c].unique(), key=lambda x: (T_LEVELS.index(x) if x in T_LEVELS else 0, x)) for c in COLS]
    legal = [t for t in itertools.product(*vals) if not (t[0] in STATIC and t[1] != 'Static')]
    legal_pairs = {p for t in legal for p in itertools.combinations(list(enumerate(t)), 2)}
    ev_comps = d.groupby('event').comp.agg(set).to_dict()
    side = search(ev_comps, stratify(ev_comps, TEST_FRAC, SEED), TEST_FRAC, SEED)
    d['cs_split'] = d.event.map(side)
    n = d.groupby(['comp', 'cs_split']).event.nunique().unstack(fill_value=0)
    # common pool: usable = single-composition training variants; K needs >= W_BUDGET / N_MIN usable windows
    tv = d[d.cs_split == 'train'].groupby('variant').agg(cs=('comp', lambda x: set(x)), event=('event', 'first'))
    tv = tv[tv.cs.apply(len) == 1]
    tv['c'] = tv.cs.apply(lambda x: next(iter(x)))
    tv['win'] = [len(os.listdir(os.path.join(w[v], 'rgb_front'))) - 2 for v in tv.index]
    rb = pd.read_parquet(RBV)
    rb.index = rb.basic_id + '_' + rb.variant
    tv['cat'] = rb.category.reindex(tv.index).values
    usable = {c: list(zip(g.index, g.event, g.win)) for c, g in tv.groupby('c')}
    K0 = n[(n.train >= 1) & (n.test >= 1)].index.tolist()
    need = W_BUDGET / N_MIN
    K_eval = [c for c in K0 if sum(x[2] for x in usable.get(c, [])) >= need]
    rng = random.Random(SEED)
    uniform, wins, cat = {}, {}, {}
    for c in K_eval:
        by_e = {}
        for v, e, _ in sorted(usable[c]):
            by_e.setdefault(e, []).append(v)
        for vs in by_e.values():
            rng.shuffle(vs)
        es = sorted(by_e, key=lambda e: rng.random())
        pick = []
        while len(pick) < len(usable[c]):              # round-robin over events: any prefix covers as many events as possible
            for e in es:
                if by_e[e]:
                    pick.append(by_e[e].pop())
        k = '|'.join(c)
        uniform[k] = pick
        wins[k] = [int(tv.win[v]) for v in pick]
        cat[k] = tv.cat[[v for v in pick]].mode()[0]
    print('common pool: K %d -> %d (compositions with >= %.0f usable training windows) | categories %s'
          % (len(K0), len(K_eval), need, dict(Counter(cat.values()))))
    o = d.groupby(['comp', 'split']).event.nunique().unstack(fill_value=0)
    k_off = int(((o.train >= 1) & (o.test >= 1)).sum())
    d['in_K'] = d.comp.isin(set(K_eval))
    data_pairs = {p for c in n.index for p in itertools.combinations(list(enumerate(c)), 2)}
    print('K_legal %d | K_data %d | K (>= 1 train and >= 1 test event) %d | official split would give %d | legal pairs %d, in data %d'
          % (len(legal), len(n), len(K_eval), k_off, len(legal_pairs), len(data_pairs)))
    print('events train %d test %d | records in K: train %d test %d | test events per onset value in K: %s'
          % (sum(s == 'train' for s in side.values()), sum(s == 'test' for s in side.values()), (d.in_K & (d.cs_split == 'train')).sum(),
             (d.in_K & (d.cs_split == 'test')).sum(), dict(d[d.in_K & (d.cs_split == 'test')].groupby('onset').event.nunique())))
    nd = n.to_dict('index')
    comps = [dict(c=list(c), train_events=int(nd[c]['train']), test_events=int(nd[c]['test']),
                  train_records=int(((d.comp == c) & (d.cs_split == 'train')).sum()), test_records=int(((d.comp == c) & (d.cs_split == 'test')).sum()),
                  in_K=c in set(K_eval)) for c in n.index]
    out = dict(it=IT, dims=DIMS, values=vals, test_frac=TEST_FRAC, seed=SEED, K_legal=len(legal), K_data=len(n), K=len(K_eval),
               K_official=k_off, K_before_uniform=len(K0), w_budget=W_BUDGET, n_min=N_MIN, uniform=uniform, windows=wins, category=cat, legal3=len(legal), legal_env=[], legal_pairs=sorted([[list(a), list(b)] for a, b in legal_pairs]),
               data_pairs=len(data_pairs), events=dict(train=sum(s == 'train' for s in side.values()), test=sum(s == 'test' for s in side.values())),
               split={e: s for e, s in sorted(side.items())}, comps=comps,
               hist={k: int(v) for k, v in Counter(min(nd[c]['test'], 5) for c in K_eval).items()},
               risk_time=dict(source='risk_intervals_final_view.json', dur_split=DUR_SPLIT,
                              onset_events={k: int(v) for k, v in d.groupby('onset').event.nunique().items()},
                              dur_events={k: int(v) for k, v in d.groupby('dur').event.nunique().items()},
                              onset_x_dur={'%s|%s' % k: int(v) for k, v in d.groupby(['onset', 'dur']).event.nunique().items()},
                              onset_q={str(q): float(v) for q, v in d.r_onset.quantile([.1, .25, .5, .75, .9]).items()},
                              dur_q={str(q): float(v) for q, v in d.r_dur.quantile([.1, .25, .5, .75, .9]).items()}))
    json.dump(clean(out), open(os.path.join(BPT, 'space.json'), 'w'), ensure_ascii=False)
    d['comp'] = d.comp.apply(lambda c: '|'.join(c))
    d.drop(columns=['v', 'ids'], errors='ignore').to_parquet(os.path.join(BPT, 'records.parquet'))


if __name__ == '__main__':
    main()
