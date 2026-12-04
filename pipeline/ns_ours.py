"""Proposed method, initial version (paper Sec. Methodology).  Same budget rule as the baselines: whole scenarios, total frames <= B_p, cumulative 10% -> 20% -> 30%.
Stage 1  (SCC initialisation (Scenario Condition Compositions)):  water-filling of the frame budget over the ISO 34504 compositions c = (D1 risk-object type | D2 behaviour | D3 junction)
         with equal weights: repeatedly take the composition with the fewest selected frames and add one random scenario of it that still fits.
Stage 2  (evaluation-guided acquisition, 'ours'):  the model of the previous round is evaluated per composition on the VALIDATION maps (map 5, labelled development set);
         weakness  w_c = 1 - Risk-IoU_c  (shrunk towards the mean of its risk-object type with pseudo-count K=3; compositions without a validation scenario
         and the no-risk-object compositions get the overall mean weakness; floor 0.05).  The same water-filling is run with weights: the composition minimising
         selected_frames_c / w_c gets the next scenario, so weak compositions receive proportionally more frames.  Scenario inside a composition: random.
         ('sccrand' = same Stage 1, Stage 2 adds random scenarios: ablation that isolates the effect of the evaluation guidance.)
NOTE: 'ours' uses validation labels to steer the acquisition (the baselines use none); validation scenarios are never trained on.
    python ns_ours.py stage1 <seed>                       -> sel/ours_s<seed>_10.json  (= sel/sccrand_s<seed>_10.json)
    select(method, p, prev_run, prev_set, seed)           -> sel/<method>_s<seed>_<p>.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ns_budget as BU
O = BU.O
SEL = os.path.join(O, 'sel')
COMP = json.load(open(os.path.join(O, 'comp.json')))
K_SHRINK, FLOOR = 3.0, 0.05


def waterfill(B, start, weights, rng):
    """weighted water-filling in frames over compositions; returns the chosen scenario list (start kept)."""
    chosen = list(start)
    sel_f = {}
    for n in chosen:
        sel_f[COMP[n]] = sel_f.get(COMP[n], 0) + BU.FR[n]
    pool = {}
    for n in BU.TRAIN:
        if n not in set(chosen):
            pool.setdefault(COMP[n], []).append(n)
    for c in pool:
        rng.shuffle(pool[c])
    cum = BU.frames(chosen)
    live = {c for c in pool if pool[c]}
    while live:
        c = min(live, key=lambda x: (sel_f.get(x, 0) / weights.get(x, 1.0), rng.rand()))
        fit = [n for n in pool[c] if cum + BU.FR[n] <= B]
        if not fit:
            live.discard(c); continue
        n = fit[0]
        pool[c].remove(n); chosen.append(n); cum += BU.FR[n]; sel_f[c] = sel_f.get(c, 0) + BU.FR[n]
        if not pool[c]:
            live.discard(c)
    return chosen


def stage1(seed):
    rng = np.random.RandomState(seed)
    names = waterfill(BU.BUDGET_F[10], [], {}, rng)
    for m in ('ours', 'sccrand'):
        json.dump(sorted(names), open(os.path.join(SEL, '%s_s%d_10.json' % (m, seed)), 'w'))
    return names


def weakness(prev_run):
    import ns_metrics as M
    x = M.rows('rows_ns_vj_%s_test_val' % prev_run, ['variant', 'obj_id', 'risk', 'risk_iou'])
    o = x[x.risk == 1].groupby(['variant', 'obj_id']).risk_iou.mean().reset_index().groupby('variant').risk_iou.mean()
    w = (1.0 - o).rename('w').reset_index()
    w['c'] = w.variant.map(COMP)
    w['t'] = w.c.str.split('|').str[0]
    overall = float(w.w.mean())
    by_t = w.groupby('t').w.mean().to_dict()
    by_c = w.groupby('c').w.agg(['mean', 'count'])
    out = {}
    for c in set(COMP[n] for n in BU.TRAIN):
        t = c.split('|')[0]
        if t == 'no risk object':
            out[c] = overall; continue
        wt = by_t.get(t, overall)
        if c in by_c.index:
            m, k = float(by_c.loc[c, 'mean']), float(by_c.loc[c, 'count'])
            out[c] = (k * m + K_SHRINK * wt) / (k + K_SHRINK)
        else:
            out[c] = wt
    return {c: max(FLOOR, v) for c, v in out.items()}


def select(method, p, prev_run, prev_set, seed=0, device=None):
    prev = json.load(open(prev_set))
    rng = np.random.RandomState(1000 * seed + p)
    B = BU.BUDGET_F[p]
    if method in ('ours', 'evalguided'):
        W = weakness(prev_run)
    else:                                                        # sccrand: random continuation of the SCC-initialised set
        W = None
    if W is None:
        perm = [BU.TRAIN[i] for i in rng.permutation(len(BU.TRAIN))]
        names = BU.prefix_leq(perm, B, start=prev)
    else:
        names = waterfill(B, prev, W, rng)
    assert set(prev) <= set(names) and len(names) == len(set(names)) and BU.frames(names) <= B
    f = os.path.join(SEL, '%s_s%d_%d.json' % (method, seed, p))
    json.dump(sorted(names), open(f, 'w'))
    info = dict(method=method, seed=seed, p=p, budget_frames=B, frames=BU.frames(names), under_pct=100.0 * (B - BU.frames(names)) / B, windows=BU.win(names),
                scenarios=len(names), added=len(names) - len(prev), prev_run=prev_run, compositions=len({COMP[n] for n in names}))
    if W is not None:
        info['weights_top'] = dict(sorted(W.items(), key=lambda kv: -kv[1])[:8])
    json.dump(info, open(f.replace('.json', '.info.json'), 'w'), indent=1)
    print(json.dumps(info)[:400])
    return f


if __name__ == '__main__':
    if sys.argv[1] == 'stage1':
        for s in map(int, sys.argv[2:]):
            n = stage1(s)
            print('seed', s, 'scenarios', len(n), 'frames', BU.frames(n), 'budget', BU.BUDGET_F[10], 'compositions', len({COMP[x] for x in n}), 'of', len({COMP[x] for x in BU.TRAIN}))
