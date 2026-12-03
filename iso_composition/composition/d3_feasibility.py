"""Three-dimension composition sampling, Phase 1 = Sampling Feasibility Analysis (user 2026-11-16 pasted plan "三維 Scenario Composition
Sampling 與 OOD Generalization 實驗計畫"; nothing is trained here).

Composition c = (D1 risk type, D2 behaviour, D3 junction), the first three dimensions of bpt_space.py, on the SAME records and the SAME
fixed event-level split (out/bpt/records.parquet, cs_split; records without a type / risk interval are already excluded there).
  legal space K    every D1 x D2 x D3 value combination, except a static class with a non-Static behaviour (cs_space.STATIC)
  scope S          compositions of the TRAINING split with W(c) > 0, no minimum (user: K = all, no window threshold)
  W(c)             all usable training windows of c: windows (3-frame samples, F - 2 per variant of F frames) of the training variants
                   whose risk objects all belong to c; a run uses EVERY window of its selected compositions, and a variant mixing
                   compositions enters only when all of them are selected (no OOD composition is ever trained on)
Strategies, each picks exactly N compositions of S:
  SC  Single-Condition   maximise SC(N) = mean_j |V_j^train| / |V_j^S|; ties -> the composition whose values are least used so far
                         (balance), then a tie-break seed; greedy + 1-swap local search at fixed N
  PC  Pairwise           maximise PC(N) = mean_{i<j} |P_ij^train| / |P_ij^S| (normalised per relation); ties -> least-used pairs,
                         then the seed; greedy + 1-swap local search
  R   Random             uniform N of S, 30 selection seeds
  tie-break seeds 0..4 for SC / PC (distinct sets kept)
Per run and test set (fixed test split):
  ID              test compositions in the training set
  Strict OOD      test compositions not trained on, all three pairs (D1D2, D1D3, D2D3) seen in training
  Other unseen    test compositions not trained on with >= 1 unseen pair
  Common Strict OOD at N = Strict OOD of SC_s0 & PC_s0 & R_s (per random seed s; mean / min over s) and of every set at N
D3_HOLDOUT=1 (user 11-16 "Held-out Pairwise Coverage Analysis"; no OOD terms, Strict OOD columns dropped):
  Held-out k=0..3 the fixed held-out compositions C by k(C) = number of its pairs (D1D2, D1D3, D2D3) seen in this run's training
  Other unseen    unselected in-scope test compositions (reported only; not analysed in this stage)
  common k=3 at N = k=3 held-out compositions of SC_s0 & PC_s0 & R_s, and of every set at N
    python d3_feasibility.py   -> out/d3/{composition_statistics,sampling_coverage,sampling_data_volume,ood_feasibility}.csv,
                                  sampling_config.json, summary.json"""
import itertools
import json
import os
import random

import numpy as np
import pandas as pd

from bpt_space import where_map
from cs_space import STATIC
from diversity import OUT

HOLD = os.environ.get('D3_HOLDOUT') == '1'   # user 11-16 decision: fixed held-out set removed from the scope before sampling
D3 = os.path.join(OUT, 'd3h' if HOLD else 'd3')
GRID_HOLD = [16, 24, 32, 48]                 # user 11-16 decision
DIMS = ['type', 'behaviour', 'junction']
PAIRS = list(itertools.combinations(range(3), 2))
TIE_SEEDS = range(5)
R_SEEDS = range(30)


def pairs_of(c):
    return [(i, c[i], j, c[j]) for i, j in PAIRS]


def sc(sel, VS):
    return float(np.mean([len({c[j] for c in sel}) / len(VS[j]) for j in range(3)]))


def pc(sel, PS):
    return float(np.mean([len({(c[i], c[j]) for c in sel}) / len(PS[(i, j)]) for i, j in PAIRS]))


def optimise(S, n, units, score, seed):
    """greedy on `score` with balance tie-break (least-used units, then seeded noise), then 1-swap local search at fixed n"""
    rng = random.Random(seed)
    noise = {c: rng.random() for c in S}
    sel, cnt = [], {}
    for _ in range(n):
        base = score(sel)
        best = max((c for c in S if c not in sel),
                   key=lambda c: (round(score(sel + [c]) - base, 9), -sum(cnt.get(u, 0) for u in units(c)), noise[c]))
        sel.append(best)
        for u in units(best):
            cnt[u] = cnt.get(u, 0) + 1
    cur = score(sel)
    improved = True
    while improved:
        improved = False
        for a in sorted(sel, key=lambda c: noise[c]):
            for b in sorted((c for c in S if c not in sel), key=lambda c: noise[c]):
                t = [x for x in sel if x != a] + [b]
                if score(t) > cur + 1e-9:
                    sel, cur, improved = t, score(t), True
                    break
            if improved:
                break
    return sorted(sel)


def main():
    os.makedirs(D3, exist_ok=True)
    d = pd.read_parquet(os.path.join(OUT, 'bpt', 'records.parquet'))
    d['c3'] = list(zip(*[d[k] for k in DIMS]))
    tr, te = d[d.cs_split == 'train'], d[d.cs_split == 'test']
    # windows per training variant (F - 2), variant -> its set of compositions
    w = where_map()
    tv = tr.groupby('variant').agg(cs=('c3', lambda x: frozenset(x)), event=('event', 'first'), rec=('c3', 'size'))
    tv['win'] = [len(os.listdir(os.path.join(w[v], 'rgb_front'))) - 2 for v in tv.index]
    single = tv[tv.cs.apply(len) == 1]
    # legal space and composition statistics
    vals = [sorted(d[k].unique()) for k in DIMS]
    legal = [t for t in itertools.product(*vals) if not (t[0] in STATIC and t[1] != 'Static')]
    rows = []
    for c in legal:
        g = tr[tr.c3 == c]
        sv = single[single.cs == frozenset([c])]
        h = te[te.c3 == c]
        rows.append(dict(composition='|'.join(c), risk_type=c[0], behavior=c[1], junction=c[2],
                         training_events=int(g.event.nunique()), training_variants=int(g.variant.nunique()), training_records=int(len(g)),
                         training_windows=int(sv.win.sum()), usable_variants=int(len(sv)),
                         mixed_variants=int(g.variant.nunique() - len(sv)),
                         test_events=int(h.event.nunique()), test_variants=int(h.variant.nunique()), test_records=int(len(h))))
    st = pd.DataFrame(rows).sort_values(['training_windows', 'test_events'], ascending=False)
    st.to_csv(os.path.join(D3, 'composition_statistics.csv'), index=False)
    S = [tuple(x.split('|')) for x in st[st.training_windows > 0].composition]
    VS = [{c[j] for c in S} for j in range(3)]
    PS = {(i, j): {(c[i], c[j]) for c in S} for i, j in PAIRS}
    Tc = sorted(set(te.c3))
    tev = te.groupby('c3').event.nunique().to_dict()
    trec = te.groupby('c3').size().to_dict()
    HO = []
    if HOLD:
        # same greedy as the 'alternative' block below: H = test compositions of S whose pairs all stay in S \ H; plus the test-only
        # compositions whose pairs all occur in S \ H.  HO is fixed for every strategy, N and seed; S becomes S \ H.
        H = []
        for c in sorted((c for c in Tc if c in set(S)), key=lambda c: (-tev[c], c)):
            rest = {p for x in S if x not in H + [c] for p in pairs_of(x)}
            if all(p in rest for h in H + [c] for p in pairs_of(h)):
                H.append(c)
        S = [x for x in S if x not in H]
        rp = {p for x in S for p in pairs_of(x)}
        HO = sorted(H + [c for c in Tc if c not in set(S) and c not in H and tr[tr.c3 == c].empty and all(p in rp for p in pairs_of(c))])
        VS = [{c[j] for c in S} for j in range(3)]
        PS = {(i, j): {(c[i], c[j]) for c in S} for i, j in PAIRS}
        print('fixed held-out: %d compositions (%d removed from the scope), %d events, %d records'
              % (len(HO), len(H), sum(tev[c] for c in HO), sum(trec[c] for c in HO)))
    print('legal %d | scope S %d (train-observed %d) | values %s | pairs in S %s | test compositions %d'
          % (len(legal), len(S), tr.c3.nunique(), [len(v) for v in VS], {'D%dD%d' % (i + 1, j + 1): len(p) for (i, j), p in PS.items()}, len(Tc)))
    # N grid: from the size that can cover every value up to |S|
    nmin = max(len(v) for v in VS)
    grid = sorted({nmin, 16, 20, 24, 32, 40, 48, 56, 64, 72, 80, len(S)} - {n for n in range(nmin)})
    grid = [n for n in grid if n <= len(S)]
    if HOLD:
        grid = GRID_HOLD
    u_val = lambda c: [(j, c[j]) for j in range(3)]
    u_pair = lambda c: pairs_of(c)
    f_sc = lambda s: sc(s, VS)
    f_pc = lambda s: pc(s, PS)
    sets = []
    for n in grid:
        seen = {}
        for m, units, f in (('Single-Condition', u_val, f_sc), ('Pairwise', u_pair, f_pc)):
            for s in TIE_SEEDS:
                sel = optimise(S, n, units, f, s)
                key = (m, tuple(sel))
                if key in seen:
                    continue
                seen[key] = 1
                sets.append(dict(N=n, strategy=m, seed=s, comps=sel))
        for s in R_SEEDS:
            sets.append(dict(N=n, strategy='Random', seed=s, comps=sorted(random.Random(10000 * n + s).sample(S, n))))
        print('N %d: %s' % (n, {m: sum(1 for x in sets if x['N'] == n and x['strategy'] == m) for m in ('Single-Condition', 'Pairwise', 'Random')}))
    cov, vol, ood = [], [], []
    for x in sets:
        sel = set(x['comps'])
        tp = {p for c in sel for p in pairs_of(c)}
        vs = tv[tv.cs.apply(lambda q: q <= sel)]
        x['variants'] = sorted(vs.index)
        rid = dict(N=x['N'], strategy=x['strategy'], seed=x['seed'])
        cov.append(dict(rid, SC=round(f_sc(x['comps']), 4), PC=round(f_pc(x['comps']), 4),
                        **{'V_D%d' % (j + 1): len({c[j] for c in sel}) for j in range(3)},
                        **{'P_D%dD%d' % (i + 1, j + 1): len({(c[i], c[j]) for c in sel}) for i, j in PAIRS}))
        vol.append(dict(rid, compositions=len(sel), training_windows=int(vs.win.sum()), windows_per_composition=round(vs.win.sum() / len(sel), 1),
                        training_events=int(vs.event.nunique()), training_variants=int(len(vs)), training_records=int(vs.rec.sum())))
        idc = [c for c in Tc if c in sel]
        strict = [c for c in Tc if c not in sel and c not in HO and all(p in tp for p in pairs_of(c))]
        other = [c for c in Tc if c not in sel and c not in HO and c not in strict]
        row = dict(rid, train_compositions=len(sel))
        grp = [('ID', idc), ('StrictOOD', strict), ('OtherUnseen', other)]
        if HOLD:
            # the fixed held-out set, classified PER RUN by k(C) = pairs of C seen in this run's training (user 11-16: k = 0..3)
            kc = {c: sum(p in tp for p in pairs_of(c)) for c in HO}
            hk = [[c for c in HO if kc[c] == k] for k in range(4)]
            x['held_k'] = {'|'.join(c): kc[c] for c in HO}
            x['held_unseen_pairs'] = {'|'.join(c): ['D%dD%d' % (p[0] + 1, p[2] + 1) for p in pairs_of(c) if p not in tp] for c in HO if kc[c] < 3}
            assert not strict   # structural: every in-scope unselected test composition has a pair only it carries
            grp = [('ID', idc), ('Held', HO)] + [('HeldK%d' % k, hk[k]) for k in range(4)] + [('HeldK0to2', hk[0] + hk[1] + hk[2]), ('OtherUnseen', other)]
            x['strict'] = hk[3]
        else:
            x['strict'] = strict
        for nm, cs in grp:
            row.update({nm + '_compositions': len(cs), nm + '_events': int(sum(tev[c] for c in cs)), nm + '_records': int(sum(trec[c] for c in cs))})
        ood.append(row)
    cov, vol, ood = pd.DataFrame(cov), pd.DataFrame(vol), pd.DataFrame(ood)
    # common Strict OOD per N
    com = []
    for n in grid:
        xs = [x for x in sets if x['N'] == n]
        s0 = {m: set(next(x['strict'] for x in xs if x['strategy'] == m)) for m in ('Single-Condition', 'Pairwise')}
        per = [len(s0['Single-Condition'] & s0['Pairwise'] & set(x['strict'])) for x in xs if x['strategy'] == 'Random']
        allc = set.intersection(*[set(x['strict']) for x in xs])
        ev = lambda cs: int(sum(tev[c] for c in cs))
        com.append(dict(N=n, common3_mean=round(float(np.mean(per)), 2), common3_min=int(min(per)), common3_max=int(max(per)),
                        common_all=len(allc), common_all_events=ev(allc)))
    com = pd.DataFrame(com)
    ood = ood.merge(com, on='N')
    cov.to_csv(os.path.join(D3, 'sampling_coverage.csv'), index=False)
    vol.to_csv(os.path.join(D3, 'sampling_data_volume.csv'), index=False)
    ood.to_csv(os.path.join(D3, 'ood_feasibility.csv'), index=False)
    cfg = [dict(N=x['N'], strategy=x['strategy'], seed=x['seed'], compositions=['|'.join(c) for c in x['comps']], variants=x['variants'],
                **({k: x[k] for k in ('held_k', 'held_unseen_pairs')} if HOLD else {})) for x in sets]
    json.dump(dict(scope=['|'.join(c) for c in S], grid=grid, tie_seeds=list(TIE_SEEDS), random_seeds=list(R_SEEDS), runs=cfg),
              open(os.path.join(D3, 'sampling_config.json'), 'w'))
    # per N x strategy summary (mean, std, min, max over seeds / distinct sets)
    m = cov.merge(vol, on=['N', 'strategy', 'seed']).merge(ood, on=['N', 'strategy', 'seed'])
    keys = ['SC', 'PC', 'training_windows', 'windows_per_composition', 'training_events', 'training_records',
            'ID_compositions'] + ([f % k for k in range(4) for f in ('HeldK%d_compositions', 'HeldK%d_events')] + ['HeldK0to2_compositions', 'HeldK0to2_events']
                                  if HOLD else ['StrictOOD_compositions', 'StrictOOD_events']) + ['OtherUnseen_compositions', 'OtherUnseen_events']
    summ = []
    for (n, s), g in m.groupby(['N', 'strategy']):
        summ.append(dict(N=int(n), strategy=s, sets=int(len(g)), **{k: dict(mean=round(float(g[k].mean()), 4), std=round(float(g[k].std(ddof=0)), 4),
                                                                           min=float(g[k].min()), max=float(g[k].max())) for k in keys}))
    # alternative (not in the plan): a FIXED held-out set H, removed from the scope before sampling, so every strategy is tested on the
    # same compositions.  Greedy over test compositions of S (most test events first): add c if every pair of every held-out composition
    # still occurs in S \ H (H is then Strict-OOD-capable for a run that covers those pairs); test-only compositions join when their pairs do
    H = []
    for c in sorted((c for c in Tc if c in set(S)), key=lambda c: (-tev[c], c)):
        rest = {p for x in S if x not in H + [c] for p in pairs_of(x)}
        if all(p in rest for h in H + [c] for p in pairs_of(h)):
            H.append(c)
    rest = [x for x in S if x not in H]
    rp = {p for x in rest for p in pairs_of(x)}
    to = [c for c in Tc if c not in set(S) and all(p in rp for p in pairs_of(c))]
    wmap = st.set_index('composition').training_windows
    hold = dict(fixed=['|'.join(c) for c in HO], compositions=len(HO), events=int(sum(tev[c] for c in HO)), records=int(sum(trec[c] for c in HO)),
                removed=len([c for c in HO if wmap.get('|'.join(c), 0) > 0]), scope_after=len(S), windows_after=int(wmap[['|'.join(x) for x in S]].sum()),
                windows_held=int(sum(wmap.get('|'.join(c), 0) for c in HO))) if HOLD else dict(held=['|'.join(c) for c in H], test_only=['|'.join(c) for c in to], compositions=len(H) + len(to),
                events=int(sum(tev[c] for c in H + to)), records=int(sum(trec[c] for c in H + to)), scope_after=len(rest),
                windows_after=int(wmap[['|'.join(x) for x in rest]].sum()), windows_held=int(wmap[['|'.join(x) for x in H]].sum()))
    if not HOLD:
        print('fixed held-out alternative: %d + %d test-only compositions, %d events | scope %d -> %d' % (len(H), len(to), hold['events'], len(S), len(rest)))
    allw = int(wmap[['|'.join(x) for x in S]].sum())
    test_tot = dict(compositions=len(Tc), events=int(te.event.nunique()), records=int(len(te)),
                    test_only=len([c for c in Tc if tr[tr.c3 == c].empty]))
    json.dump(dict(legal=len(legal), scope=len(S), values=[sorted(v) for v in VS], n_values=[len(v) for v in VS],
                   n_pairs={'D%d×D%d' % (i + 1, j + 1): len(p) for (i, j), p in PS.items()}, grid=grid, all_windows=allw, test=test_tot,
                   train=dict(events=int(tr.event.nunique()), variants=int(len(tv)), records=int(len(tr)), mixed_variants=int((tv.cs.apply(len) > 1).sum())),
                   summary=summ, common=com.to_dict("records"), holdout=hold),
              open(os.path.join(D3, 'summary.json'), 'w'), indent=1)
    pd.set_option('display.width', 250)
    t = m.groupby(['N', 'strategy'])[keys[:3] + ['training_events', 'ID_compositions'] + (['HeldK%d_compositions' % k for k in range(4)] if HOLD else ['StrictOOD_compositions', 'StrictOOD_events']) + ['OtherUnseen_compositions']].mean().round(3)
    print(t.to_string())
    print(com.to_string(index=False))


if __name__ == '__main__':
    main()
