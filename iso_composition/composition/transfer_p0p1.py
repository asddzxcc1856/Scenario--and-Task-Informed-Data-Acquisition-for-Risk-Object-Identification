"""Scenario Composition Transferability, P0-P1 (user 2026-11-17 pasted plan "Scenario Composition Transferability -- Complete
Experimental Design"; nothing is trained here).

Same records / event split / window rule as d3_feasibility.py (out/bpt/records.parquet, cs_split; W(c) = windows of training variants
whose risk objects all belong to c).  Composition c = (D1 type, D2 behaviour, D3 junction).
  P0  composition metadata + LOCO split per target C_t (test compositions): train = every other training composition, test = the
      target's test-split events; seen_values = each value of C_t occurs in some other training composition (primary setting) else
      the target is tagged unseen-value (secondary setting)
  P1  overlap O(Ci, Cj) = shared dimensions / 3 over sources (W > 0) x targets; pattern M = the shared dimension set
  feasibility of E1 / E2 at a fixed window budget B: single-source (one composition with W >= B) and pooled per pattern M
    python transfer_p0p1.py   -> out/tr/{composition_metadata,loco_split,overlap_matrix,pair_patterns,feasibility}.csv, summary.json"""
import json
import os

import numpy as np
import pandas as pd

from diversity import OUT

TR = os.path.join(OUT, 'tr')
PATS = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]
PN = {p: '+'.join('D%d' % (k + 1) for k in p) for p in PATS}
BUDGETS = [300, 600, 1000, 1500]


def shared(a, b):
    return tuple(k for k in range(3) if a[k] == b[k])


def main():
    os.makedirs(TR, exist_ok=True)
    st = pd.read_csv(os.path.join(OUT, 'd3', 'composition_statistics.csv'))
    st = st[(st.training_records > 0) | (st.test_events > 0)].copy()
    st['c'] = st.composition.str.split('|').apply(tuple)
    st.drop(columns='c').to_csv(os.path.join(TR, 'composition_metadata.csv'), index=False)
    src = st[st.training_windows > 0]
    W, E = dict(zip(src.c, src.training_windows)), dict(zip(src.c, src.training_events))
    tgt = st[st.test_events > 0]
    # P0: LOCO split per target
    loco = []
    for _, t in tgt.iterrows():
        rest = [s for s in W if s != t.c]
        seen = [any(s[k] == t.c[k] for s in rest) for k in range(3)]
        loco.append(dict(target=t.composition, test_events=int(t.test_events), test_records=int(t.test_records),
                         in_training=t.c in W, target_train_windows_removed=int(W.get(t.c, 0)),
                         train_compositions=len(rest), train_windows=int(sum(W[s] for s in rest)),
                         seen_D1=seen[0], seen_D2=seen[1], seen_D3=seen[2],
                         setting='primary (seen values)' if all(seen) else 'secondary (unseen value)'))
    loco = pd.DataFrame(loco)
    loco.to_csv(os.path.join(TR, 'loco_split.csv'), index=False)
    # P1: overlap matrix sources x targets, and per (target, pattern) source counts / pooled windows
    om = pd.DataFrame([[len(shared(s, t)) / 3 for t in tgt.c] for s in src.c], index=src.composition, columns=tgt.composition)
    om.to_csv(os.path.join(TR, 'overlap_matrix.csv'))
    pp = []
    for _, t in tgt.iterrows():
        for p in PATS:
            ss = [s for s in W if s != t.c and shared(s, t.c) == p]
            pp.append(dict(target=t.composition, test_events=int(t.test_events), pattern=PN[p], sources=len(ss),
                           pooled_windows=int(sum(W[s] for s in ss)), max_single_windows=int(max([W[s] for s in ss], default=0))))
    pp = pd.DataFrame(pp)
    pp.to_csv(os.path.join(TR, 'pair_patterns.csv'), index=False)
    # feasibility at budget B (targets with >= 2 test events)
    fe = []
    for tmin in (1, 2, 3):
        q = pp[pp.test_events >= tmin]
        nt = q.target.nunique()
        for B in BUDGETS:
            single = q.max_single_windows >= B
            pooled = q.pooled_windows >= B
            fe.append(dict(min_test_events=tmin, targets=nt, budget=B, sources_with_W_ge_B=int((src.training_windows >= B).sum()),
                           targets_all6_single=int(single.groupby(q.target).all().sum()),
                           targets_all6_pooled=int(pooled.groupby(q.target).all().sum()),
                           **{'pooled_ok_' + PN[p]: int(pooled[q.pattern == PN[p]].sum()) for p in PATS}))
    fe = pd.DataFrame(fe)
    fe.to_csv(os.path.join(TR, 'feasibility.csv'), index=False)
    wq = src.training_windows.quantile([.1, .25, .5, .75, .9]).round().astype(int)
    summ = dict(sources=len(src), targets=len(tgt), targets_ge2_events=int((tgt.test_events >= 2).sum()),
                window_quantiles=dict(zip(['p10', 'p25', 'p50', 'p75', 'p90'], wq.tolist())),
                sources_ge={B: int((src.training_windows >= B).sum()) for B in BUDGETS},
                loco_settings=loco.setting.value_counts().to_dict(),
                pooled_median_by_pattern_ge2=pp[pp.test_events >= 2].groupby('pattern').pooled_windows.median().round().to_dict())
    json.dump(summ, open(os.path.join(TR, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summ, indent=1))
    print(fe.to_string(index=False))
    print(loco[loco.setting != 'primary (seen values)'][['target', 'test_events', 'seen_D1', 'seen_D2', 'seen_D3']].to_string(index=False))


if __name__ == '__main__':
    main()
