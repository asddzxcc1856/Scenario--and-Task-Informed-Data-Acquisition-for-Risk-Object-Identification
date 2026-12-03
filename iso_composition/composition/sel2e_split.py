"""EQUAL-quota variant (user 11-29): round 2 re-selects with the plain SCC water-filling (W = 1), no failure or visual weight; output split_R2NE_<arm>.json.
VISUAL-weight variant of sel2_split.py (user 11-29): identical except fail_c := V_c (selv2_weights.py, the arm's own round-1 model)
and the outputs are split_R2NV_<arm>.json.  Run as: python sel2v_split.py 2 <M>_<v>_s<seed> nol0.  Original docstring:
Round t >= 2 of the ISO-aware data-selection experiment (user 11-28: "continue /iso/sel into the next round"; fixed-budget REPLACEMENT
selection, model weights carried over, selection weights updated from analysis + history, fixed independent test).
Round names   t = 1: SEL_<M>_<v>_s<seed> (sel_split.py)      t >= 2: SEL<t>_<M>_<v>_s<seed>
Budget        every round, every arm: B = 1,600 risk windows + the same 2,926 non-interactive windows (unchanged from round 1).
Replacement   D_t = L0 (the seed's 400 random windows, a fixed replay set shared by every arm and every round) + 1,200 windows re-selected
              from the whole pool; windows of D_{t-1} are NOT kept on purpose (they may be picked again by the criterion).
Scoring model the arm's OWN round t-1 model (sel_score.py --mode proxy --save_feat on the risk pool): UNC entropy / LOSS loss / GRAD
              last-layer gradient norm; KCG / HERD use that model's own encoder features (L0 = initial centres, as round 1);
              RAND = a new seeded random order per round.
Selection weight W_t per composition (used by iso / isoK only; base stays the method alone, as round 1):
              fail_c = mean training loss of the round t-1 model on the composition's pool windows that were NOT in D_{t-1}
                       (all of its windows if < 8 are left) -> generalisation inside the pool; the test root is never used
              W_t = clip(W_{t-1} * exp(ETA * z(fail_c)), 1/4, 4), mean 1     (multiplicative update -> W carries the history of all
              previous rounds; W_1 = 1 = round 1's even water-filling)
              iso : the B windows are water-filled over the 64 compositions in proportion to W_t (L0 counts toward the target), the
                    method picks inside each composition's quota
              isoK: the same over the compositions the base arm of the same method / seed / ROUND uses (same composition count as base)
Ablation (user 11-28 "this setting needs an ablation study"): nol0 = the same round t selection WITHOUT the L0 replay set: all B = 1,600
              windows chosen by the method (iso/isoK target water-filled with no L0 deduction; KCG starts from the segment farthest from
              the pool mean, Herding from the empty set).  Scoring model, F_c, W_t, init weights and training budget are unchanged.
    python sel2_split.py <t> <M>_<v>_s<seed> [nol0]   -> out/sel2/split_R<t>[N]_<M>_<v>_s<seed>.json
           (needs out/sel2/score_<round t-1 run>.parquet + _feat.npy; isoK also needs the base arm's round t split)"""
import json
import os
import random
import sys

import numpy as np
import pandas as pd

import sel_split as SS

O = os.path.join(SS.HERE, 'out', 'sel2')
ETA, WMIN, WMAX, MINLEFT = 0.5, 0.25, 4.0, 8


def run_name(t, arm):
    return ('SEL_' if t == 1 else 'SEL%d_' % t) + arm


def prev_split(t, arm):
    """round t-1 selection of this arm: (clips [[variant, n, st]], W dict or None)"""
    if t == 2:
        seed = int(arm.rsplit('_s', 1)[1])
        a = json.load(open(os.path.join(SS.O, 'split_s%d.json' % seed)))['arms'][arm]
        return a['clips'], None
    a = json.load(open(os.path.join(O, 'split_R%d_%s.json' % (t - 1, arm))))
    return a['clips'], a['W']


def wfill(avail, budget, w):
    """integer allocation of `budget` over keys of avail, proportional to w, capped by avail (exact total)"""
    alloc, act, left = {c: 0 for c in avail}, [c for c in avail if avail[c] > 0], budget
    lam = 0.0
    while act:                                  # (all capped when budget == sum of avail, e.g. the nol0 quota = its own target)
        lam = left / sum(w[c] for c in act)
        cap = [c for c in act if lam * w[c] >= avail[c]]
        if not cap:
            break
        for c in cap:
            alloc[c] = avail[c]
            left -= avail[c]
            act.remove(c)
    ideal = {c: lam * w[c] for c in act}
    for c in act:
        alloc[c] = int(np.floor(ideal[c]))
    rest = left - sum(alloc[c] for c in act)
    for c in sorted(act, key=lambda c: -(ideal[c] - alloc[c]))[:rest]:
        alloc[c] += 1
    assert sum(alloc.values()) == budget and all(alloc[c] <= avail[c] for c in avail)
    return alloc


def main(t, arm, nol0=False):
    meth, ver, s = arm.split('_')
    seed = int(s[1:])
    S = SS.segments()
    l0 = json.load(open(os.path.join(SS.O, 'l0_s%d.json' % seed)))['l0']
    if nol0:
        l0 = []
    L0 = [i for i, _ in l0]
    tag = 'R2NE'                                           # round 2, no L0, EQUAL quota (W = 1: plain SCC reused)
    nb = SS.B - sum(k for _, k in l0)
    prev = run_name(t - 1, arm)
    pclips, Wp = prev_split(t, arm)
    comps = sorted(S.c.unique())
    Wp = Wp or {c: 1.0 for c in comps}
    seg_of = S.reset_index().rename(columns={'index': 'seg'})
    key = lambda d: d.merge(seg_of.assign(w0=lambda x: x.st), on='variant').query('win >= w0 and win < w0 + n')
    P = pd.read_parquet(os.path.join(O, 'score_%s.parquet' % prev))
    X = np.load(os.path.join(O, 'score_%s_feat.npy' % prev)).astype(np.float32)
    P['row'] = np.arange(len(P))
    P = key(P)
    assert P.seg.nunique() == len(S), 'scores do not cover the pool'
    sc = P.groupby('seg')[['entropy', 'loss', 'grad']].mean().reindex(range(len(S)))
    X = X - X[P.row.values].mean(0)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    seg_x = np.zeros((len(S), X.shape[1]), np.float32)
    for g, r in P.groupby('seg').row:
        seg_x[g] = X[r.values].mean(0)
    # analysis: per-composition failure of the previous model outside its own training windows
    trained = {(v, w) for v, n, st in pclips for w in range(st, st + n)}
    P['in_prev'] = [(v, w) in trained for v, w in zip(P.variant, P.win)]
    fail = {}
    for c, g in P.groupby('c'):
        out = g[~g.in_prev]
        fail[c] = float((out if len(out) >= MINLEFT else g).loss.mean())
    fail = {c: 0.0 for c in comps}                          # EQUAL: no failure/visual signal -> z = 0 -> W = 1
    W = S.n.values.astype(np.float32)
    avail = S.groupby('c').n.sum().to_dict()
    l0c = {c: 0 for c in comps}
    for i, k in l0:
        l0c[S.c[i]] += k

    def update(dom):
        f = np.array([fail[c] for c in dom])
        z = (f - f.mean()) / (f.std() or 1)
        w = {c: float(np.clip(Wp[c] * np.exp(ETA * zi), WMIN, WMAX)) for c, zi in zip(dom, z)}
        m = np.mean(list(w.values()))
        return {c: w[c] / m for c in dom}

    Wt = update(comps)                                      # the arm's weight over all 64 (stored for every arm, used by iso)
    quota = None
    if ver in ('iso', 'isoK'):
        if ver == 'isoK':
            dom = [c for c, n in json.load(open(os.path.join(O, 'split_R2N_%s_base_s%d.json' % (meth, seed))))['alloc'].items() if n > 0]
            Wt = {**{c: Wp[c] for c in comps}, **update(dom)}   # outside the base set the weight is just carried
        else:
            dom = comps
        tgt = wfill({c: avail[c] for c in dom}, SS.B, Wt)
        need = {c: max(0, tgt[c] - l0c[c]) for c in dom}
        quota = wfill(need, nb, Wt)
    idx = SS.METHODS.index(meth)
    if meth == 'RAND':
        r = random.Random(1000 * seed + idx + 10000 * t)
        pri = np.array(r.sample(range(len(S)), len(S)))
        rank = np.empty(len(S)); rank[pri] = np.arange(len(S))
        f = lambda al, sel: int(np.where(al)[0][np.argmin(rank[al])])
    elif meth in ('UNC', 'LOSS', 'GRAD'):
        v = sc[{'UNC': 'entropy', 'LOSS': 'loss', 'GRAD': 'grad'}[meth]].values
        f = lambda al, sel: int(np.where(al)[0][np.argmax(v[al])])
    elif meth == 'KCG':
        st = {'d': np.min(1 - seg_x @ seg_x[L0].T, axis=1) if L0 else None, 'n': 0}

        def f(al, sel):
            if st['d'] is None:                      # no L0: first centre = farthest from the pool mean (features are pool-centred)
                if not sel:
                    return int(np.where(al)[0][np.argmax(np.linalg.norm(seg_x[al], axis=1))])
                st['d'] = 1 - seg_x @ seg_x[sel[0]]
                st['n'] = 1
            for j in sel[st['n']:]:
                st['d'] = np.minimum(st['d'], 1 - seg_x @ seg_x[j])
            st['n'] = len(sel)
            return int(np.where(al)[0][np.argmax(st['d'][al])])
    else:
        mu = (seg_x * W[:, None]).sum(0) / W.sum()

        def f(al, sel):
            ix = L0 + sel
            s_, w_ = (seg_x[ix] * W[ix, None]).sum(0), W[ix].sum()
            cand = np.where(al)[0]
            m = (s_[None] + seg_x[cand] * W[cand, None]) / (w_ + W[cand, None])
            return int(cand[np.argmin(((m - mu) ** 2).sum(1))])
    picks = SS.take(f, S, L0, nb, quota)
    sel = [(i, k) for i, k in l0] + picks
    clips = [[S.variant[i], k, int(S.st[i])] for i, k in sel]
    per = {}
    for i, k in sel:
        per[S.c[i]] = per.get(S.c[i], 0) + k
    used = [c for c in per if per[c] > 0]
    pr = lambda cs: {(a, b, c.split('|')[a], c.split('|')[b]) for c in cs for a, b in ((0, 1), (0, 2), (1, 2))}
    sv = lambda cs: {(d, c.split('|')[d]) for c in cs for d in range(3)}
    now = {(v, w) for v, n, st in clips for w in range(st, st + n)}
    res = dict(equal=True, round=t, nol0=bool(nol0), arm=arm, method=meth, version=ver, seed=seed, prev=prev, clips=clips, alloc=per, n_comps=len(used),
               risk_windows=int(sum(k for _, k in sel)), single_cov=len(sv(used)) / len(sv(comps)), pair_cov=len(pr(used)) / len(pr(comps)),
               overlap_prev=len(now & trained) / SS.B, W=Wt, W_prev=Wp, fail=fail, quota=quota, eta=ETA)
    assert res['risk_windows'] == SS.B
    os.makedirs(O, exist_ok=True)
    json.dump(res, open(os.path.join(O, 'split_%s_%s.json' % (tag, arm)), 'w'), indent=1)
    print('%s %-16s comps %2d single %.2f pair %.2f top %.2f overlap_prev %.2f W [%.2f, %.2f]' % (
        tag, arm, len(used), res['single_cov'], res['pair_cov'], max(per.values()) / SS.B, res['overlap_prev'], min(Wt.values()), max(Wt.values())))


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2], len(sys.argv) > 3 and sys.argv[3] == 'nol0')
