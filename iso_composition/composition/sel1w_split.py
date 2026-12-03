"""Round 1 with a failure-weighted composition quota (user 11-28: "the first round could already use the failure-rate analysis to weight
the samples, and see whether it beats the original design").
Original round 1 (sel_split.py): +SCC quota = EVEN water-filling over the compositions (W_1 = 1).
Here (SEL1W_<M>_<v>_s<seed>, v in iso / isoK only; base never uses a quota so it is unchanged):
  F_{c,1}  = mean loss of the round-1 proxy theta_P (trained on L0 only, already used by UNC/LOSS/GRAD) on composition c's pool windows
             that are NOT in L0 (all of them if < 8 are left)  -- the same F as sel2_split.py with theta_{t-1} := theta_P, D_{t-1} := L0
  W_{c,1}  = clip(exp(ETA z(F_c)), 1/4, 4), mean 1 over the version's compositions (Omega: iso = 64, isoK = the round-1 base arm's)
  quota    = sel2_split.wfill: target T_c = min(a_c, lam W_c) with sum B (L0 counted), q_c = min(max(0, T_c - l_c), lam' W_c) with sum B - |L0|
Everything else is identical to the original round 1 (same L0 in the training data, same proxy scores / frozen features, same method
order functions and RAND seeds, same 1,600 + 2,926 windows, same training from theta_0, same test) -> SEL1W - SEL = the effect of the
failure weighting alone.
    python sel1w_split.py <seed>          -> out/sel1w/split_s<seed>.json
    python sel1w_split.py <seed> visual   -> out/selv/split_s<seed>.json  (Visual-ISO, SEL1V_<arm>: W from selv_weights.py V_c instead of F_c)"""
import json
import os
import random
import sys

import numpy as np
import pandas as pd

import sel_split as SS
from sel2_split import ETA, MINLEFT, WMAX, WMIN, wfill

O = os.path.join(SS.HERE, 'out', 'sel1w')


def main(seed, src='fail'):
    S = SS.segments()
    l0 = json.load(open(os.path.join(SS.O, 'l0_s%d.json' % seed)))['l0']
    L0 = [i for i, _ in l0]
    orig = json.load(open(os.path.join(SS.O, 'split_s%d.json' % seed)))['arms']
    key = lambda d: d.merge(S.reset_index().rename(columns={'index': 'seg'}).assign(w0=lambda x: x.st), on='variant')
    P = key(pd.read_parquet(os.path.join(SS.O, 'proxy_s%d.parquet' % seed)))
    P = P[(P.win >= P.w0) & (P.win < P.w0 + P.n)]
    sc = P.groupby('seg')[['entropy', 'loss', 'grad']].mean().reindex(range(len(S)))
    X = np.load(os.path.join(SS.O, 'feat_feat.npy')).astype(np.float32)
    F = pd.read_parquet(os.path.join(SS.O, 'feat.parquet'))
    F['row'] = np.arange(len(F))
    F = key(F)
    F = F[(F.win >= F.w0) & (F.win < F.w0 + F.n)]
    X = X - X[F.row.values].mean(0)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    seg_x = np.zeros((len(S), X.shape[1]), np.float32)
    for g, r in F.groupby('seg').row:
        seg_x[g] = X[r.values].mean(0)
    # analysis: proxy loss outside its own training windows (L0)
    l0w = {(S.variant[i], w) for i, k in l0 for w in range(int(S.st[i]), int(S.st[i]) + k)}
    P['in_l0'] = [(v, w) in l0w for v, w in zip(P.variant, P.win)]
    fail = {}
    for c, g in P.groupby('c'):
        out = g[~g.in_l0]
        fail[c] = float((out if len(out) >= MINLEFT else g).loss.mean())
    if src == 'visual':             # user 11-28 Visual-ISO: the visual-analysis difficulty V_c of selv_weights.py replaces F_c
        fail = json.load(open(os.path.join(SS.HERE, 'out', 'selv', 'weights_s%d.json' % seed)))['V']
    avail = S.groupby('c').n.sum().to_dict()
    l0c = {c: 0 for c in avail}
    for i, k in l0:
        l0c[S.c[i]] += k

    def weights(dom):
        f = np.array([fail[c] for c in dom])
        z = (f - f.mean()) / (f.std() or 1)
        w = {c: float(np.clip(np.exp(ETA * zi), WMIN, WMAX)) for c, zi in zip(dom, z)}
        m = np.mean(list(w.values()))
        return {c: w[c] / m for c in dom}

    Wn = S.n.values.astype(np.float32)
    arms = {}
    for meth in SS.METHODS:
        for ver in ('iso', 'isoK'):
            r = random.Random(1000 * seed + SS.METHODS.index(meth))           # identical order functions to sel_split.py
            if meth == 'RAND':
                pri = np.array(r.sample(range(len(S)), len(S)))
                rank = np.empty(len(S)); rank[pri] = np.arange(len(S))
                f = lambda al, sel, rank=rank: int(np.where(al)[0][np.argmin(rank[al])])
            elif meth in ('UNC', 'LOSS', 'GRAD'):
                v = sc[{'UNC': 'entropy', 'LOSS': 'loss', 'GRAD': 'grad'}[meth]].values
                f = lambda al, sel, v=v: int(np.where(al)[0][np.argmax(v[al])])
            elif meth == 'KCG':
                st = {'d': np.min(1 - seg_x @ seg_x[L0].T, axis=1), 'n': 0}

                def f(al, sel, st=st):
                    for j in sel[st['n']:]:
                        st['d'] = np.minimum(st['d'], 1 - seg_x @ seg_x[j])
                    st['n'] = len(sel)
                    return int(np.where(al)[0][np.argmax(st['d'][al])])
            else:
                mu = (seg_x * Wn[:, None]).sum(0) / Wn.sum()

                def f(al, sel, mu=mu):
                    idx = L0 + sel
                    s, w = (seg_x[idx] * Wn[idx, None]).sum(0), Wn[idx].sum()
                    cand = np.where(al)[0]
                    m = (s[None] + seg_x[cand] * Wn[cand, None]) / (w + Wn[cand, None])
                    return int(cand[np.argmin(((m - mu) ** 2).sum(1))])
            dom = sorted(avail) if ver == 'iso' else sorted(c for c, n in orig['%s_base_s%d' % (meth, seed)]['alloc'].items() if n > 0)
            W = weights(dom)
            tgt = wfill({c: avail[c] for c in dom}, SS.B, W)
            quota = wfill({c: max(0, tgt[c] - l0c[c]) for c in dom}, SS.B - SS.L0N, W)
            picks = SS.take(f, S, L0, SS.B - SS.L0N, quota)
            sel = [(i, k) for i, k in l0] + picks
            per = {}
            for i, k in sel:
                per[S.c[i]] = per.get(S.c[i], 0) + k
            used = [c for c in per if per[c] > 0]
            pr = lambda cs: {(a, b, c.split('|')[a], c.split('|')[b]) for c in cs for a, b in ((0, 1), (0, 2), (1, 2))}
            a = '%s_%s_s%d' % (meth, ver, seed)
            o = orig[a]['alloc']
            arms[a] = dict(method=meth, ver=ver, seed=seed, clips=[[S.variant[i], k, int(S.st[i])] for i, k in sel], alloc=per, W=W, quota=quota,
                           n_comps=len(used), risk_windows=int(sum(k for _, k in sel)), pair_cov=len(pr(used)) / len(pr(SS.SP['scope'])),
                           moved=int(sum(abs(per.get(c, 0) - o.get(c, 0)) for c in set(per) | set(o)) // 2))
            assert arms[a]['risk_windows'] == SS.B
            print('%-15s comps %2d (orig %2d)  pair %.2f  top %.2f  windows moved vs original %4d  W [%.2f, %.2f]' % (
                a, len(used), orig[a]['n_comps'], arms[a]['pair_cov'], max(per.values()) / SS.B, arms[a]['moved'], min(W.values()), max(W.values())))
    o = O if src == 'fail' else os.path.join(SS.HERE, 'out', 'selv')
    os.makedirs(o, exist_ok=True)
    json.dump(dict(seed=seed, B=SS.B, L0=SS.L0N, eta=ETA, src=src, fail=fail, arms=arms), open(os.path.join(o, 'split_s%d.json' % seed), 'w'), indent=1)


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else 'fail')
