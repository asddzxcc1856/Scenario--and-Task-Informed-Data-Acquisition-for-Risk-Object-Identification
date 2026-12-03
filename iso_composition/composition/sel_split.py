"""ISO-aware data selection experiment, RQ1 (user 11-27: "can ISO 34504 scenario-condition compositions make existing data selection
strategies pick training data that generalises better to unseen compositions?").  Design: out/sel/SEL_EXPERIMENT.md.
Universe   = the coverage experiment's (cc_split.py): train split of the 64 D3 scope compositions (19,387 risk windows); test = fixed D3
             test root, primary = the 28 held-out compositions.  Budget B = 1,600 risk windows + the same 2,926 non-interactive windows
             (cc split ni_order) for every arm and seed.
Unit       segment = 8 consecutive windows of one clip (the clip's last segment may be shorter); the last pick is cut to hit B exactly.
Start set  L0 = 400 risk windows of random segments (seeded), shared by every arm of that seed; the proxy model is trained on L0 only.
Methods    RAND random | UNC uncertainty (proxy entropy) | LOSS proxy loss | GRAD proxy last-layer gradient norm |
           KCG k-center greedy (frozen V-JEPA features, L0 = initial centres) | HERD herding (match the pool's mean feature)
x ISO      base : the method alone over the whole pool
           iso  : the same criterion, but the 1,200 picks are constrained by an ISO composition quota: the B windows are water-filled
                  evenly over the 64 compositions, L0's windows count toward it, the method only chooses WHICH segments inside each
                  composition.  ISO information enters only through this quota (same rule for every method).
           isoK : (user 11-27 "fix the number of compositions they can select, otherwise it is not comparable") the same quota rule, but
                  only over the compositions the base arm of the same method / seed ended up using -> same composition count and set as
                  base, only the allocation differs.  base -> isoK = balancing effect, isoK -> iso = covering more compositions.
    python sel_split.py <seed> l0        -> out/sel/l0_s<seed>.json      (needs nothing)
    python sel_split.py <seed> select    -> out/sel/split_s<seed>.json   (needs out/sel/feat.parquet + feat_feat.npy, proxy_s<seed>.parquet)"""
import json
import os
import random
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(HERE, 'out', 'sel')
SP = json.load(open(os.path.join(HERE, 'out', 'cc', 'split.json')))
B, L0N, SEG = SP['B'], 400, 8
METHODS = ['RAND', 'UNC', 'LOSS', 'GRAD', 'KCG', 'HERD']


def segments():
    rec = pd.read_parquet(os.path.join(HERE, 'out', 'bpt', 'records.parquet'))
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    cv = rec.groupby('variant').c.first().to_dict()
    rows = []
    for v, n, _ in SP['arms']['FULL']['clips']:
        for st in range(0, n, SEG):
            rows.append((v, st, min(SEG, n - st), cv[v]))
    s = pd.DataFrame(rows, columns=['variant', 'st', 'n', 'c'])
    assert set(s.c) == set(SP['scope']) and s.n.sum() == SP['pool_windows']
    return s


def waterfill(avail, budget):
    alloc, left, act = {c: 0 for c in avail}, budget, [c for c in avail if avail[c] > 0]
    while left > 0 and act:
        share = max(1, left // len(act))
        for c in list(act):
            take = min(share, avail[c] - alloc[c], left)
            alloc[c] += take
            left -= take
            if alloc[c] >= avail[c]:
                act.remove(c)
            if left == 0:
                break
    assert left == 0
    return alloc


def take(order_fn, S, chosen, budget, quota=None):
    """generic picker: order_fn(state) -> next segment index among the allowed ones; cuts the last segment of a composition / of the
    budget so the totals are exact.  Returns list of (idx, n_taken)."""
    out, left = [], budget
    q = dict(quota) if quota else None
    taken = set(chosen)
    while left > 0:
        allowed = np.array([i not in taken and (q is None or q.get(S.c[i], 0) > 0) for i in range(len(S))])
        i = order_fn(allowed, [x for x, _ in out])
        k = min(int(S.n[i]), left, q[S.c[i]] if q else left)
        out.append((i, k))
        taken.add(i)
        left -= k
        if q:
            q[S.c[i]] -= k
    return out


def main(seed, stage):
    S = segments()
    os.makedirs(O, exist_ok=True)
    rng = np.random.RandomState(seed)
    if stage == 'l0':
        perm, l0, left = rng.permutation(len(S)), [], L0N
        for i in perm:
            if left <= 0:
                break
            k = min(int(S.n[i]), left)
            l0.append([int(i), k])
            left -= k
        json.dump(dict(seed=seed, l0=l0, clips=[[S.variant[i], k, int(S.st[i])] for i, k in l0],
                       ni_windows=int(round(SP['ni_windows'] * L0N / B))), open(os.path.join(O, 'l0_s%d.json' % seed), 'w'), indent=1)
        print('L0', len(l0), 'segments', sum(k for _, k in l0), 'windows')
        return
    l0 = json.load(open(os.path.join(O, 'l0_s%d.json' % seed)))['l0']
    L0 = [i for i, _ in l0]
    # per-window scores -> per-segment means
    key = lambda d: d.merge(S.reset_index().rename(columns={'index': 'seg'}).assign(w0=lambda x: x.st), on='variant')
    P = pd.read_parquet(os.path.join(O, 'proxy_s%d.parquet' % seed))
    P = key(P)
    P = P[(P.win >= P.w0) & (P.win < P.w0 + P.n)]
    sc = P.groupby('seg')[['entropy', 'loss', 'grad']].mean().reindex(range(len(S)))
    F = pd.read_parquet(os.path.join(O, 'feat.parquet'))
    X = np.load(os.path.join(O, 'feat_feat.npy')).astype(np.float32)
    F['row'] = np.arange(len(F))
    F = key(F)
    F = F[(F.win >= F.w0) & (F.win < F.w0 + F.n)]
    X = X - X[F.row.values].mean(0)                     # centre on the pool (the raw mean-pooled tokens all point the same way)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    seg_x = np.zeros((len(S), X.shape[1]), np.float32)
    for g, r in F.groupby('seg').row:
        seg_x[g] = X[r.values].mean(0)
    assert sc.notna().all().all() and (np.abs(seg_x).sum(1) > 0).all(), 'missing scores'
    W = S.n.values.astype(np.float32)
    l0c = pd.Series({S.c[i]: 0 for i in range(len(S))})
    for i, k in l0:
        l0c[S.c[i]] += k
    target = waterfill(S.groupby('c').n.sum().to_dict(), B)
    need = {c: max(0, target[c] - int(l0c.get(c, 0))) for c in target}
    quota = waterfill(need, B - L0N)
    quotas = {}
    arms = {}
    for meth in METHODS:
        for iso in (False, True, 'K'):
            r = random.Random(1000 * seed + METHODS.index(meth))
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
            else:   # HERD: greedy so that the window-weighted mean feature of L0 + picks approaches the pool mean
                mu = (seg_x * W[:, None]).sum(0) / W.sum()

                def f(al, sel, mu=mu):
                    idx = L0 + sel
                    s, w = (seg_x[idx] * W[idx, None]).sum(0), W[idx].sum()
                    cand = np.where(al)[0]
                    m = (s[None] + seg_x[cand] * W[cand, None]) / (w + W[cand, None])
                    return int(cand[np.argmin(((m - mu) ** 2).sum(1))])
            if iso == 'K':          # quota over the base arm's compositions only
                bc = [c for c, n in arms['%s_base_s%d' % (meth, seed)]['alloc'].items() if n > 0]
                tK = waterfill(S[S.c.isin(bc)].groupby('c').n.sum().to_dict(), B)
                qK = waterfill({c: max(0, tK[c] - int(l0c.get(c, 0))) for c in tK}, B - L0N)
                quotas['%s_isoK' % meth] = qK
            picks = take(f, S, L0, B - L0N, qK if iso == 'K' else quota if iso else None)
            sel = [(i, k) for i, k in l0] + picks
            key_ = '%s_%s_s%d' % (meth, 'isoK' if iso == 'K' else 'iso' if iso else 'base', seed)
            per = {}
            for i, k in sel:
                per[S.c[i]] = per.get(S.c[i], 0) + k
            used = [c for c in per if per[c] > 0]
            pr = lambda cs: {(a, b, c.split('|')[a], c.split('|')[b]) for c in cs for a, b in ((0, 1), (0, 2), (1, 2))}
            arms[key_] = dict(method=meth, iso=iso, seed=seed, clips=[[S.variant[i], k, int(S.st[i])] for i, k in sel], alloc=per,
                              n_comps=len(used), risk_windows=int(sum(k for _, k in sel)),
                              single_cov=len({(d, c.split('|')[d]) for c in used for d in range(3)}) / len({(d, c.split('|')[d]) for c in SP['scope'] for d in range(3)}),
                              pair_cov=len(pr(used)) / len(pr(SP['scope'])))
            assert arms[key_]['risk_windows'] == B
            print(key_.ljust(16), 'comps %2d  single %.2f  pair %.2f  top comp share %.2f' % (len(used), arms[key_]['single_cov'], arms[key_]['pair_cov'], max(per.values()) / B))
    json.dump(dict(seed=seed, B=B, L0=L0N, seg=SEG, quota=quota, quota_isoK=quotas, arms=arms), open(os.path.join(O, 'split_s%d.json' % seed), 'w'), indent=1)


if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
