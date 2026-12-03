"""Step-by-step explanation of one arm's round-t selection for /iso/selr (user 11-28 "the point is to see HOW it selects").
For arm a and round t (default 2) it rebuilds, from out/sel2/split_R<t>_<a>.json + the scores of the arm's round t-1 model:
  comps   per composition: available windows a_c, L0 windows l_c, round t-1 / round t windows, fail_c, W_{c,t-1}, W_{c,t}, quota q_c
  segs    per segment: composition, windows, the method's criterion under the round t-1 model (and under the round-1 proxy for UNC/LOSS/GRAD),
          windows taken in round t-1 / t, pick order in round t, L0 flag, 2-D PCA of the round t-1 model's features
  flow    windows kept / new / dropped between rounds;  cond: share of each D1 / D2 / D3 value in round t-1 vs t
    python sel2_explain.py <arm> [t] [nol0]   -> out/sel2/explain/R<t>[N]_<arm>.json   (nol0 = the ablation without the L0 replay set)"""
import json
import os
import sys

import numpy as np
import pandas as pd

import sel_split as SS
from sel2_split import O, prev_split, run_name

CRIT = {'UNC': 'entropy', 'LOSS': 'loss', 'GRAD': 'grad'}


def main(arm, t=2, nol0=False):
    meth, ver, s = arm.split('_')
    seed = int(s[1:])
    S = SS.segments()
    tag = 'R%dN' % t if nol0 else 'R%d' % t
    sp = json.load(open(os.path.join(O, 'split_%s_%s.json' % (tag, arm))))
    pclips, _ = prev_split(t, arm)
    sid = {(v, st): i for i, (v, st) in enumerate(zip(S.variant, S.st))}
    seg_of = S.reset_index().rename(columns={'index': 'seg'})
    key = lambda d: d.merge(seg_of.assign(w0=lambda x: x.st), on='variant').query('win >= w0 and win < w0 + n')
    prev = run_name(t - 1, arm)
    P = pd.read_parquet(os.path.join(O, 'score_%s.parquet' % prev))
    X = np.load(os.path.join(O, 'score_%s_feat.npy' % prev)).astype(np.float32)
    P['row'] = np.arange(len(P))
    P = key(P)
    sc = P.groupby('seg')[['entropy', 'loss', 'grad']].mean().reindex(range(len(S)))
    X = X - X[P.row.values].mean(0)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    Z = np.zeros((len(S), X.shape[1]), np.float32)
    for g, r in P.groupby('seg').row:
        Z[g] = X[r.values].mean(0)
    Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
    Zc = Zn - Zn.mean(0)
    u, sv, vt = np.linalg.svd(Zc, full_matrices=False)
    pc = Zc @ vt[:2].T
    ev = (sv[:2] ** 2 / (sv ** 2).sum()).tolist()
    l0 = json.load(open(os.path.join(SS.O, 'l0_s%d.json' % seed)))['l0']
    if nol0:
        l0 = []
    L0 = {i for i, _ in l0}
    take_p, take_n, order = np.zeros(len(S), int), np.zeros(len(S), int), np.full(len(S), -1)
    for v, k, st in pclips:
        take_p[sid[(v, st)]] += k
    for j, (v, k, st) in enumerate(sp['clips']):
        i = sid[(v, st)]
        take_n[i] += k
        if i not in L0:
            order[i] = j - len(l0)
    r1s = None
    if meth in CRIT and t == 2:                      # the round-1 criterion came from the L0 proxy
        Q = key(pd.read_parquet(os.path.join(SS.O, 'proxy_s%d.parquet' % seed)))
        r1s = Q.groupby('seg')[CRIT[meth]].mean().reindex(range(len(S))).values
    kd = (np.min(1 - Zn @ Zn[sorted(L0)].T, axis=1) if L0 else np.linalg.norm(Zc, axis=1)) if meth == 'KCG' else None
    crit = sc[CRIT[meth]].values if meth in CRIT else kd
    segs = []
    for i in range(len(S)):
        d = dict(c=S.c[i], n=int(S.n[i]), p=int(take_p[i]), t=int(take_n[i]), o=int(order[i]), l0=int(i in L0),
                 x=round(float(pc[i, 0]), 4), y=round(float(pc[i, 1]), 4))
        if crit is not None:
            d['s'] = round(float(crit[i]), 5)
        if r1s is not None:
            d['s1'] = round(float(r1s[i]), 5)
        segs.append(d)
    avail = S.groupby('c').n.sum().to_dict()
    comps = {}
    for c in sorted(avail):
        m = (S.c == c).values
        comps[c] = dict(avail=int(avail[c]), l0=int(sum(S.n[i] for i in L0 if S.c[i] == c)), prev=int(take_p[m].sum()), now=int(take_n[m].sum()),
                        fail=sp['fail'][c], W_prev=sp['W_prev'][c], W=sp['W'][c], quota=(sp['quota'] or {}).get(c), dims=c.split('|'),
                        n_seg=int(m.sum()))
    win = lambda cl: {(v, w) for v, n, st in cl for w in range(st, st + n)}
    a, b = win(pclips), win(sp['clips'])
    l0w = win([[S.variant[i], k, int(S.st[i])] for i, k in l0])
    cond = {}
    for d in range(3):
        for c, x in comps.items():
            cond.setdefault(d, {}).setdefault(x['dims'][d], [0, 0])
            cond[d][x['dims'][d]][0] += x['prev']
            cond[d][x['dims'][d]][1] += x['now']
    out = dict(arm=arm, round=t, nol0=bool(nol0), method=meth, version=ver, seed=seed, prev=prev, B=SS.B, L0=SS.L0N, eta=sp['eta'], crit=CRIT.get(meth, 'kdist' if meth == 'KCG' else None),
               pca_var=ev, comps=comps, segs=segs, n_comps_prev=sum(x['prev'] > 0 for x in comps.values()), n_comps=sp['n_comps'],
               flow=dict(l0=len(l0w), kept=len((a & b) - l0w), new=len(b - a), dropped=len(a - b)), overlap_prev=sp['overlap_prev'],
               cond={str(d): v for d, v in cond.items()})
    os.makedirs(os.path.join(O, 'explain'), exist_ok=True)
    f = os.path.join(O, 'explain', '%s_%s.json' % (tag, arm))
    json.dump(out, open(f, 'w'))
    print(f, len(segs), 'segments', out['flow'])


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2, len(sys.argv) > 3 and sys.argv[3] == 'nol0')
