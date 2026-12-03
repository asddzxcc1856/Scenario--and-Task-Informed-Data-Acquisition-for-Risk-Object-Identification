"""Compositional structure of the learned features (user 2026-11-08), method of
    Uselis, Dittadi, Oh. "Does Data Scaling Lead to Visual Compositional Generalization?" ICML 2025 (PMLR 267)
applied to CRTP's scenario representation.  Concepts = ISO 34504 core dimensions (diversity.CORE), taken in pairs (C1, C2);
representation f(x) = [h_ego; h_risk] of a record (variant x GT risk object, frame mean; zs_probe.zs_records); records single-valued
in both dimensions; values with >= MIN_EV training events.  A combination c = (c1, c2) is SEEN if it occurs in the training records
(S_train), UNSEEN otherwise (only in test events) -- the paper's ID / OOD split, here given by the data, not designed.

Paper metrics (section 3), per concept pair:
  decodability    linear probe per concept (standardised logistic regression), fitted on training records, balanced accuracy on
                  the test records, separately on seen and unseen combinations (the paper's ID / OOD accuracy)
  linearity       Definition 3.2 (Trager et al. 2023): combination means u_c ~ mu + u_c1 + u_c2.  Factors u fitted by least squares on
                  the TRAINING combination means (one vector per seen combination, sum-to-zero per concept).
                  R2 = 1 - sum_c ||ubar_c - (mu + u_c1 + u_c2)||^2 / sum_c ||ubar_c - ubar||^2 on
                    train   the seen combinations themselves (chance level (n1 + n2 - 2) / (m - 1) for m combinations: a free fit)
                    unseen  TEST means of unseen combinations predicted from training factors (compositional prediction of the
                            representation; no free parameters)
                    seen    TEST means of seen combinations, additive prediction vs. memorised training mean (ceiling)
  orthogonality   mean |cos(u_c1, u_c2)| over value pairs
  factored        Proposition 4.1 classifier: project f(x) - mu onto span{u}; predict the grid combination (any c1 x c2, seen or
                  not) with the nearest mu + u_c1 + u_c2; accuracy per concept on seen / unseen test records
Per combination (cell): seen?, events, test records, probe accuracy of both concepts and joint (both right), Risk-IoU (zs_probe.metrics)
  -> which compositions the model represents (and handles) and which it does not.
    python zs_factor.py F463 rb__r2x_tyF463last_gt      -> out/zs/<N>_factor.json"""
import itertools
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from diversity import CORE, OUT, load
from zs_probe import metrics, zs_records

MIN_EV = 3
MIN_TE = 2                                  # test events a combination needs to enter the test R2


def factors(M, a, b, na, nb):
    """least-squares mu, U_a (na, d), U_b (nb, d) for rows M[j] ~ mu + U_a[a[j]] + U_b[b[j]], sum-to-zero per concept"""
    # effect coding: value k < n-1 -> e_k, value n-1 -> -1 vector
    def code(idx, n):
        E = np.zeros((len(idx), n - 1))
        for j, k in enumerate(idx):
            if k < n - 1:
                E[j, k] = 1
            else:
                E[j, :] = -1
        return E
    A = np.hstack([np.ones((len(a), 1)), code(a, na), code(b, nb)])
    W, *_ = np.linalg.lstsq(A, M, rcond=None)
    mu = W[0]
    Ua = np.vstack([W[1:na], -W[1:na].sum(0, keepdims=True)])
    Ub = np.vstack([W[na:na + nb - 1], -W[na:na + nb - 1].sum(0, keepdims=True)])
    return mu, Ua, Ub


def r2(T, P):
    """R2 of the predicted combination means P for the observed T, each centred on its own mean (11-08: the test events as a whole
    are offset from the training events; without centring that offset alone makes every R2 negative, even the memorised ceiling)"""
    if len(T) < 2:
        return None
    T, P = T - T.mean(0), P - P.mean(0)
    return float(1 - ((T - P) ** 2).sum() / (T ** 2).sum())


def main(n, it):
    Z = zs_records(n)
    d = load(it)
    d = d[[(v, int(o)) in Z for v, o in zip(d.variant, d.obj)]].reset_index(drop=True)
    M = metrics(n)
    out = dict(model=n, it=it, pairs=[])
    for A, B in itertools.combinations(CORE, 2):
        one = d[[len(v.get(A, ())) == 1 and len(v.get(B, ())) == 1 for v in d.v]]
        va = np.array([v[A][0] for v in one.v]); vb = np.array([v[B][0] for v in one.v])
        tr = (one.split == 'train').values
        ka = sorted(x for x in set(va[tr]) if one.event[tr & (va == x)].nunique() >= MIN_EV)
        kb = sorted(x for x in set(vb[tr]) if one.event[tr & (vb == x)].nunique() >= MIN_EV)
        m = np.isin(va, ka) & np.isin(vb, kb)
        one, va, vb, tr = one[m], va[m], vb[m], tr[m]
        te = ~tr
        if len(ka) < 2 or len(kb) < 2 or te.sum() == 0:
            continue
        X = np.stack([np.concatenate([Z[(a, int(b))]['h_ego'], Z[(a, int(b))]['h_risk']]) for a, b in zip(one.variant, one.obj)]).astype(np.float64)
        ia = np.array([ka.index(x) for x in va]); ib = np.array([kb.index(x) for x in vb])
        cell = ia * len(kb) + ib
        ev = one.event.values
        seen = set(cell[tr])
        sn = np.array([c in seen for c in cell])
        # ---- decodability (probe per concept) on seen / unseen test records
        P = {}
        for nm, y in (('a', ia), ('b', ib)):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)).fit(X[tr], y[tr])
            P[nm] = clf.predict(X) == y
        bal = lambda ok, y, msk: float(np.mean([ok[msk & (y == k)].mean() for k in set(y[msk])])) if msk.any() else None
        # ---- linear factorisation (Definition 3.2) on training combination means
        cs = sorted(seen)
        Mtr = np.stack([X[tr & (cell == c)].mean(0) for c in cs])
        mu, Ua, Ub = factors(Mtr, [c // len(kb) for c in cs], [c % len(kb) for c in cs], len(ka), len(kb))
        pred = lambda c: mu + Ua[c // len(kb)] + Ub[c % len(kb)]
        r2_train = r2(Mtr, np.stack([pred(c) for c in cs]))
        chance = (len(ka) + len(kb) - 2) / (len(cs) - 1) if len(cs) > 1 else None
        # 11-08: features vary with far more than the two concepts (scenario specifics, other conditions) and cells hold few events, so
        # raw 1024-d test means are noise dominated (even the memorised ceiling had R2 < 0).  R2 is measured in the between-combination
        # subspace (PCA of the training combination means, m - 1 dims) and on test cells with >= MIN_TE events.
        Pc = np.linalg.svd(Mtr - Mtr.mean(0), full_matrices=False)[2][:max(len(cs) - 1, 1)].T
        prj = lambda V: (V - Mtr.mean(0)) @ Pc
        evc = lambda c: len(set(ev[te & (cell == c)]))
        cu = sorted(c for c in set(cell[te & ~sn]) if evc(c) >= MIN_TE); cse = sorted(c for c in set(cell[te & sn]) if evc(c) >= MIN_TE)
        Tu = np.stack([X[te & (cell == c)].mean(0) for c in cu]) if cu else np.zeros((0, X.shape[1]))
        Ts = np.stack([X[te & (cell == c)].mean(0) for c in cse]) if cse else np.zeros((0, X.shape[1]))
        r2_unseen = r2(prj(Tu), prj(np.stack([pred(c) for c in cu]))) if len(cu) > 1 else None
        r2_seen_add = r2(prj(Ts), prj(np.stack([pred(c) for c in cse]))) if len(cse) > 1 else None
        r2_seen_mem = r2(prj(Ts), prj(np.stack([Mtr[cs.index(c)] for c in cse]))) if len(cse) > 1 else None
        cosv = [abs(float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))) for u in Ua for v in Ub]
        # ---- Proposition 4.1 factored classifier: nearest mu + u_a + u_b over the full grid, in span{u}
        Q, _ = np.linalg.qr(np.vstack([Ua, Ub]).T)
        G = np.array([[(Ua[i] + Ub[j]) @ Q for j in range(len(kb))] for i in range(len(ka))])      # (na, nb, r)
        Y = (X - mu) @ Q
        dist = ((Y[:, None, None, :] - G[None]) ** 2).sum(-1).reshape(len(X), -1)
        best = dist.argmin(1)
        fa, fb = best // len(kb) == ia, best % len(kb) == ib
        # ---- per combination
        cells = []
        for c in sorted(set(cell)):
            mk = cell == c
            t = te & mk
            rec = list(zip(one.variant[t], one.obj[t].astype(int)))
            ri = [M['riou'].get(k) for k in rec if k in M.index]
            cells.append(dict(a=ka[c // len(kb)], b=kb[c % len(kb)], seen=bool(c in seen),
                              train_events=int(len(set(ev[tr & mk]))), test_events=int(len(set(ev[t]))), test_records=int(t.sum()),
                              probe_a=float(P['a'][t].mean()) if t.any() else None, probe_b=float(P['b'][t].mean()) if t.any() else None,
                              joint=float((P['a'] & P['b'])[t].mean()) if t.any() else None,
                              fact_joint=float((fa & fb)[t].mean()) if t.any() else None,
                              riou=float(np.nanmean(ri)) if ri else None))
        res = dict(A=A, B=B, values_a=ka, values_b=kb, n_seen=len(seen), n_grid=len(ka) * len(kb),
                   n_unseen_test=len(cu), records_test_seen=int((te & sn).sum()), records_test_unseen=int((te & ~sn).sum()),
                   probe=dict(a_seen=bal(P['a'], ia, te & sn), a_unseen=bal(P['a'], ia, te & ~sn),
                              b_seen=bal(P['b'], ib, te & sn), b_unseen=bal(P['b'], ib, te & ~sn),
                              joint_seen=float((P['a'] & P['b'])[te & sn].mean()) if (te & sn).any() else None,
                              joint_unseen=float((P['a'] & P['b'])[te & ~sn].mean()) if (te & ~sn).any() else None,
                              chance_a=1 / len(ka), chance_b=1 / len(kb)),
                   factored=dict(a_seen=bal(fa, ia, te & sn), a_unseen=bal(fa, ia, te & ~sn),
                                 b_seen=bal(fb, ib, te & sn), b_unseen=bal(fb, ib, te & ~sn)),
                   linearity=dict(r2_train=r2_train, r2_train_chance=chance, r2_test_seen_additive=r2_seen_add,
                                  r2_test_seen_memorised=r2_seen_mem, r2_test_unseen=r2_unseen),
                   orthogonality=float(np.mean(cosv)), cells=cells)
        out['pairs'].append(res)
        f = lambda x: '  – ' if x is None else '%.2f' % x
        print('%-28s x %-28s seen %2d/%2d unseen-test %2d | probe A %s/%s B %s/%s joint %s/%s | R2 tr %s (ch %s) seen add %s mem %s unseen %s | cos %.2f' % (
            A.split('>')[-1].strip()[:28], B.split('>')[-1].strip()[:28], len(seen), len(ka) * len(kb), len(cu),
            f(res['probe']['a_seen']), f(res['probe']['a_unseen']), f(res['probe']['b_seen']), f(res['probe']['b_unseen']),
            f(res['probe']['joint_seen']), f(res['probe']['joint_unseen']), f(r2_train), f(chance), f(r2_seen_add), f(r2_seen_mem), f(r2_unseen),
            res['orthogonality']))
    json.dump(out, open(os.path.join(OUT, 'zs', '%s_factor.json' % n), 'w'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main(*sys.argv[1:3])
