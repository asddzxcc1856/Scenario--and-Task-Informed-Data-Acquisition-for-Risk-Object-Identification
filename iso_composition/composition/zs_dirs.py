"""Ablation directions for the Risk-IoU 'learned / not learned' test (user 2026-11-08: decide 學到／沒學到 by Risk-IoU, via ablation).
Per ISO dimension that has a layer-1 probe (out/zs/<N>_layer1.json, main feature z = [h_ego; h_risk], frame means), on the probe's
TRAINING records and values: class-mean differences m_c = mean(z | c) - mean(z), separately for the ego block (first 512) and the
risk block (last 512); orthonormal bases Q_ego, Q_risk (rank K-1) span them.  Removing the condition = mean-ablation
h' = h - Q Q^T (h - mu) (ego node with Q_ego, every object node with Q_risk, mu = training mean).
11-08: the probe's own read-out directions W / sigma were tried first and rejected: they sit on near-constant units, the edit is
|dh| ~ 0.003 (|h| ~ 20) and nothing downstream moves.  Class-mean removal moves |dh| ~ 1-2 and drops the refitted probe to chance
(auc_after, test events; stored for the record).
Control: NRND event-level label permutations (same values, same group sizes per event), same construction -> same rank,
directions from the data's own variance, but no condition.
    python zs_dirs.py F463 rb__r2x_tyF463last_gt      -> out/zs/<N>_dirs.npz  (read by phase1/p1_ablate.py)"""
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from diversity import OUT, load
from zs_probe import zs_records

NRND = 19                                    # permutation test: smallest attainable p = 1 / (NRND + 1) = 0.05


def basis(U):
    """orthonormal basis (512, r) of the row space of U (k, 512)"""
    u, s, _ = np.linalg.svd(U.T, full_matrices=False)
    return u[:, s > 1e-8 * s.max()] if s.size and s.max() > 0 else u[:, :0]


def means_basis(X, y, keep):
    """per block (ego, risk): orthonormal basis of the class-mean differences"""
    out = []
    for sl in (slice(0, 512), slice(512, 1024)):
        M = np.stack([X[y == c, sl].mean(0) - X[:, sl].mean(0) for c in keep])
        out.append(basis(M))
    return out


def ablate(X, Qe, Qr, mu):
    X = X.copy()
    X[:, :512] -= ((X[:, :512] - mu[:512]) @ Qe) @ Qe.T
    X[:, 512:] -= ((X[:, 512:] - mu[512:]) @ Qr) @ Qr.T
    return X


def probe_auc(Xtr, ytr, Xte, yte, C, keep):
    c = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(Xtr, ytr)
    P = c.predict_proba(Xte); cl = list(c.classes_)
    return float(np.mean([roc_auc_score(yte == x, P[:, cl.index(x)]) for x in keep]))


def main(n, it):
    J = json.load(open(os.path.join(OUT, 'zs', '%s_layer1.json' % n)))
    Z = zs_records(n)
    d = load(it)
    d = d[[(v, int(o)) in Z for v, o in zip(d.variant, d.obj)]].reset_index(drop=True)
    rng = np.random.default_rng(0)
    out, dims = {}, []
    for D in J['dims']:
        pm = D['probe'].get('ego+risk')
        if not pm:
            continue
        keep = sorted(r['value'] for r in D['values'] if 'ego+risk' in r.get('auc', {}))
        dim = D['dim']
        one = d[[len(v.get(dim, ())) == 1 for v in d.v]]
        val = np.array([v[dim][0] for v in one.v])
        k = np.isin(val, keep)
        X = np.stack([np.concatenate([Z[(a, int(b))]['h_ego'], Z[(a, int(b))]['h_risk']]) for a, b in zip(one.variant[k], one.obj[k])])
        y, ev, tr = val[k], one.event.values[k], (one.split == 'train').values[k]
        mu = X[tr].mean(0)
        Qe, Qr = means_basis(X[tr], y[tr], keep)
        i = len(dims); dims.append(dim)
        out['Qe%d' % i], out['Qr%d' % i] = Qe.astype(np.float32), Qr.astype(np.float32)
        out['me%d' % i], out['mr%d' % i] = mu[:512].astype(np.float32), mu[512:].astype(np.float32)
        before = probe_auc(X[tr], y[tr], X[~tr], y[~tr], pm['C'], keep)
        Xa = ablate(X, Qe, Qr, mu)
        after = probe_auc(Xa[tr], y[tr], Xa[~tr], y[~tr], pm['C'], keep)
        dh = float(np.linalg.norm(Xa - X, axis=1).mean())
        ue = np.unique(ev[tr]); lab = {e: y[tr][ev[tr] == e][0] for e in ue}
        for j in range(NRND):
            perm = dict(zip(ue, rng.permutation([lab[e] for e in ue])))
            yp = np.array([perm[e] for e in ev[tr]])
            Re, Rr = means_basis(X[tr], yp, [c for c in keep if (yp == c).any()])
            out['Re%d_%d' % (i, j)], out['Rr%d_%d' % (i, j)] = Re.astype(np.float32), Rr.astype(np.float32)
        out['info%d' % i] = np.array([before, after, dh, float(np.linalg.norm(ablate(X, Re, Rr, mu) - X, axis=1).mean())])
        print('%-60s values %d rank %d/%d | probe auc %.2f -> %.2f | |dh| %.2f (control %.2f)' % (dim[-60:], len(keep), Qe.shape[1], Qr.shape[1], *out['info%d' % i]))
    np.savez(os.path.join(OUT, 'zs', '%s_dirs.npz' % n), dims=np.array(dims), nrnd=NRND, **out)


if __name__ == '__main__':
    main(*sys.argv[1:3])
