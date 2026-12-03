"""Amnesic probing with LEACE (user 2026-11-08 'try opensource'): the open-source eraser of
    Belrose et al., "LEACE: Perfect Linear Concept Erasure in Closed Form", NeurIPS 2023 (pip concept-erasure 0.2.4, EleutherAI)
inside the amnesic-probing design of
    Elazar et al., "Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals", TACL 2021
(remove a concept from the representation, measure the task metric -- here Risk-IoU -- against removing condition-free directions).
Replaces zs_dirs.py (own class-mean orthogonal projection) as the source of p1_ablate.py's edits.

Per ISO dimension with a layer-1 probe (out/zs/<N>_layer1.json, records single-valued in it, values with >= 3 train / test events),
on the TRAINING records, separately for the ego block h_ego and the risk block h_risk (512 each; nodes are edited separately in the
model, equal class means in both blocks = equal class means of [h_ego; h_risk] = LEACE's linear guardedness for the probe input):
    abl    LeaceEraser.fit(h, onehot(value))                 x' = x - ((x - b) R^T) L^T, L (512, K), R (K, 512), rank K-1
    prm k  LeaceEraser.fit(h, onehot(event-permuted value))  same machinery, no condition       k = 1..NPRM   (primary control)
    rnd k  Amnesic-probing control: K-1 random orthonormal directions, mean-ablated (L = R = Q, b = training mean)
Three steps, two environments (the package needs Python >= 3.10, CRTP is 3.7):
    CRTP   python zs_leace.py export F463 rb__r2x_tyF463last_gt   -> out/zs/<N>_feat.npz
    venv   .venv_leace/bin/python zs_leace.py fit F463          -> out/zs/<N>_leace.npz  (read by phase1/p1_ablate.py --leace)
    CRTP   python zs_leace.py check F463                         -> info<i> = [probe auc before, after, |dh| abl, prm, rnd]"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ZS = os.path.join(HERE, 'out', 'zs')
NPRM = NRND = 19


def export(n, it):
    from diversity import load
    from zs_probe import zs_records
    J = json.load(open(os.path.join(ZS, '%s_layer1.json' % n)))
    Z = zs_records(n)
    d = load(it)
    d = d[[(v, int(o)) in Z for v, o in zip(d.variant, d.obj)]].reset_index(drop=True)
    out, dims = {}, []
    for D in J['dims']:
        pm = D['probe'].get('ego+risk')
        if not pm:
            continue
        keep = sorted(r['value'] for r in D['values'] if 'ego+risk' in r.get('auc', {}))
        one = d[[len(v.get(D['dim'], ())) == 1 for v in d.v]]
        val = np.array([v[D['dim']][0] for v in one.v]); k = np.isin(val, keep)
        i = len(dims); dims.append(D['dim'])
        out['X%d' % i] = np.stack([np.concatenate([Z[(a, int(b))]['h_ego'], Z[(a, int(b))]['h_risk']])
                                   for a, b in zip(one.variant[k], one.obj[k])]).astype(np.float32)
        out['y%d' % i] = np.array([keep.index(x) for x in val[k]])
        out['ev%d' % i] = one.event.values[k].astype(str)
        out['tr%d' % i] = (one.split == 'train').values[k]
        out['C%d' % i] = pm['C']
    np.savez(os.path.join(ZS, '%s_feat.npz' % n), dims=np.array(dims), **out)
    print(n, 'exported', len(dims), 'dimensions')


def fit(n):
    import torch
    from concept_erasure import LeaceEraser
    F = np.load(os.path.join(ZS, '%s_feat.npz' % n))
    rng = np.random.default_rng(0)
    out = {'dims': F['dims'], 'nprm': NPRM, 'nrnd': NRND}

    def leace(X, y, K):
        e = LeaceEraser.fit(torch.tensor(X, dtype=torch.float64), torch.nn.functional.one_hot(torch.tensor(y), K).double())
        return e.proj_left.numpy(), e.proj_right.numpy(), e.bias.numpy()

    for i in range(len(F['dims'])):
        X, y, ev, tr = F['X%d' % i][F['tr%d' % i]], F['y%d' % i][F['tr%d' % i]], F['ev%d' % i][F['tr%d' % i]], F['tr%d' % i]
        K = int(F['y%d' % i].max()) + 1
        for b, sl in (('e', slice(0, 512)), ('r', slice(512, 1024))):
            out['abl%d%sL' % (i, b)], out['abl%d%sR' % (i, b)], out['abl%d%sb' % (i, b)] = leace(X[:, sl], y, K)
        ue = np.unique(ev); lab = {e: y[ev == e][0] for e in ue}
        for k in range(NPRM):
            perm = dict(zip(ue, rng.permutation([lab[e] for e in ue])))
            yp = np.array([perm[e] for e in ev])
            for b, sl in (('e', slice(0, 512)), ('r', slice(512, 1024))):
                out['prm%d_%d%sL' % (i, k, b)], out['prm%d_%d%sR' % (i, k, b)], out['prm%d_%d%sb' % (i, k, b)] = leace(X[:, sl], yp, K)
        r = K - 1                                                    # LEACE's rank (one-hot Z, centred: K - 1)
        for k in range(NRND):
            for b, sl in (('e', slice(0, 512)), ('r', slice(512, 1024))):
                Q, _ = np.linalg.qr(rng.standard_normal((512, r)))
                out['rnd%d_%d%sL' % (i, k, b)], out['rnd%d_%d%sR' % (i, k, b)] = Q, Q.T      # package layout: L (d, r), R (r, d)
                out['rnd%d_%d%sb' % (i, k, b)] = X[:, sl].mean(0)
        print('%-60s K %d rank %d' % (F['dims'][i][-60:], K, r))
    np.savez(os.path.join(ZS, '%s_leace.npz' % n), **{k: v           # float64: float32 rounding of the whitening shows up after the probe's standardisation
                                                     for k, v in out.items()})


def erase(X, D, c):
    X = X.copy()
    for b, sl in (('e', slice(0, 512)), ('r', slice(512, 1024))):
        L, R, bb = D[c + b + 'L'], D[c + b + 'R'], D[c + b + 'b']
        X[:, sl] -= ((X[:, sl] - bb) @ R.T) @ L.T                    # LeaceEraser.__call__: x - ((x - b) R^H) L^H
    return X


def check(n):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    F = np.load(os.path.join(ZS, '%s_feat.npz' % n)); D = dict(np.load(os.path.join(ZS, '%s_leace.npz' % n)))

    def auc(X, y, tr, C):
        c = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[tr], y[tr])
        P = c.predict_proba(X[~tr]); cl = list(c.classes_)
        return float(np.mean([roc_auc_score(y[~tr] == x, P[:, cl.index(x)]) for x in cl if 0 < (y[~tr] == x).sum() < (~tr).sum()]))

    for i in range(len(F['dims'])):
        X, y, tr, C = F['X%d' % i], F['y%d' % i], F['tr%d' % i], float(F['C%d' % i])
        Xa = erase(X, D, 'abl%d' % i)
        dh = lambda c: float(np.mean([np.linalg.norm(erase(X, D, c % k) - X, axis=1).mean() for k in range(3)]))
        D['info%d' % i] = np.array([auc(X, y, tr, C), auc(Xa, y, tr, C), float(np.linalg.norm(Xa - X, axis=1).mean()),
                                    dh('prm%d_%%d' % i), dh('rnd%d_%%d' % i)])
        print('%-60s probe auc %.2f -> %.2f | |dh| leace %.2f  permuted-leace %.2f  random %.2f' % (F['dims'][i][-60:], *D['info%d' % i]))
    np.savez(os.path.join(ZS, '%s_leace.npz' % n), **D)


if __name__ == '__main__':
    {'export': lambda: export(*sys.argv[2:4]), 'fit': lambda: fit(sys.argv[2]), 'check': lambda: check(sys.argv[2])}[sys.argv[1]]()
