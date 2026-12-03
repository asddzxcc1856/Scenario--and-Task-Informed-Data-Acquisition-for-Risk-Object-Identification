"""有表示 x 有使用 matrix (user 2026-11-09: 'Z_S 證明出的 有表示有被使用 / 有表示沒有使用 / 沒有表示 的矩陣').
Per model x ISO condition value, two tests on the scenario representation Z_S = [h_ego; h_risk]:
  represented  layer-1 probe (zs_probe.py, <N>_layer1.json): the value is linearly decodable from Z_S on the TEST events
               (one-vs-rest AUROC >= 0.75 and above its label-permutation null); per block AUROC h_ego / h_risk shown beside
  used         intervention on Z_S at the model's own head (amnesic probing, Elazar et al. TACL 2021): remove the condition's subspace
               span{u_c} (zs_dirs.py: class-mean differences of the dimension, rank K-1) from every risk object's LSTM state,
               h' = h - Q Q^T (h - mu), and recompute the model's outputs exactly from h' -- out_layer (Linear 512->128 no bias, ReLU)
               with the object's own attention weight a (a = <x, r> / <r, r>, x the dumped pre-head vector, r = ReLU(W_out h)), then
               score head (8 sigmoids) and risk-type head (softmax over collision / interactive / obstacle).
               effect(c) = mean over the TEST records with c of || mean_frames (o(h') - o(h)) ||_RMS over the 11 outputs (probability units)
               control: the same with each of the 19 label-permuted subspaces of the same rank (zs_dirs.py Rr) -> p = (1 + #ctrl >= effect) / 20
               used = p <= 0.05 (the condition's directions move the prediction more than condition-free directions of the same size)
               The ego block is not edited: h_ego reaches the outputs only through one attention scalar shared by all objects
               (zs_vectors.py: shift <= 0.007), so information only in h_ego cannot be used to tell which object is risky.
States: 有表示、有使用 / 有表示、沒使用 / 沒有表示 (/ 沒有表示、但有使用 when the probe misses what the head reads) / 無法判定 (no probe)
    python zs_use.py            -> out/zs/use_all.json (all models with <N>_dirs.npz and <N>_layer1.json)"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from diversity import clean, load
from learning_map import it_of
from zs_invariance import DEGEN, ORDER, ZS
from zs_probe import P1

PH1 = P1[:-len('/out')]
TYPES_IDX = [3, 2, 0]                               # p1_common.IDX_TO_CLS = {0: OBS, 1: OCC, 2: I, 3: C} -> C, I, OBS


def weights(name):
    sys.path.insert(0, PH1)
    import p1_common as P
    m, _ = P.load_model(name, 'cpu')
    g = lambda t: t.detach().cpu().numpy().astype(np.float64)
    assert len([l for l in m.out_layer if hasattr(l, 'weight')]) == 1, m.out_layer
    return dict(W=g(m.out_layer[0].weight), Ws=g(m.score_head.weight), bs=g(m.score_head.bias) if m.score_head.bias is not None else 0,
                Wt=g(m.risk_type_head.weight), bt=g(m.risk_type_head.bias) if m.risk_type_head.bias is not None else 0)


def frames(n):
    """test (conf) frames of GT risk objects: key, h_risk, x_risk"""
    K, H, X = [], [], []
    for f in sorted(glob.glob(os.path.join(P1, 'rows_zs_%s_conf' % n, 'chunk_*.parquet'))):
        r = pd.read_parquet(f, columns=['variant', 'obj_id'])
        z = np.load(f[:-8] + '.zs.npz')
        h = np.where(z['has'])[0]
        sel = slice(None) if 'idx' in z.files else h
        hr, xr = z['h_risk'][sel].astype(np.float64), z['x_risk'][sel].astype(np.float64)
        K += [(r.variant.iat[i], int(r.obj_id.iat[i])) for i in h]; H.append(hr); X.append(xr)
    return K, np.concatenate(H), np.concatenate(X)


def outputs(Wt, h, a):
    x = np.maximum(0, (a[:, None] * h) @ Wt['W'].T)
    s = 1 / (1 + np.exp(-(x @ Wt['Ws'].T + Wt['bs'])))
    t = (x @ Wt['Wt'].T + Wt['bt'])[:, TYPES_IDX]
    t = np.exp(t - t.max(1, keepdims=True)); t /= t.sum(1, keepdims=True)
    return np.hstack([s, t])


def model(n):
    Wt = weights(it_of(n)[4:])
    K, H, X = frames(n)
    r = np.maximum(0, H @ Wt['W'].T)
    a = (X * r).sum(1) / np.maximum((r * r).sum(1), 1e-12)
    err = np.abs(np.maximum(0, (a[:, None] * H) @ Wt['W'].T) - X).max() / (np.abs(X).max() + 1e-12)
    O = outputs(Wt, H, a)
    keys = pd.Series(K)
    rec = pd.factorize(keys)[0]
    nrec = rec.max() + 1
    rmean = lambda V: np.stack([np.bincount(rec, V[:, j], nrec) for j in range(V.shape[1])], 1) / np.bincount(rec)[:, None]
    ukeys = list(pd.unique(keys))
    d = load(it_of(n)); d = d[d.split == 'test']
    vmap = {(v, int(o)): vv for v, o, vv in zip(d.variant, d.obj, d.v)}
    L = json.load(open(os.path.join(ZS, '%s_layer1.json' % n)))
    Ld = {D['dim']: D for D in L['dims']}
    Z = np.load(os.path.join(ZS, '%s_dirs.npz' % n), allow_pickle=True)
    out = []
    for i, D in enumerate(Z['dims']):
        D = str(D)
        if D not in Ld:
            continue
        def eff(Q, mu):
            Hp = H - ((H - mu) @ Q) @ Q.T
            return rmean(outputs(Wt, Hp, a) - O)                  # per record mean change of the 11 outputs
        E0 = eff(Z['Qr%d' % i], Z['mr%d' % i])
        Ec = [eff(Z['Rr%d_%d' % (i, k)], Z['mr%d' % i]) for k in range(int(Z['nrnd']))]
        for r_ in Ld[D]['values']:
            v = r_['value']
            m = np.array([len(vmap.get(k, {}).get(D, ())) == 1 and tuple(vmap[k][D])[0] == v for k in ukeys])
            if m.sum() == 0:
                continue
            rms = lambda E: float(np.mean(np.sqrt((E[m] ** 2).mean(1))))
            e0, ec = rms(E0), [rms(E) for E in Ec]
            p = (1 + sum(x >= e0 for x in ec)) / (len(ec) + 1)
            auc = r_.get('auc') or {}
            out.append(dict(dim=D, value=v, rep=r_.get('rep'), auc={b: (auc.get(b) or [None])[0] for b in ('ego+risk', 'h_ego', 'h_risk')},
                            null95=r_.get('null95'), effect=e0, ctrl_med=float(np.median(ec)), ctrl_max=float(np.max(ec)), p=float(p),
                            used=bool(p <= 0.05), n_rec=int(m.sum()), test_events=r_.get('test_events'), abl=r_.get('learned'),
                            riou=(r_.get('riou') or [None])[0]))
    print(n, 'attention recovery rel. err %.1e' % err, len(out), 'values,', sum(o['used'] for o in out), 'used,',
          sum(bool(o['rep']) for o in out), 'represented')
    return out


def main():
    res, models = {}, []
    for n in ORDER:
        fi = os.path.join(ZS, '%s_invariance.json' % n)
        if not (os.path.exists(os.path.join(ZS, '%s_dirs.npz' % n)) and os.path.exists(fi)):
            continue
        degen = (json.load(open(fi)).get('explain') or {}).get('riou_test', 0) < DEGEN
        models.append(dict(model=n, degenerate=degen))
        res[n] = model(n)
    json.dump(clean(dict(models=models, cells=res)), open(os.path.join(ZS, 'use_all.json'), 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
