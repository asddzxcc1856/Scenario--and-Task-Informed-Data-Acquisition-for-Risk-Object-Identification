"""All ISO 34504 CONDITION VECTORS of a trained CRTP model, where they live and what the model's own layers can read of them
(user 2026-11-08: '在網頁上顯示所有條件向量，並且告訴我它們在模型的哪裡，然後怎麼被拿來評估' -> /iso/zs/vectors).

Where (Conformal_Risk_Tube_Prediction/model.py GCN_model, p1_common.head):
  frame t: ego   ResNet-50 (partial conv) -> camera_features (1x1 conv 2048->512, BN, ReLU, avg pool) -> 512
           obj j ResNet-50 -> ROI-align (8x8, box j) -> global_img (1x1 conv 2048->512, BN, ReLU, avg pool) -> 512
  LSTMCell(512, 512) shared, run separately per node over T = 3 frames -> h_ego (node 0), h_j (node j)      <- Z_S is taken HERE
  message_passing: e = fc_emb_1(h); logit_j = fc_emb_2([e_ego; e_j]); a = softmax over ego + objects; returns a_j * h_j PER OBJECT
  out_layer Linear(512->128, no bias) + ReLU -> x_j (128) -> score_head (8 horizons, sigmoid) / risk_type_head (4 classes)
  -> conformal threshold q[class] -> risk tube.   So an object's output reads only its own h_j; h_ego enters ONLY through a_j.
Condition vector of value c of dimension D (training records single-valued in D, values with >= MIN_EV training events):
  u_c = mean(z | c) - mean(z),  z = [h_ego; h_risk] frame mean of the record; reported per block u_c^ego, u_c^risk (512 each).
Per vector:
  norm      ||u^ego||, ||u^risk||
  snr       ||u|| / RMS within-value spread of the block, spread = sqrt(mean_i ||z_i - mean(z | c_i)||^2)
            (how far the value's centre sits from the overall mean, in units of the scatter of single records)
  head      what score_head can see of u^risk: linearised at the mean risk state mu (ReLU mask of out_layer at mu),
            J = W_score diag(1[W_out mu > 0]) W_out (8 x 512);  head = ||J u^risk||  (change of the 8 score logits per unit attention)
            align = ||J u|| / (sigma_max(J) ||u||) in [0, 1] (1 = u lies in the head's most-read direction)
  null95    95th percentile of ||u|| when the value's EVENTS are a random group of the same events count (event-level permutation,
            NPERM): rare values get large ||u|| from noise alone; ||u|| > null95 = the centre is really displaced
  attn      what h_ego can do: shifting h_ego by u^ego moves every object's attention logit by the SAME w_a . W_e u and the ego node's
            by (w_a + w_b) . W_e u (fc_emb_2 = [w_a; w_b], fc_emb_1 = W_e) -> only the ego-vs-objects share changes, by
            attn = w_b . W_e u^ego (one scalar for all objects: it cannot say WHICH object is risky)
    python zs_vectors.py F463 rb__r2x_tyF463last_gt r2x_tyF463last_gt   -> out/zs/<N>_vectors.json"""
import json
import os
import sys

import numpy as np

from diversity import OUT, load
from zs_probe import zs_records

P1 = ('/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis'
      '/six_layer/riskbench/phase1')
MIN_EV = 3
NPERM = 100                                  # event-level label permutations for the |u| noise floor


def weights(model_name):
    sys.path.insert(0, P1)
    import p1_common as P
    m, _ = P.load_model(model_name, 'cpu')
    g = lambda t: t.detach().cpu().numpy().astype(np.float64)
    return dict(W_out=g(m.out_layer[0].weight), W_s=g(m.score_head.weight), W_e=g(m.fc_emb_1.weight), w2=g(m.fc_emb_2.weight)[0])


def main(n, it, model_name):
    Z = zs_records(n)
    d = load(it)
    d = d[[(v, int(o)) in Z for v, o in zip(d.variant, d.obj)]].reset_index(drop=True)
    tr = d[d.split == 'train']
    W = weights(model_name)
    Xall = np.stack([np.concatenate([Z[(a, int(b))]['h_ego'], Z[(a, int(b))]['h_risk']]) for a, b in zip(tr.variant, tr.obj)]).astype(np.float64)
    mu_r = Xall[:, 512:].mean(0)
    J = W['W_s'] @ (np.diag((W['W_out'] @ mu_r > 0).astype(float)) @ W['W_out'])          # 8 x 512
    smax = float(np.linalg.svd(J, compute_uv=False)[0])
    wb = W['w2'][512:] @ W['W_e']                                                            # 512: ego-vs-objects attention direction
    dims = sorted({k for v in tr.v for k in v})
    out = dict(model=n, it=it, ckpt=model_name, J_smax=smax, n_train_records=int(len(tr)), dims=[])
    for D in dims:
        one = tr[[len(v.get(D, ())) == 1 for v in tr.v]]
        if not len(one):
            continue
        val = np.array([tuple(v[D])[0] for v in one.v])
        keep = sorted(x for x in set(val) if one.event[val == x].nunique() >= MIN_EV)
        if len(keep) < 2:
            continue
        m = np.isin(val, keep)
        X = np.stack([np.concatenate([Z[(a, int(b))]['h_ego'], Z[(a, int(b))]['h_risk']]) for a, b in zip(one.variant[m], one.obj[m])]).astype(np.float64)
        y = val[m]
        mu = X.mean(0)
        within = np.concatenate([X[y == c] - X[y == c].mean(0) for c in keep])
        spread = {b: float(np.sqrt((within[:, sl] ** 2).sum(1).mean())) for b, sl in (('ego', slice(0, 512)), ('risk', slice(512, 1024)))}
        ev = one.event.values[m]
        ue_, inv = np.unique(ev, return_inverse=True)
        rng = np.random.default_rng(0)
        vals = []
        for c in keep:
            # noise floor: random sets of the same number of events, ||mean - mu|| per block
            k = len(set(ev[y == c])); nul = []
            for _ in range(NPERM):
                pick = np.isin(inv, rng.choice(len(ue_), k, replace=False))
                g = X[pick].mean(0) - mu
                nul.append((np.linalg.norm(g[:512]), np.linalg.norm(g[512:])))
            nul = np.percentile(np.array(nul), 95, axis=0)
            u = X[y == c].mean(0) - mu
            ue, ur = u[:512], u[512:]
            Ju = J @ ur
            vals.append(dict(value=c, train_records=int((y == c).sum()), train_events=int(one.event[m][y == c].nunique()),
                             norm_ego=float(np.linalg.norm(ue)), norm_risk=float(np.linalg.norm(ur)),
                             snr_ego=float(np.linalg.norm(ue) / spread['ego']), snr_risk=float(np.linalg.norm(ur) / spread['risk']),
                             head=float(np.linalg.norm(Ju)), align=float(np.linalg.norm(Ju) / (smax * np.linalg.norm(ur) + 1e-12)),
                             null95_ego=float(nul[0]), null95_risk=float(nul[1]),
                             attn=float(wb @ ue), head_logits=[round(float(x), 4) for x in Ju],
                             u_ego=[round(float(x), 4) for x in ue], u_risk=[round(float(x), 4) for x in ur]))
        out['dims'].append(dict(dim=D, n_records=int(m.sum()), spread_ego=spread['ego'], spread_risk=spread['risk'], values=vals))
        print('%-70s %d values' % (D[:70], len(keep)))
    json.dump(out, open(os.path.join(OUT, 'zs', '%s_vectors.json' % n), 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main(*sys.argv[1:4])
