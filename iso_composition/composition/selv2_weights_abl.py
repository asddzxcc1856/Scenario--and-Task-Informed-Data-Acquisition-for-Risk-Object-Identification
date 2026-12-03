"""ROUND-2 variant (user 11-29: round 2 with visual weights, starting from the plain iso round-1 models): the analysis model is the arm's own
round-1 model SEL_<arm> (not the L0 proxy); objects inside its round-1 training windows D_1 are left out.  python selv2_weights.py <M>_<v>_s<seed>
-> out/selv/weights_R1_<arm>.json (V per composition feeds sel2v_split.py).  Original docstring:
Visual-analysis-guided composition weights W_c^visual (user 11-28 pasted design "Visual Analysis-guided ISO Composition Weighting for
Traditional Data Selection Strategies", stage 1-2).
Model      the round-1 proxy theta_P of each seed (SELP_s<seed>, V-JEPA 2.1 ViT-B + LoRA trained on L0 only: the only round-1 model with a
           trained risk head; the bare pretrained encoder cannot predict risk) -> predictions on the whole risk pool (out/selv/dump_pool.sh,
           rows_cc_vj_SELP_s<seed>_pool).  Objects inside L0 windows (the proxy's own training data) are left out.
Unit       one pool risk object o (clip, object id); y_o = 1 - Risk-IoU_o (failure; mean over its scored frames); x_o = the 13 feat_img
           features (mean over the same frames), standardised ranks z_oj (rank over all pool objects, mean 0, sd 1).
Analysis   ridge regression of y on main effects z_oj and all 78 pairwise interactions (z_oj z_ok - mean), with SEPARATE penalties
           lambda_V (main block) and lambda_I (interaction block) chosen jointly by grouped CV over basic scenarios (events) (11-28: one shared
           lambda let the 78 interactions over-fit, CV R2 0.146 < 0.233 main only) -> coefficients b_j, b_jk = the effect of a feature (pair) CONTROLLING for the other features (not a marginal
           correlation; this handles e.g. size and distance moving together).
Mapping    A_{c,j}  = mean_{o in c} b_j z_oj                       (feature-level failure contribution of composition c)
           A_{c,jk} = mean_{o in c} b_jk (z_oj z_ok - mean)        (interaction-level contribution)
           V_c = lambda_V sum_j A_{c,j} + lambda_I sum_{j<k} A_{c,jk},   lambda_V = lambda_I = 1 (alpha_j, beta_jk = the fitted coefficients)
           = how much more failure the model is predicted to have in c BECAUSE OF the visual conditions c contains, relative to the pool
           average; the averaging over c's objects is the P(visual condition | c) weighting of the design.
Weight     W_c = clip(exp(eta z(V_c)), 1/4, 4), mean 1 (eta = 0.5, the same transform as the failure weight F of sel1w / sel2 so that the two
           guidance signals are directly comparable).
    python selv_weights.py <seed>   -> out/selv/weights_s<seed>.json"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ABL = os.environ['ABL']      # ablation tag: dGeo | dMot | dApp | noInt  (user 11-29 visual-feature ablation)
DROP = {'dGeo': ['size', 'dist', 'pos_x', 'pos_y'], 'dMot': ['flow', 'flow_lat', 'traj', 'accel', 'relvel'], 'dApp': ['contrast', 'bright', 'visib', 'visible'], 'noInt': []}[ABL]
ARM = sys.argv[1]                      # e.g. UNC_iso_s0: the ROUND-1 model of this arm (SEL_<arm>) is the analysis model
SEED = int(ARM.rsplit('_s', 1)[1])
sys.argv = sys.argv[:1]                       # cc_status reads argv[1] as the data budget B
import cc_status  # noqa: E402
import feat_img as FI
import sel_split as SS
from sel2_split import ETA, WMAX, WMIN

O = os.path.join(SS.HERE, 'out', 'selv')
F = [f for f in FI.FEATS if f not in DROP]
PAIRS = [] if ABL == 'noInt' else [(a, b) for i, a in enumerate(F) for b in F[i + 1:]]


def pool_objects(seed):
    x = cc_status.rows('rows_cc_vj_SEL_%s_pool' % ARM, ['variant', 'frame', 'obj_id', 'risk', 'risk_iou'])
    x = x[x.risk == 1].rename(columns={'obj_id': 'obj'})
    x['obj'] = x.obj.astype(str)
    # leave out the proxy's own training windows (L0): window i of a clip is labelled at its (i + 2)-th frame
    S = SS.segments()
    pool = '/media/hcis-s25/data/wang/RiskBench/subset_probe_mcr/SEL_POOL_RISK/train/'
    clips = json.load(open(os.path.join(SS.O, 'split_s%d.json' % seed)))['arms'][ARM]['clips']     # D_1 of this arm (incl. its L0)
    bad = set()
    for v, k, st in clips:
        fr = sorted(os.listdir(os.path.join(pool, v, 'rgb_front')))
        for w in range(int(st), int(st) + k):
            bad.add((v, fr[w + 2][:4]))
    x = x[[(v, f) not in bad for v, f in zip(x.variant, x.frame)]]
    return x


def ridge_cv(X, y, groups, nmain, lams=(1, 3, 10, 30, 100, 300, 1000), lamsI=(10, 30, 100, 300, 1000, 3000, 10000, 1e5, 1e6), folds=10):
    """ridge with separate penalties for the main-effect block (first nmain columns, lambda_V) and the interaction block (lambda_I),
    both chosen by grouped CV (user 11-28: interactions alone over-fitted).  lambda_I -> 1e6 = interactions shrunk to ~0."""
    u = np.unique(groups)
    fid = dict(zip(u, np.random.default_rng(0).integers(0, folds, len(u))))
    f = np.array([fid[g] for g in groups])
    Xc = np.column_stack([np.ones(len(y)), X])
    ni = X.shape[1] - nmain

    def pen(lv, li):
        return np.diag(np.r_[0.0, np.full(nmain, lv), np.full(ni, li)])
    best, grid = None, []
    for lv in lams:
        for li in (lamsI if ni else (0,)):
            pred = np.zeros(len(y))
            for k in range(folds):
                tr, te = f != k, f == k
                pred[te] = Xc[te] @ np.linalg.solve(Xc[tr].T @ Xc[tr] + pen(lv, li), Xc[tr].T @ y[tr])
            r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            grid.append((lv, li, r2))
            if best is None or r2 > best[2]:
                best = (lv, li, r2)
    b = np.linalg.solve(Xc.T @ Xc + pen(best[0], best[1]), Xc.T @ y)
    return b, best, grid


def main(seed):
    x = pool_objects(seed)
    feats = FI.compute(x[['variant', 'frame', 'obj']].drop_duplicates())
    fo = feats.merge(x[['variant', 'frame', 'obj']].drop_duplicates(), on=['variant', 'frame', 'obj']).groupby(['variant', 'obj'])[F].mean()
    yo = 1 - x.groupby(['variant', 'obj']).risk_iou.mean()
    S = SS.segments()
    cv = S.drop_duplicates('variant').set_index('variant').c
    rec = pd.read_parquet(os.path.join(cc_status.C.R.A.OUT, 'bpt', 'records.parquet'))
    ev = rec.drop_duplicates('variant').set_index('variant').event
    o = fo.join(yo.rename('y'), how='inner').dropna()
    o = o.reset_index()
    o['c'] = o.variant.map(cv)
    o['event'] = o.variant.map(ev).fillna(o.variant)
    o = o.dropna(subset=['c'])
    Z = np.column_stack([(lambda r: (r - r.mean()) / (r.std() or 1))(rankdata(o[f])) for f in F])
    I = np.column_stack([Z[:, i] * Z[:, j] for i, j in [(F.index(a), F.index(b)) for a, b in PAIRS]]) if PAIRS else np.zeros((len(o), 0))
    I = I - I.mean(0)
    y = o.y.values
    b, (lamV, lamI, r2cv), grid = ridge_cv(np.column_stack([Z, I]), y, o.event.values, len(F))
    bm, bi = b[1:1 + len(F)], b[1 + len(F):]
    _, (_, _, r2main), _ = ridge_cv(Z, y, o.event.values, len(F))
    r2inter_free = max(g[2] for g in grid if g[1] == min(g[1] for g in grid))     # interactions with the weakest penalty (the old single-lambda fit)
    CM, CI = Z * bm, I * bi                                   # per-object contributions
    comps = sorted(S.c.unique())
    A = {}
    for c in comps:
        m = (o.c == c).values
        if not m.any():
            A[c] = dict(n=0, main={f: 0.0 for f in F}, inter=0.0, V=0.0, y=None)
            continue
        A[c] = dict(n=int(m.sum()), main={f: float(CM[m, j].mean()) for j, f in enumerate(F)},
                    inter_top=sorted(((float(CI[m, k].mean()), '%s×%s' % p) for k, p in enumerate(PAIRS)), key=lambda t: -abs(t[0]))[:5],
                    inter=float(CI[m].sum(1).mean()), y=float(y[m].mean()))
        A[c]['V'] = sum(A[c]['main'].values()) + A[c]['inter']
    V = np.array([A[c]['V'] for c in comps])
    z = (V - V.mean()) / (V.std() or 1)
    w = np.clip(np.exp(ETA * z), WMIN, WMAX)
    W = dict(zip(comps, (w / w.mean()).tolist()))
    yc = np.array([A[c]['y'] if A[c]['y'] is not None else np.nan for c in comps])
    ok = ~np.isnan(yc)
    out = dict(seed=seed, n_obj=int(len(o)), lam_V=lamV, lam_I=lamI, r2_cv=r2cv, r2_cv_main_only=r2main, r2_cv_weak_inter=r2inter_free,
               inter_share=float(np.abs(CI.sum(1)).mean() / (np.abs(CM.sum(1)).mean() + np.abs(CI.sum(1)).mean() + 1e-12)),
               coef_main=dict(zip(F, bm.tolist())), coef_inter_top=sorted(((float(v), '%s×%s' % p) for v, p in zip(bi, PAIRS)), key=lambda t: -abs(t[0]))[:15],
               comps=A, V=dict(zip(comps, V.tolist())), W=W, eta=ETA,
               corr_V_vs_raw_failure=float(np.corrcoef(V[ok], yc[ok])[0, 1]))
    os.makedirs(O, exist_ok=True)
    json.dump(out, open(os.path.join(O, 'weights_R1_%s__%s.json' % (ARM, ABL)), 'w'), indent=1)
    print('seed %d objects %d  lambda_V %s lambda_I %s  CV R2 main+inter %.3f (main only %.3f, weakly penalised inter %.3f)  inter share %.2f  W [%.2f, %.2f]  corr(V, raw failure) %.2f' % (
        seed, len(o), lamV, lamI, r2cv, r2main, r2inter_free, out['inter_share'], w.min() / w.mean(), w.max() / w.mean(), out['corr_V_vs_raw_failure']))
    print('largest main effects', sorted(((round(v, 3), f) for f, v in out['coef_main'].items()), key=lambda t: -abs(t[0]))[:6])


if __name__ == '__main__':
    main(SEED)
