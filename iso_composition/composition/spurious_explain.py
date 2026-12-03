"""What did the model learn INSTEAD for each spurious condition, and what should it have learned?  (user 2026-11-09:
'我比較需要知道的是虛假特徵是學到了什麼，原本應該學到什麼')

For a condition value c judged 虛假特徵 (zs_invariance two-class verdict: on unseen test events the model's c-specific prediction is
significantly off the truth):
  should   what the truth does under c on the test events: P(risk type = collision / interactive / obstacle) and the risk-tube fraction
           (share of the 8 horizons marked risky), against all test records -- the risk effect of c the model should reproduce
  learned  what the model predicts under c: the same four numbers from its outputs (type softmax, mean score)
  cue      which simple rule the model's predictions under c look like.  For every candidate cue g (each ISO dimension = 'risk follows
           the value of g'; box geometry (only when the dump has boxes for risk rows; the current zs dumps do not); 'none' = the overall training mean) the rule f_g(x) = training-record mean of the truth given
           x's value of g.  On the test records with c:
             fit_model(g) = RMS(prediction - f_g)   how closely the model behaves like rule g
             fit_truth(g) = RMS(truth - f_g)        how well rule g would have been right
           learned cue = argmin fit_model (the model acts like it uses g); should cue = argmin fit_truth over the cues (normally c's own
           dimension).  A learned cue that is not c's dimension = the model predicts c-records from another signal (a shortcut).
Global: surrogate ridge regressions of the model's outputs and of the truth on all cues, on the TEST records (event-grouped 5-fold CV),
group importance = R2 drop when the group is left out -> which signals drive the model vs which drive the truth.
    python spurious_explain.py         -> out/zs/spurious_explain.json (non-degenerate models)"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from diversity import clean
from learning_map import it_of
from zs_invariance import BOX, DEGEN, G, MIN_EV, ORDER, PT, S, YT, ZS, records

TARGETS = ['碰撞', '互動', '障礙物', '風險管比例']
BOXCUE = '物件框大小／位置'


def targets(d):
    y = np.c_[d[YT].values, d[G].values.mean(1)]
    p = np.c_[d[PT].values, d[S].values.mean(1)]
    return y.astype(float), p.astype(float)


def cues(d, tr):
    """{cue name: per-record list of keys} ; ISO dimensions with >= 2 values of >= MIN_EV training events, plus box geometry bins"""
    out = {}
    for D in sorted({k for v in d.v for k in v}):
        vals = pd.Series([x for v, e in zip(d.v[tr], d.event[tr]) for x in v.get(D, ())])
        evs = pd.Series([e for v, e in zip(d.v[tr], d.event[tr]) for x in v.get(D, ())])
        ok = set(vals[evs.groupby(vals.values).transform('nunique').values >= MIN_EV]) if len(vals) else set()
        if len(ok) >= 2:
            out[D] = [[x for x in v.get(D, ()) if x in ok] for v in d.v]
    if not np.isfinite(d[BOX].values).all(1).any():         # the risk rows of the zs dumps carry no box (only non-risk rows do)
        return out
    w, h = (d.bx2 - d.bx1).clip(lower=0), (d.by2 - d.by1).clip(lower=0)
    sa, bot = np.sqrt(w * h), d.by2
    qa = np.quantile(sa[tr], [.2, .4, .6, .8]); qb = np.quantile(bot[tr], [.2, .4, .6, .8])
    out[BOXCUE] = [['a%d_b%d' % (np.searchsorted(qa, a), np.searchsorted(qb, b))] for a, b in zip(sa, bot)]
    return out


def rule(keys, y, tr):
    """f_g: training mean of y per key (multi-valued records: mean over their keys; no key -> overall mean)"""
    acc = {}
    for ks, yy in zip([keys[i] for i in np.where(tr)[0]], y[tr]):
        for k in ks:
            acc.setdefault(k, []).append(yy)
    mu = {k: np.mean(v, 0) for k, v in acc.items()}
    g = y[tr].mean(0)
    return np.stack([np.mean([mu[k] for k in ks if k in mu], 0) if any(k in mu for k in ks) else g for ks in keys])


def onehot(keys):
    u = sorted({k for ks in keys for k in ks}); ix = {k: i for i, k in enumerate(u)}
    X = np.zeros((len(keys), len(u)))
    for i, ks in enumerate(keys):
        for k in ks:
            X[i, ix[k]] = 1
    return X


def model(n):
    I = json.load(open(os.path.join(ZS, '%s_invariance.json' % n)))
    d = records(n, it_of(n))
    tr, te = (d.split == 'train').values, (d.split == 'test').values
    y, p = targets(d)
    C = cues(d, tr)
    R = {g: rule(k, y, tr) for g, k in C.items()}
    R['無（整體平均）'] = np.repeat(y[tr].mean(0)[None], len(d), 0)
    # global surrogate: which cues drive the model's outputs vs the truth (test R2, group drop)
    Xg = {g: onehot(k) for g, k in C.items()}

    # described on the TEST records (what the model does on new events), event-grouped 5-fold CV so no event is fitted and scored
    from sklearn.model_selection import GroupKFold, cross_val_predict
    ev = d.event.values[te]

    def r2(Y, groups):
        X = np.hstack([Xg[g] for g in groups])[te]
        f = cross_val_predict(Ridge(alpha=3.0), X, Y[te], groups=ev, cv=GroupKFold(5))
        return float(1 - ((Y[te] - f) ** 2).sum() / ((Y[te] - Y[te].mean(0)) ** 2).sum())
    allg = list(C)
    full = {'model': r2(p, allg), 'truth': r2(y, allg)}
    imp = {g: {'model': full['model'] - r2(p, [h for h in allg if h != g]), 'truth': full['truth'] - r2(y, [h for h in allg if h != g])} for g in allg}
    out = dict(model=n, full=full, importance=imp, values=[])
    rms = lambda a: float(np.sqrt(np.mean(a ** 2)))
    for D in I['dims']:
        for r in D['values']:
            if not r.get('test'):
                continue
            m = te & np.array([len(v.get(D['dim'], ())) == 1 and tuple(v[D['dim']])[0] == r['value'] for v in d.v])
            if m.sum() < 3:
                continue
            fm = {g: rms(p[m] - f[m]) for g, f in R.items()}
            ft = {g: rms(y[m] - f[m]) for g, f in R.items()}
            out['values'].append(dict(dim=D['dim'], value=r['value'], verdict=r['verdict'], verdict_p=r.get('verdict_p'), sub=r.get('sub'),
                                      n=int(m.sum()), n_ev=int(d.event[m].nunique()),
                                      truth=y[m].mean(0).tolist(), pred=p[m].mean(0).tolist(), truth_all=y[te].mean(0).tolist(),
                                      pred_all=p[te].mean(0).tolist(), truth_train=y[tr & np.array([len(v.get(D['dim'], ())) == 1 and tuple(v[D['dim']])[0] == r['value'] for v in d.v])].mean(0).tolist(),
                                      fit_model=fm, fit_truth=ft, learned=min(fm, key=fm.get), should=min(ft, key=ft.get),
                                      riou=float(np.nanmean(d.riou.values[m]))))
    print(n, 'R2 model %.2f truth %.2f' % (full['model'], full['truth']), 'box valid', float(np.isfinite(d[BOX].values).all(1).mean()))
    return out


def main():
    res = []
    for n in ORDER:
        f = os.path.join(ZS, '%s_invariance.json' % n)
        if not os.path.exists(f) or (json.load(open(f)).get('explain') or {}).get('riou_test', 0) < DEGEN:
            continue
        res.append(model(n))
    json.dump(clean(dict(targets=TARGETS, models=res)), open(os.path.join(ZS, 'spurious_explain.json'), 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
