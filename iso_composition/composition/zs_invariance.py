"""Invariant vs spurious ISO 34504 condition features of a trained CRTP model, and whether they go with its generalisation
(user 2026-11-09: 'scenario representation -> scenario condition compositions -> OOD compositional generalization; model invariant
features and spurious features ... capability matrix ... cite the latest methods').

Definitions (invariance principle: Peters et al. 2016 ICP; Arjovsky et al. 2019 IRM -- a predictor is invariant across environments
e iff E[Y | Phi(X), e] = E[Y | Phi(X)]; spurious = the prediction moves with e although the label does not, Ye et al. 2024 survey):
  environment  e = the value c of one ISO dimension D (records single-valued in D, values with >= MIN_EV training events)
  label        Y = the GT risk tube g (8 horizons, frame mean of the record) of the risk object; the model's prediction s = its
               8 sigmoid scores (BCE-trained, so s estimates P(g = 1)).  Everything is taken AT FIXED RISK TYPE y (gt_cat C / I / OBS)
               so the scenario category (collision / interactive / obstacle) does not count as a condition effect.
  per record   residual against its type mean in the same split: x~ = x - mean(x | y), for x = s, g, h_risk
  per value c  Delta_s(c) = mean x~_s over c   how the MODEL's output moves with c at fixed type   (prediction shift)
               Delta_g(c) = mean x~_g over c   how the TRUTH moves with c at fixed type          (label shift)
               b(c) = Delta_s - Delta_g        environment-conditional calibration bias (IRM invariance violation)
               norms are RMS over the 8 horizons (probability units)
               ISR(c) = ||mean x~_h over c||   the condition's displacement of h_risk at fixed type = its share of ISR-Mean's spurious
                                               subspace (Wang et al. ICML 2022: environment-varying class-conditional means)
  nulls        cluster permutation: clusters = (event, value) groups of records; values reassigned to clusters at random (NPERM),
               statistic recomputed -> p.  Same for train and test.
Classification from TRAINING records only (so generalisation can be tested on the test records without circularity):
  M = model moves with c (p(Delta_s) <= ALPHA)        T = truth moves with c (p(Delta_g) <= ALPHA)
  不變特徵（已用）  M & T & sign agreement cos(Delta_s, Delta_g) > 0  -- the model follows a real risk factor
  虛假特徵          M & (not T or cos <= 0)                         -- the output depends on c, the label does not (or opposite way)
  漏掉的因子        not M & T                                        -- the label depends on c, the model does not follow
  正確忽略          not M & not T                                    -- invariant to c, as it should be
Test-time checks: Delta_g on test agrees with train (cos > 0: the condition-label relation holds OOD), test bias b(c) significant,
Risk-IoU train / test per value (record means, event bootstrap 95 %), generalisation gap = Risk-IoU train - test.
    python zs_invariance.py F463 rb__r2x_tyF463last_gt          -> out/zs/<N>_invariance.json
    python zs_invariance.py merge                               -> out/zs/invariance_all.json (matrix + correlation tests)"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from capability import boot, per_record
from diversity import OUT, clean, load
from zs_probe import DCOLS, P1, zs_records

MIN_EV, ALPHA, NPERM, MIN_TE = 3, 0.05, 2000, 3
S, G = ['s%d' % k for k in range(8)], ['g%d' % k for k in range(8)]
TYPES = ('C', 'I', 'OBS')
PT, YT = ['pt_' + t for t in TYPES], ['yt_' + t for t in TYPES]      # predicted type probability / GT type one-hot
RCOL = {'C': 'r3', 'I': 'r2', 'OBS': 'r0'}
BOX = ['bx1', 'by1', 'bx2', 'by2']                                   # risk object's box (image pixels), frame mean                          # p1_common.IDX_TO_CLS = {0: OBS, 1: OCC, 2: I, 3: C}
ZS = os.path.join(OUT, 'zs')
ORDER = ['F463', 'divBbase', 'divBrand_s0', 'divBrand_s1', 'divBtgt_s0', 'divBtgt_s1', 'divK10_s0', 'divK10_s1', 'divK20_s0',
         'divK20_s1', 'divK40_s0', 'divK40_s1', 'divK80_s0', 'divK80_s1']


def recs(n, pat):
    """(variant, obj) -> gt type, mean s, mean g, Risk-IoU, from the dump chunks of one split"""
    import pyarrow.parquet as pq
    fs = sorted(glob.glob(os.path.join(P1, 'rows_zs_%s_%s' % (n, pat), 'chunk_*.parquet')))
    cols = DCOLS + ['gt_cat', 'r0', 'r2', 'r3', 'bx1', 'by1', 'bx2', 'by2']
    r = pd.concat(pd.read_parquet(f, columns=[c for c in cols if c in pq.read_schema(f).names]).reindex(columns=cols) for f in fs)
    r['obj_id'] = r.obj_id.astype(int)
    m, _, _ = per_record(r, lambda f: int(f) / 20)
    x = r[r.risk == 1].copy()
    L = x[[RCOL[t] for t in TYPES]].values.astype(float)            # softmax over the three types RiskBench uses (OCC never occurs)
    L = np.exp(L - L.max(1, keepdims=True)); L /= L.sum(1, keepdims=True)
    for j, t in enumerate(TYPES):
        x[PT[j]] = L[:, j]; x[YT[j]] = (x.gt_cat == t).astype(float)
    a = x.groupby(['variant', 'obj_id']).agg(**{c: (c, 'mean') for c in S + G + PT + YT + BOX}, typ=('gt_cat', 'first'))
    a['riou'] = m.riou.reindex(a.index)
    return a


def stats(sub, ok_vals, rng):
    """sub: records of one split (cols val, event, typ, s*, g*, h) -> per value Delta_s, Delta_g, b, ISR with cluster-permutation p"""
    sub = sub[sub.val.isin(ok_vals) & sub.typ.isin(TYPES)].reset_index(drop=True)
    if sub.empty:
        return {}
    # 11-09 (user: behaviour must count as a risk factor): the prediction and the label are the FULL CRTP output -- risk tube (8) AND
    # risk type (3) -- against the overall mean, NOT within type: behaviour changes risk largely THROUGH the type (turning across ->
    # interactive / collision), and the type is a predicted target itself, so conditioning on it removed the behaviour effect.
    Xs, Xg = sub[S + PT].values.astype(float), sub[G + YT].values.astype(float)
    H = np.stack(sub.h.values).astype(float)
    Rs, Rg = Xs - Xs.mean(0), Xg - Xg.mean(0)
    Rh = H - pd.DataFrame(H).groupby(sub.typ.values).transform('mean').values                   # ISR: class-conditional (Wang 2022)
    cl = pd.factorize(list(zip(sub.event, sub.val)))[0]
    ncl = cl.max() + 1
    cval = np.empty(ncl, object); cval[cl] = sub.val.values
    csum = lambda R: np.stack([np.bincount(cl, R[:, j], ncl) for j in range(R.shape[1])], 1)
    Cs, Cg, Ch, Cn = csum(Rs), csum(Rg), csum(Rh), np.bincount(cl, minlength=ncl).astype(float)
    vals = [v for v in ok_vals if (cval == v).any()]

    def delta(assign):
        o = {}
        for v in vals:
            k = assign == v; n = Cn[k].sum()
            o[v] = (Cs[k].sum(0) / n, Cg[k].sum(0) / n, Ch[k].sum(0) / n)
        return o
    obs = delta(cval)
    rms = lambda u: float(np.sqrt(np.mean(u ** 2)))
    null = {v: [] for v in vals}
    for _ in range(NPERM):
        for v, (ds, dg, dh) in delta(rng.permutation(cval)).items():
            null[v].append((rms(ds), rms(dg), rms(ds - dg), float(np.linalg.norm(dh))))
    out = {}
    for v in vals:
        ds, dg, dh = obs[v]
        st = np.array([rms(ds), rms(dg), rms(ds - dg), float(np.linalg.norm(dh))])
        nl = np.array(null[v])
        p = (1 + (nl >= st).sum(0)) / (NPERM + 1)
        k = sub.val.values == v
        ri = sub.riou.values[k]; ev = sub.event.values[k]
        # records of c in a risk type that also holds other values: without them c is the type itself (no within-type contrast)
        contrast = int(k.sum())
        lo, hi = boot(ri, ev)
        part = lambda u: dict(tube=rms(u[:8]), type=rms(u[8:]))
        out[v] = dict(n_rec=int(k.sum()), n_ev=int(len(set(ev))), d_s=ds.round(4).tolist(), d_g=dg.round(4).tolist(),
                      m=st[0], t=st[1], b=st[2], isr=st[3], p_m=p[0], p_t=p[1], p_b=p[2], p_isr=p[3],
                      null95=np.percentile(nl, 95, 0).round(4).tolist(),
                      cos=float(ds @ dg / (np.linalg.norm(ds) * np.linalg.norm(dg) + 1e-12)),
                      parts=dict(m=part(ds), t=part(dg), b=part(ds - dg)),
                      contrast=contrast, riou=float(np.nanmean(ri)) if np.isfinite(ri).any() else None, riou_ci=[lo, hi],
                      types={t: int((sub.typ.values[k] == t).sum()) for t in TYPES})
    return out


def bh(p):
    """Benjamini-Hochberg q-values"""
    p = np.asarray(p, float); n = len(p)
    if not n:
        return p
    o = np.argsort(p); q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1)
    return out


def verdict(r, k='q'):
    """two classes (user 11-09).  The model's prediction (tube + type) for records with condition c, relative to the mean, against the
    truth's, on the TEST events (never trained on): IRM's E[Y | Phi, e] = E[Y | Phi] checked in new environments.
      不變特徵  test bias b(c) not significant: whatever the model does with c (follow it or ignore it) still holds on unseen events
      虛假特徵  test bias significant: the model's c-specific prediction comes from training-only correlations (over-reliance) or
               misses a c effect that unseen events have (under-reliance) -- see sub
    k = 'q' (BH within the model, strict) or 'p' (uncorrected)"""
    b = r['test']
    if b is None:
        return '無法判定'
    return '虛假特徵' if b[k + '_b'] <= ALPHA else '不變特徵'


def sub(r):
    """over: on test the model moves with c more than the truth does; under: less"""
    b = r['test']
    if b is None:
        return None
    return 'over' if b['m'] > b['t'] else 'under'


def explain(d):
    """How much of the record-level Risk-IoU do the ISO conditions explain at all?  (the generalisation question at the record level)
    icc        share of the test Risk-IoU variance that lies BETWEEN events (variants of one event differ only in weather / lighting /
               traffic etc., so within-event spread = sensitivity to those conditions)
    r2_*       event-grouped 5-fold CV R2 (ridge, best penalty) of test Risk-IoU from one-hot ISO condition values (all dimensions) + risk type, vs type only
    riou_*     overall record means"""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold, cross_val_predict
    te = d[(d.split == 'test') & d.riou.notna()].reset_index(drop=True)
    tr = d[(d.split == 'train') & d.riou.notna()]
    y, ev = te.riou.values, te.event.values
    em = te.groupby('event').riou.transform('mean').values
    icc = float(((em - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    keys = sorted({(k, x) for v in te.v for k, xs in v.items() for x in xs})
    X = np.array([[x in v.get(k, ()) for k, x in keys] for v in te.v], float)
    T = pd.get_dummies(te.typ).values.astype(float)
    cv = GroupKFold(5)
    # best ridge penalty over the grid, each scored by the same event-grouped CV (an optimistic upper bound for the conditions)
    r2 = lambda F: max(float(1 - ((y - cross_val_predict(Ridge(alpha=al), F, y, groups=ev, cv=cv)) ** 2).sum() / ((y - y.mean()) ** 2).sum())
                       for al in np.logspace(-1, 4, 11))
    return dict(icc=icc, r2_type=r2(T), r2_cond=r2(np.hstack([X, T])), n_cond=len(keys), riou_train=float(tr.riou.mean()),
                riou_test=float(y.mean()), n_test=int(len(te)), n_test_events=int(len(set(ev))))


def records(n, it):
    """record table of a model: split, event, ISO values v, S + PT (prediction), G + YT (truth), typ, riou, h (h_risk)"""
    Z = zs_records(n)
    d = load(it)
    A = pd.concat([recs(n, 'train*'), recs(n, 'conf')])
    A = A[~A.index.duplicated()]
    key = list(zip(d.variant, d.obj.astype(int)))
    keep = [k in A.index and k in Z for k in key]
    d = d.loc[keep, ['variant', 'obj', 'split', 'event', 'v']].reset_index(drop=True)
    key = list(zip(d.variant, d.obj.astype(int)))
    d = pd.concat([d, A.loc[key].reset_index(drop=True)], axis=1)
    d['h'] = [Z[k]['h_risk'] for k in key]
    return d[np.isfinite(d[S].values).all(1)].reset_index(drop=True)


def main(n, it):
    d = records(n, it)
    rng = np.random.default_rng(0)
    out = dict(model=n, it=it, n_train=int((d.split == 'train').sum()), n_test=int((d.split == 'test').sum()), dims=[])
    for D in sorted({k for v in d.v for k in v}):
        one = d[[len(v.get(D, ())) == 1 for v in d.v]].copy()
        one['val'] = [tuple(v[D])[0] for v in one.v]
        tr, te = one[one.split == 'train'], one[one.split == 'test']
        ok = sorted(x for x in set(tr.val) if tr.event[tr.val == x].nunique() >= MIN_EV)
        if len(ok) < 2:
            continue
        St, Se = stats(tr, ok, rng), stats(te, ok, rng)
        vals = []
        for v in ok:
            if v not in St:
                continue
            a, b = St[v], Se.get(v)
            r = dict(value=v, dim=D, train=a, test=b if b and b['n_ev'] >= MIN_TE else None)
            if r['test']:
                r['label_holds'] = bool(float(np.dot(a['d_g'], b['d_g'])) > 0)
                r['gap'] = None if a['riou'] is None or b['riou'] is None else a['riou'] - b['riou']
            vals.append(r)
        out['dims'].append(dict(dim=D, values=vals))
    # multiple testing: BH over all condition values of the model, per family (train model shift, train label shift, ISR, test bias)
    allr = [r for D in out['dims'] for r in D['values']]
    for sp, fam in (('train', ('m', 't', 'isr', 'b')), ('test', ('m', 't', 'isr', 'b'))):
        rr = [r for r in allr if r[sp] and r[sp]['contrast'] > 0]
        for f in fam:
            for r, q in zip(rr, bh([r[sp]['p_' + f] for r in rr])):
                r[sp]['q_' + f] = float(q)
    for D in out['dims']:
        for r in D['values']:
            r['verdict'], r['verdict_p'], r['sub'] = verdict(r), verdict(r, 'p'), sub(r)
        vals = D['values']
        print('%-62s ' % D['dim'][-62:] + ' '.join('%s:%s' % (r['value'].split(' > ')[-1][:10], r['verdict'][:2]) for r in vals))
    if 0:
        print('%-62s ' % D[-62:] + ' '.join('%s:%s' % (r['value'].split(' > ')[-1][:10], r['verdict'][:2]) for r in vals))
    out['explain'] = explain(d)
    json.dump(clean(out), open(os.path.join(ZS, '%s_invariance.json' % n), 'w'), ensure_ascii=False)


DEGEN = 0.05                                   # models whose overall test Risk-IoU is below this predict (almost) no tube: no verdicts


def merge():
    """matrix (condition value x model) + does the condition-level verdict go with the generalisation?
    Raw shift norms shrink with the number of events (noise), so the same rare value has a large training shift AND a large test bias
    in every model; correlations therefore use the STANDARDISED statistics z = statistic / its permutation 95th percentile."""
    from scipy.stats import spearmanr
    rows, cells, models, expl = {}, [], [], {}
    for n in ORDER:
        f = os.path.join(ZS, '%s_invariance.json' % n)
        if not os.path.exists(f):
            continue
        J = json.load(open(f)); models.append(n); expl[n] = J.get('explain')
        for D in J['dims']:
            for r in D['values']:
                rows.setdefault((D['dim'], r['value']), {})[n] = r
                a, te = r['train'], r.get('test')
                if not te or a['contrast'] < 1 or te['contrast'] < 1:
                    continue
                cells.append(dict(model=n, dim=D['dim'], value=r['value'], verdict=r['verdict'], m=a['m'], b_te=te['b'],
                                  zm=a['m'] / a['null95'][0], zisr=a['isr'] / a['null95'][3], zb=te['b'] / te['null95'][2],
                                  ntr=a['n_ev'], nte=te['n_ev'], riou_te=te['riou'], gap=r.get('gap')))
    C = pd.DataFrame(cells)
    ok = C.model.map(lambda n: (expl.get(n) or {}).get('riou_test', 0) >= DEGEN)
    rng = np.random.default_rng(0)
    by = {}
    for v, g in C[ok & C.gap.notna()].groupby('verdict'):
        u = g.groupby(['dim', 'value']).gap.agg(['sum', 'count'])           # cluster bootstrap over condition values
        idx = rng.integers(0, len(u), (2000, len(u)))
        bs = u['sum'].values[idx].sum(1) / u['count'].values[idx].sum(1)
        by[v] = dict(n=int(len(g)), n_values=int(len(u)), gap=float(g.gap.mean()), ci=np.percentile(bs, [2.5, 97.5]).tolist(),
                     riou_te=float(g.riou_te.mean()))

    def sp(x, y):
        """Spearman over (model, value) cells of the non-degenerate models; null: y permuted among the values WITHIN each model"""
        g = C[ok & C[x].notna() & C[y].notna()]
        rho = spearmanr(g[x], g[y]).correlation
        grp = [np.where(g.model.values == n)[0] for n in g.model.unique()]
        yv, nl = g[y].values, []
        for _ in range(2000):
            yy = yv.copy()
            for i in grp:
                yy[i] = yv[rng.permutation(i)]
            nl.append(spearmanr(g[x].values, yy).correlation)
        return dict(rho=float(rho), p=float((1 + (np.abs(nl) >= abs(rho)).sum()) / 2001), n=int(len(g)))
    corr = {'raw m~b_te': sp('m', 'b_te'), 'raw nte~b_te': sp('nte', 'b_te'), 'z m~z b_te': sp('zm', 'zb'), 'z m~gap': sp('zm', 'gap'),
            'z isr~gap': sp('zisr', 'gap'), 'z m~riou_te': sp('zm', 'riou_te'), 'z b_te~riou_te': sp('zb', 'riou_te')}
    mat = []
    for (D, v), m in sorted(rows.items()):
        cl = {}
        for n, r in m.items():
            a, te = r['train'], r.get('test') or {}
            dg_ = (expl.get(n) or {}).get('riou_test', 0) < DEGEN
            cl[n] = dict(verdict='模型退化' if dg_ else r['verdict'], verdict_p='模型退化' if dg_ else r.get('verdict_p'), sub=r.get('sub'),
                         parts_tr=a.get('parts'), parts_te=te.get('parts'), m_te=te.get('m'), t_te=te.get('t'), p_t_te=te.get('p_t'),
                         riou_tr=a['riou'], riou_te=te.get('riou'), gap=r.get('gap'), m=a['m'], zm=a['m'] / a['null95'][0], p_m=a['p_m'],
                         q_m=a.get('q_m'), t=a['t'], p_t=a['p_t'], q_t=a.get('q_t'), cos=a['cos'], isr=a['isr'], zisr=a['isr'] / a['null95'][3],
                         q_isr=a.get('q_isr'), b_te=te.get('b'), zb=te['b'] / te['null95'][2] if te else None, p_b_te=te.get('p_b'),
                         q_b_te=te.get('q_b'), holds=r.get('label_holds'), n_ev=a['n_ev'], n_ev_te=te.get('n_ev'), contrast=a['contrast'],
                         d_s=a['d_s'], d_g=a['d_g'], d_s_te=te.get('d_s'), d_g_te=te.get('d_g'))
        mat.append(dict(dim=D, value=v, cells=cl))
    # aggregate (no per-value FDR): share of condition values with raw p <= ALPHA per model, against the ALPHA expected under the
    # null everywhere (one-sided binomial) -- is there condition dependence at all, even if no single value survives BH?
    from scipy.stats import binom
    excess = {}
    for n in models:
        g = [c for (D, v), m in rows.items() for k, c in m.items() if k == n and c.get('test') and c['train']['contrast'] > 0 and c['test']['contrast'] > 0]
        e = {}
        for nm, f in (('m', lambda c: c['train']['p_m']), ('t', lambda c: c['train']['p_t']), ('isr', lambda c: c['train']['p_isr']),
                      ('b_te', lambda c: c['test']['p_b'])):
            k = sum(f(c) <= ALPHA for c in g)
            e[nm] = dict(k=int(k), n=len(g), p=float(binom.sf(k - 1, len(g), ALPHA)) if g else None)
        excess[n] = e
    out = dict(models=models, explain=expl, by_verdict=by, corr=corr, excess=excess, matrix=mat, alpha=ALPHA, nperm=NPERM, degen=DEGEN)
    json.dump(clean(out), open(os.path.join(ZS, 'invariance_all.json'), 'w'), ensure_ascii=False)
    print(json.dumps(clean(dict(by=by, corr=corr, explain=expl)), ensure_ascii=False))


if __name__ == '__main__':
    merge() if sys.argv[1] == 'merge' else main(*sys.argv[1:3])
