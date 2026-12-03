"""STRICT model-level table of the compositional analysis (user 2026-11-08: '請幫我用非常嚴格的方式去計算出正確的表格'), replacing the
model-level summary of zs_factor.py (which averaged per-cell means unweighted across pairs: a 1-record cell weighed as much as a
19-record one, records counted once per pair, and seen / unseen compared different value mixes -> 'unseen better' was an artifact).
Method: Uselis, Dittadi, Oh, ICML 2025 (decodability / linearity / orthogonality / unseen combinations), with these rules:

Units     a record = test variant x GT risk object; independent unit = event; every interval = event bootstrap (NB resamples).
Pairs     the 10 pairs of ISO core dimensions; per pair: records single-valued in both, values with >= MIN_EV training events.
Seen      combination (a, b) has >= 1 training record of THIS model (its own training split); unseen otherwise.
Gate      an unseen-vs-seen comparison is judged only with >= MIN_UNSEEN_EV unseen test events; else '事件不足' (shown, not judged).
Probes    per concept, standardised logistic regression, C by GroupKFold over training events (zs_probe.fit), fitted on the training
          records of the pair; correctness per test record.
Matched   value-matched comparison (removes 'unseen records happen to have harder values'): for an unseen test record with values
          (a, b), its reference for concept A = mean correctness of SEEN test records with the same value a (same pair), for B the same
          with b, for 'both right' the seen test records sharing a or b.  Instances with no such reference are dropped (counted).
          delta = unseen - reference per instance; model level = mean over all (pair, record) instances, event bootstrap.
Risk-IoU  per record once (not per pair).  A record is unseen if any of its core pairs is an unseen combination.  Reference = mean
          Risk-IoU of seen-only test records sharing a value with it in each pair where it is unseen (average of those strata).
Linearity per pair, train combination means (combinations with >= 1 training event); additive fit only if m > n1 + n2 - 1 (else
          '無法估計': an exact fit).  Null = NPERM permutations of the combination means over the seen (a, b) positions, refit;
          linear = R2 > null 95th percentile.  Orthogonality |cos(u_a, u_b)| against the same permutation null (lower = more orthogonal).
    python zs_factor_strict.py <model> (each) then merge -> out/zs/strict_<model>.json, out/zs/strict_table.json"""
import itertools
import json
import os

import numpy as np
import pandas as pd

from capability import boot
from diversity import CORE, OUT, load
from zs_factor import factors
from zs_probe import fit, metrics, zs_records

MIN_EV, MIN_UNSEEN_EV, NPERM = 3, 5, 200
MODELS = [('F463', 'rb__r2x_tyF463last_gt')] + [('div' + m, 'rb__r2x_div%s_gt' % m) for m in
          ('Bbase', 'Brand_s0', 'Brand_s1', 'Btgt_s0', 'Btgt_s1', 'K10_s0', 'K10_s1', 'K20_s0', 'K20_s1', 'K40_s0', 'K40_s1', 'K80_s0', 'K80_s1')]


def r2_raw(T, P):
    return float(1 - ((T - P) ** 2).sum() / ((T - T.mean(0)) ** 2).sum())


def mean_ci(v, ev):
    v, ev = np.asarray(v, float), np.asarray(ev)
    if len(v) == 0:
        return [None, None, None]
    lo, hi = boot(v, ev)
    return [float(np.mean(v)), float(lo), float(hi)]


def model(n, it, rng):
    Z = zs_records(n)
    d = load(it)
    d = d[[(v, int(o)) in Z for v, o in zip(d.variant, d.obj)]].reset_index(drop=True)
    RI = metrics(n)['riou']
    inst, lin = [], []
    rec_uns = {}                                       # record -> list of (pair, a, b) where its combination is unseen
    rec_val = {}                                       # record -> {(pair, 'A'|'B'): value}  (seen-only references for Risk-IoU)
    rec_ev = {}
    for A, B in itertools.combinations(CORE, 2):
        one = d[[len(v.get(A, ())) == 1 and len(v.get(B, ())) == 1 for v in d.v]]
        va = np.array([tuple(v[A])[0] for v in one.v]); vb = np.array([tuple(v[B])[0] for v in one.v])
        tr = (one.split == 'train').values
        ka = sorted(x for x in set(va[tr]) if one.event[tr & (va == x)].nunique() >= MIN_EV)
        kb = sorted(x for x in set(vb[tr]) if one.event[tr & (vb == x)].nunique() >= MIN_EV)
        m = np.isin(va, ka) & np.isin(vb, kb)
        one, va, vb, tr = one[m], va[m], vb[m], tr[m]
        te = ~tr
        if len(ka) < 2 or len(kb) < 2 or te.sum() == 0:
            continue
        X = np.stack([np.concatenate([Z[(a, int(b))]['h_ego'], Z[(a, int(b))]['h_risk']]) for a, b in zip(one.variant, one.obj)]).astype(np.float64)
        ev = one.event.values.astype(str)
        seen = set(zip(va[tr], vb[tr]))
        sn = np.array([(a, b) in seen for a, b in zip(va, vb)])
        ok = {}
        for nm, y in (('a', va), ('b', vb)):
            clf, _ = fit(X[tr], y[tr], ev[tr])
            ok[nm] = clf.predict(X) == y
        jt = ok['a'] & ok['b']
        pair = (A, B)
        # ---- value-matched instances (unseen test records)
        S = te & sn
        for j in np.where(te & ~sn)[0]:
            ra, rb = S & (va == va[j]), S & (vb == vb[j])
            inst.append(dict(pair='%s × %s' % pair, ev=ev[j], ok_a=float(ok['a'][j]), ok_b=float(ok['b'][j]), joint=float(jt[j]),
                             ref_a=float(ok['a'][ra].mean()) if ra.any() else np.nan, ref_b=float(ok['b'][rb].mean()) if rb.any() else np.nan,
                             ref_j=float(jt[ra | rb].mean()) if (ra | rb).any() else np.nan))
        # seen test instances (for the plain seen accuracy, reported alongside)
        for j in np.where(S)[0]:
            inst.append(dict(pair='%s × %s' % pair, ev=ev[j], seen=True, ok_a=float(ok['a'][j]), ok_b=float(ok['b'][j]), joint=float(jt[j])))
        for j in np.where(te)[0]:
            k = (one.variant.iat[j], int(one.obj.iat[j]))
            rec_ev[k] = ev[j]
            rec_val.setdefault(k, {})[(pair, 'A')] = va[j]; rec_val[k][(pair, 'B')] = vb[j]
            if not sn[j]:
                rec_uns.setdefault(k, []).append((pair, va[j], vb[j]))
        # ---- linearity / orthogonality with permutation null
        cs = sorted(seen)
        ia = [ka.index(a) for a, _ in cs]; ib = [kb.index(b) for _, b in cs]
        Mtr = np.stack([X[tr & (va == a) & (vb == b)].mean(0) for a, b in cs])
        est = len(cs) > len(ka) + len(kb) - 1
        L = dict(pair='%s × %s' % pair, m=len(cs), na=len(ka), nb=len(kb), estimable=bool(est))
        if est:
            def stats(Mx):
                mu, Ua, Ub = factors(Mx, ia, ib, len(ka), len(kb))
                P = np.stack([mu + Ua[i] + Ub[k] for i, k in zip(ia, ib)])
                c = np.mean([abs(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12) for u in Ua for v in Ub])
                return r2_raw(Mx, P), float(c)
            r2v, cv = stats(Mtr)
            null = np.array([stats(Mtr[rng.permutation(len(cs))]) for _ in range(NPERM)])
            L.update(r2=r2v, r2_null95=float(np.percentile(null[:, 0], 95)), linear=bool(r2v > np.percentile(null[:, 0], 95)),
                     cos=cv, cos_null5=float(np.percentile(null[:, 1], 5)), cos_null50=float(np.median(null[:, 1])))
        lin.append(L)
    I = pd.DataFrame(inst)
    U = I[I.seen.isna()] if 'seen' in I else I
    Sd = I[I.seen.eq(True)] if 'seen' in I else I.iloc[:0]
    out = dict(model=n, unseen_instances=int(len(U)), unseen_events=int(U.ev.nunique()) if len(U) else 0,
               seen_instances=int(len(Sd)), seen_events=int(Sd.ev.nunique()) if len(Sd) else 0)
    for k, r in (('a', 'ref_a'), ('b', 'ref_b'), ('joint', 'ref_j')):
        key = 'ok_a' if k == 'a' else 'ok_b' if k == 'b' else 'joint'
        out['seen_' + k] = mean_ci(Sd[key], Sd.ev)
        u = U.dropna(subset=[r])
        out['unseen_' + k] = mean_ci(u[key], u.ev)
        out['ref_' + k] = mean_ci(u[r], u.ev)
        out['delta_' + k] = mean_ci(u[key] - u[r], u.ev)
        out['dropped_' + k] = int(len(U) - len(u))
    # ---- Risk-IoU, one value per record
    rows = []
    seen_only = [k for k in rec_val if k not in rec_uns and k in RI.index]
    for k, lst in rec_uns.items():
        if k not in RI.index:
            continue
        refs = []
        for pair, a, b in lst:
            for side, v in (('A', a), ('B', b)):
                pool = [RI[s] for s in seen_only if rec_val[s].get((pair, side)) == v]
                if pool:
                    refs.append(np.mean(pool))
        rows.append(dict(ev=rec_ev[k], ri=float(RI[k]), ref=float(np.mean(refs)) if refs else np.nan))
    R = pd.DataFrame(rows)
    so = pd.DataFrame(dict(ev=[rec_ev[k] for k in seen_only], ri=[float(RI[k]) for k in seen_only]))
    out['riou_seen'] = mean_ci(so.ri, so.ev)
    out['riou_unseen'] = mean_ci(R.ri, R.ev) if len(R) else [None] * 3
    rr = R.dropna(subset=['ref']) if len(R) else R
    out['riou_ref'] = mean_ci(rr.ref, rr.ev) if len(rr) else [None] * 3
    out['riou_delta'] = mean_ci(rr.ri - rr.ref, rr.ev) if len(rr) else [None] * 3
    out['riou_unseen_records'], out['riou_unseen_events'] = int(len(R)), int(R.ev.nunique()) if len(R) else 0
    out['judged'] = bool(out['unseen_events'] >= MIN_UNSEEN_EV)
    out['linearity'] = lin
    est = [L for L in lin if L['estimable']]
    out['lin_pairs_estimable'], out['lin_pairs_linear'] = len(est), sum(L['linear'] for L in est)
    out['lin_r2_median'] = float(np.median([L['r2'] for L in est])) if est else None
    out['lin_r2_null95_median'] = float(np.median([L['r2_null95'] for L in est])) if est else None
    out['cos_median'] = float(np.median([L['cos'] for L in est])) if est else None
    out['cos_null50_median'] = float(np.median([L['cos_null50'] for L in est])) if est else None
    out['cos_pairs_below_null5'] = sum(L['cos'] < L['cos_null5'] for L in est)
    return out


def sig(ci):
    if ci[0] is None or ci[1] is None or not np.isfinite(ci[1]):
        return ''
    return ' *' if ci[2] < 0 else (' +' if ci[1] > 0 else '')


def line(r):
    f = lambda c: '–' if c[0] is None else '%.2f[%.2f,%.2f]' % tuple(c) if c[1] is not None and np.isfinite(c[1]) else '%.2f' % c[0]
    g = lambda x: '–' if x is None else '%.2f' % x
    return ('%-10s unseen ev %3d%s | joint seen %s unseen %s ref %s delta %s%s | RIoU seen %s unseen %s ref %s delta %s%s | '
            'linear %d/%d R2 %s (null95 %s) cos %s (null %s)') % (
        r['model'].replace('div', ''), r['unseen_events'], '' if r['judged'] else ' (事件不足)', f(r['seen_joint']), f(r['unseen_joint']), f(r['ref_joint']),
        f(r['delta_joint']), sig(r['delta_joint']), f(r['riou_seen']), f(r['riou_unseen']), f(r['riou_ref']), f(r['riou_delta']), sig(r['riou_delta']),
        r['lin_pairs_linear'], r['lin_pairs_estimable'], g(r['lin_r2_median']), g(r['lin_r2_null95_median']), g(r['cos_median']), g(r['cos_null50_median']))


def main(argv):
    """python zs_factor_strict.py <model>   -> out/zs/strict_<model>.json ;   python zs_factor_strict.py merge -> out/zs/strict_table.json"""
    if argv[0] == 'merge':
        res = [json.load(open(os.path.join(OUT, 'zs', 'strict_%s.json' % n))) for n, _ in MODELS]
        for r in res:
            print(line(r))
        json.dump(dict(rules=dict(MIN_EV=MIN_EV, MIN_UNSEEN_EV=MIN_UNSEEN_EV, NPERM=NPERM), models=res),
                  open(os.path.join(OUT, 'zs', 'strict_table.json'), 'w'), ensure_ascii=False, indent=1, default=float)
        return
    n, it = [x for x in MODELS if x[0] == argv[0]][0]
    r = model(n, it, np.random.default_rng(0))
    print(line(r), flush=True)
    json.dump(r, open(os.path.join(OUT, 'zs', 'strict_%s.json' % n), 'w'), ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    import sys
    main(sys.argv[1:])
