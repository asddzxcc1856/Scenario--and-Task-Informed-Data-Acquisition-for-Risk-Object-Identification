"""Scenario Condition Learning Map (user 2026-11-09, three-stage framework Evaluation -> Analysis -> Improvement; this is the output of
Analysis and the input of Improvement).  Joins, per model x ISO condition value:
  important   does the condition change the risk label at all?  data property, independent of any model: truth shift ||Delta_y||
              (tube 8 + risk type 3, zs_invariance.stats) on ALL records of the data (train + test events pooled), cluster permutation,
              BH over the values -> q_imp <= ALPHA
  represented layer-1 probe (zs_probe.py, <N>_layer1.json 'rep': test AUROC >= 0.75 and above the permutation null)
  holds       two-class invariance verdict on the model's test events (zs_invariance.py: test bias b not significant)
  follows     on the test events the model's shift points the truth's way and has at least half its size:
              cos(Delta_s, Delta_y) > 0 and ||Delta_s|| >= FOLLOW ||Delta_y||  (an underpowered bias test alone would call
              'holds' for a model that ignores a real risk factor)
States
  成功學習     important & holds & follows
  不完整學習   important & not (holds & follows)          reason: 表示不足 (not represented) / 有表示、沒使用 (represented) / 表示未測
  虛假學習     not important & not holds                  the model's prediction moves with a condition that does not carry risk
                                                          (over-reliance) or misses a test-only shift -- the training relation does
                                                          not hold on new events
  正確不變     not important & holds                      nothing to learn and the model is not affected
  資料不足     < 3 test events
Interactions (2.1 / 'Missing interaction'), per model, on the TEST records, for pairs of ISO dimensions (CORE + weather / lighting):
  records single-valued in both; additive model y ~ a + b fitted on the records (one-hot, least squares); per cell c the mean
  residual r_c.  Interaction energy E(y) = sum_c n_c ||r_c(y)||^2; truth interaction significant = cluster permutation of the B
  values within each A value (clusters = (event, a, b)), BH over pairs.  capture = 1 - sum_c n_c ||r_c(s) - r_c(y)||^2 / E(y)
  (1 = the model's predictions carry the truth's interaction, <= 0 = none of it).
  learned interaction = significant & capture >= 0.5; missing interaction = significant & capture < 0.5.
    python learning_map.py            -> out/zs/learning_map.json (all models in zs_invariance.ORDER with an invariance json)"""
import itertools
import json
import os

import numpy as np
import pandas as pd

from diversity import CORE, clean
from zs_invariance import ALPHA, DEGEN, G, MIN_EV, ORDER, PT, S, YT, ZS, bh, records, stats

FOLLOW, NPERM_I, MIN_CELL_EV = 0.5, 1000, 2
EXTRA = ('scene|Environment conditions > Weather > Precipitation > Rainfall', 'scene|Environment conditions > Illumination > Cloudiness')
ITS = {'F463': 'rb__r2x_tyF463last_gt'}


def it_of(n):
    return ITS.get(n, 'rb__r2x_%s_gt' % n)


def importance(d, rng):
    """data-level: does the condition shift the truth? all records (train + test) pooled"""
    out, allr = {}, []
    for D in sorted({k for v in d.v for k in v}):
        one = d[[len(v.get(D, ())) == 1 for v in d.v]].copy()
        one['val'] = [tuple(v[D])[0] for v in one.v]
        ok = sorted(x for x in set(one.val) if one.event[one.val == x].nunique() >= MIN_EV)
        if len(ok) < 2:
            continue
        for v, r in stats(one, ok, rng).items():
            out[(D, v)] = dict(t=r['t'], p=r['p_t'], parts=r['parts']['t'], n_ev=r['n_ev'])
    ks = list(out)
    for k, q in zip(ks, bh([out[k]['p'] for k in ks])):
        out[k]['q'] = float(q)
    return out


def interactions(d, rng):
    te = d[d.split == 'test'].reset_index(drop=True)
    Y, P = te[G + YT].values.astype(float), te[S + PT].values.astype(float)
    res = []
    for A, B in itertools.combinations(list(CORE) + list(EXTRA), 2):
        m = np.array([len(v.get(A, ())) == 1 and len(v.get(B, ())) == 1 for v in te.v])
        if m.sum() < 10:
            continue
        a = np.array([tuple(v[A])[0] for v in te.v[m]]); b = np.array([tuple(v[B])[0] for v in te.v[m]])
        ev = te.event.values[m]
        cells = pd.Series(list(zip(a, b)))
        nev = pd.Series(ev).groupby(cells).nunique()
        keepc = set(nev[nev >= MIN_CELL_EV].index)
        k = np.array([c in keepc for c in cells])
        if k.sum() < 10:
            continue
        a, b, ev, y, s = a[k], b[k], ev[k], Y[m][k], P[m][k]
        ua, ub = sorted(set(a)), sorted(set(b))
        nc = len(keepc & {(x, z) for x, z in zip(a, b)})
        if len(ua) < 2 or len(ub) < 2 or nc <= len(ua) + len(ub) - 1:        # no residual degrees of freedom for an interaction
            continue

        def cellres(bb, M):
            X = np.hstack([np.ones((len(a), 1)), (a[:, None] == np.array(ua)[None, 1:]).astype(float),
                           (bb[:, None] == np.array(ub)[None, 1:]).astype(float)])
            W, *_ = np.linalg.lstsq(X, M, rcond=None)
            r = M - X @ W
            g = pd.factorize(list(zip(a, bb)))[0]
            n = np.bincount(g).astype(float)
            rc = np.stack([np.bincount(g, r[:, j]) for j in range(r.shape[1])], 1) / n[:, None]
            return rc, n
        ry, n = cellres(b, y)
        rs, _ = cellres(b, s)
        E = float((n[:, None] * ry ** 2).sum()); Ed = float((n[:, None] * (rs - ry) ** 2).sum()); Es = float((n[:, None] * rs ** 2).sum())
        # null: B labels of (event, a, b) clusters permuted within each A value
        cl = pd.factorize(list(zip(ev, a, b)))[0]
        cb = np.empty(cl.max() + 1, object); cb[cl] = b
        ca = np.empty(cl.max() + 1, object); ca[cl] = a
        null = []
        for _ in range(NPERM_I):
            pb = cb.copy()
            for x in ua:
                i = np.where(ca == x)[0]; pb[i] = cb[rng.permutation(i)]
            r0, n0 = cellres(pb[cl], y)
            null.append(float((n0[:, None] * r0 ** 2).sum()))
        p = (1 + sum(x >= E for x in null)) / (NPERM_I + 1)
        res.append(dict(A=A, B=B, n_rec=int(k.sum()), n_cells=nc, E_truth=E, E_model=Es, p=float(p),
                        capture=float(1 - Ed / E) if E > 0 else None, null95=float(np.percentile(null, 95))))
    for r, q in zip(res, bh([r['p'] for r in res])):
        r['q'] = float(q)
        r['state'] = ('學到交互作用' if r['capture'] >= 0.5 else '缺少交互作用') if q <= ALPHA else '無顯著交互作用'
    return res


def state(imp, inv, rep):
    te = inv.get('test')
    if not te or inv['verdict'] == '無法判定':
        return '資料不足', None
    holds = inv['verdict'] == '不變特徵'
    a, b = np.array(te['d_s']), np.array(te['d_g'])
    follows = bool(a @ b > 0 and np.linalg.norm(a) >= FOLLOW * np.linalg.norm(b))
    if imp is not None and imp['q'] <= ALPHA:
        if holds and follows:
            return '成功學習', None
        return '不完整學習', {True: '有表示、沒使用', False: '表示不足', None: '表示未測'}[rep]
    return ('正確不變', None) if holds else ('虛假學習', '過度依賴' if inv.get('sub') == 'over' else '關係不穩定')


def main():
    rng = np.random.default_rng(0)
    d0 = records('F463', it_of('F463'))
    IMP = importance(d0, rng)                       # the data's property: computed once (the test events are the same for all models)
    out = dict(importance=[dict(dim=D, value=v, **r) for (D, v), r in sorted(IMP.items())], models=[], cells={}, interactions={})
    for n in ORDER:
        fi = os.path.join(ZS, '%s_invariance.json' % n)
        if not os.path.exists(fi):
            continue
        I = json.load(open(fi))
        degen = (I.get('explain') or {}).get('riou_test', 0) < DEGEN
        L = json.load(open(os.path.join(ZS, '%s_layer1.json' % n)))
        rep = {(D['dim'], r['value']): r.get('rep') for D in L['dims'] for r in D['values']}
        abl = {(D['dim'], r['value']): r.get('learned') for D in L['dims'] for r in D['values']}
        blk = {(D['dim'], r['value']): {k: (r.get('auc') or {}).get(k, [None])[0] for k in ('h_ego', 'h_risk')} for D in L['dims'] for r in D['values']}
        out['models'].append(dict(model=n, degenerate=degen, riou_test=(I.get('explain') or {}).get('riou_test')))
        for D in I['dims']:
            for r in D['values']:
                st, why = ('模型退化', None) if degen else state(IMP.get((D['dim'], r['value'])), r, rep.get((D['dim'], r['value'])))
                te = r.get('test') or {}
                out['cells'].setdefault(D['dim'] + '\u0001' + r['value'], {})[n] = dict(
                    state=st, why=why, rep=rep.get((D['dim'], r['value'])), auc=blk.get((D['dim'], r['value'])), abl=abl.get((D['dim'], r['value'])), verdict=r['verdict'],
                    m_te=te.get('m'), t_te=te.get('t'), b_te=te.get('b'), q_b=te.get('q_b'), n_ev_te=te.get('n_ev'),
                    n_ev_tr=r['train']['n_ev'], riou_te=te.get('riou'), riou_tr=r['train'].get('riou'))
        if not degen:
            d = d0 if n == 'F463' else records(n, it_of(n))
            out['interactions'][n] = interactions(d, rng)
            print(n, 'interactions', len(out['interactions'][n]), sum(x['state'] == '缺少交互作用' for x in out['interactions'][n]))
    json.dump(clean(out), open(os.path.join(ZS, 'learning_map.json'), 'w'), ensure_ascii=False)


if __name__ == '__main__':
    main()
