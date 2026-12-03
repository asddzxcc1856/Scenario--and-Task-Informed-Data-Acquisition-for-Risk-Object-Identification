"""Experiment C overview data (user 2026-11-01: record training time, number of scenarios, number of condition combinations and which
combinations each run used; draw them with the capability matrix / UpSet / other figures).

Reads out/div_exp/subsets.json + each run's iteration (out/cap/rb__r2x_div<N>_gt/records.csv) -> out/div_exp/summary.json:
  runs: name, K, seed, events (risk / non-interactive), variants (videos), records (scenario x risk object), diversity at three levels,
        per-composition training events, test Risk-IoU when evaluated (+ by test group, see below)
  comps: every core composition of the pool or the test split, with its pool events and test records
Training times are parsed live by the page from crtp_r2/div_exp/queue.log.
Test groups (separating pairwise from composition diversity, 11-01): for one run, a test record is
  seen        its core composition occurs in the run's training
  new-comp    composition unseen, but every pair of its condition values occurs in training (pure composition novelty)
  new-pair    some pair of its values never occurs in training (factor-interaction novelty)
  new-value   some single value never occurs in training
"""
import json
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from diversity import CORE, OUT, boot_mean, clean, comp, load, tuples
from div_subsets import eff


OKS = (0.3, 0.5)   # success thresholds = the capability matrix's 'fair' / 'good' bands
# 11-03 (user): the original Risk-IoU depends on the per-class conformal threshold, which the near-collapsed stage-1 classifier makes
# arbitrary (rescore.py).  Every statistic is computed for three measures, all on the same records and groups:
#   orig  Risk-IoU as dumped (score >= 1 - q[predicted class], checkpoint SAOCP)
#   (risk = rescore.py's class-agnostic shared threshold was tried 11-03 and dropped by the user; measure() still reads it if re-added)
#   sep   threshold-free: per-record AUROC of the risk object's risky cells vs the other objects' cells (capability.py 'sep')
MEAS = dict(orig=(OKS, ''), sep=((0.8, 0.9), ''))


def success(y, g, oks=OKS):
    """11-03 (user): not only the mean -- HOW MANY things generalise.  Per threshold t, counts at three levels: records with Risk-IoU >= t;
    events whose mean Risk-IoU >= t; distinct core compositions whose mean Risk-IoU (over their records in the group) >= t (11-03, user:
    every group by the complete composition; earlier new-pair / new-value counted unseen pairs / values)"""
    em = y.groupby('event').riou.mean()
    um = defaultdict(list)
    if g != 'all':
        for us, r in zip(y.unit, y.riou):
            for u in us:
                um[u].append(r)
    mu = np.array([np.mean(v) for v in um.values()])
    ok = {}
    for t in oks:
        o = dict(records=int((y.riou >= t).sum()), events=int((em >= t).sum()), units=int((mu >= t).sum()))
        for lv, n in (('records', len(y)), ('events', len(em)), ('units', len(um))):
            o[lv + '_ci'] = wilson(o[lv], n)
        ok[str(t)] = o
    return dict(n_records=int(len(y)), n_events=int(len(em)), n_units=len(um), ok=ok)


def wilson(k, n, z=1.96):
    """95 % Wilson interval of a success rate k / n (stays inside [0, 1] for the small counts here)"""
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


GRPS = ('seen', 'new-comp', 'new-pair', 'new-value', 'all')
ORDERS = ('1', '2', '3', '4', '5', 'comp', 'seen')   # novelty order levels (11-05)


def stats(te, g, oks, ev=None):
    """one group of test records (te['riou'] = the measure): counts, mean with event-bootstrap CI, success counts"""
    ev = te[np.isfinite(te.riou)] if ev is None else ev
    o = dict(records=int(len(te)), events=int(te.event.nunique()))
    if len(ev):
        mu, lo, hi = boot_mean(ev.riou, ev.event)
        o.update(riou=mu, ci=[lo, hi], **success(ev, g, oks))
    return o


def measure(te, it, m):
    """te with column riou replaced by measure m (NaN where the re-scored iteration lacks the record)"""
    if m == 'sep':
        return te.assign(riou=te.sep)
    if m == 'orig':
        return te
    p = os.path.join(OUT, 'cap', it + '__' + m, 'records.csv')
    if not os.path.exists(p):
        return None
    x = pd.read_csv(p, usecols=['variant', 'obj', 'riou']).set_index(['variant', 'obj']).riou
    return te.assign(riou=x.reindex(pd.MultiIndex.from_arrays([te.variant, te.obj])).values)


def common(runs, tes):
    """11-03 (user): per-run groups differ in records and units, so models cannot be compared pairwise on them.  Common test set =
    test records whose group is identical for every evaluated run (K20_s1 included: its groups depend only on its training data);
    each run gets r['measures'][m]['common'][g] on exactly these records (new-comp has none: models with different K never agree
    on which compositions are new)"""
    ok = [r for r in runs if r.get('evaluated')]
    if not ok:
        return
    key = lambda te: te.variant + '#' + te.obj.astype(str)
    G = pd.DataFrame({r['it']: pd.Series(tes[r['it']].grp.values, index=key(tes[r['it']])) for r in ok})
    same = G[G.nunique(axis=1) == 1].iloc[:, 0]
    for r in runs:
        if r['it'] not in tes:
            continue
        for m, (oks, _) in MEAS.items():
            te = measure(tes[r['it']], r['it'], m)
            if te is None or m not in r['measures']:
                continue
            te = te.assign(cg=key(te).map(same).values)
            ev = te[np.isfinite(te.riou) & te.cg.notna()]
            ev = ev.assign(unit=[[]] * len(ev))
            r['measures'][m]['common'] = {g: stats(ev if g == 'all' else ev[ev.cg == g], 'all', oks) for g in GRPS}
        r['common'] = r['measures']['orig']['common']


def main():
    S = json.load(open(os.path.join(OUT, 'div_exp', 'subsets.json')))
    reg = {r['id']: r for r in json.load(open(os.path.join(OUT, 'cap', 'iterations.json')))}
    runs, comps, test_comp, tes = [], {}, Counter(), {}
    for s in S['subsets']:
        it = 'rb__r2x_div%s_gt' % s['name'].replace('DIV_', '')
        p = os.path.join(OUT, 'cap', it, 'records.csv')
        r = dict({k: s[k] for k in ('name', 'K', 'seed', 'risk_events', 'ni_events', 'variants', 'd1', 'd2', 'dc', 'per_comp')}, it=it)
        if os.path.exists(p):
            d = load(it)
            tr, te = d[d.split == 'train'], d[d.split == 'test']
            # 11-03 (user): novelty (values, pairs, composition) judged on the 5 core dimensions only -- weather, lanes, ... no longer
            # move a record between groups; Table 1's value / pair diversity on the same 5 dimensions (event-weighted, as div_subsets)
            dims = list(CORE)
            c1, c2 = Counter(), Counter()
            for e, g in tr.groupby('event'):
                c1.update({t for v in g.v for t in tuples(v, dims, 1)})
                c2.update({t for v in g.v for t in tuples(v, dims, 2)})
            r['d1_all'], r['d2_all'] = r['d1'], r['d2']
            r['d1'], r['d2'] = dict(n=len(c1), eff=eff(c1)), dict(n=len(c2), eff=eff(c2))
            r['records'] = int(len(tr))
            # 11-03: a run that never predicts a single risk cell (train or test) -- flagged, excluded.  K20_s1: scores are normal, but the stage-1
            # classifier predicts 'I' for every object, and class I's SAOCP threshold 1 - q (0.73-0.88) is above every score (max 0.72)
            r['broken'] = bool(len(tr) and np.nansum(tr.pcells) == 0 and np.nansum(te.pcells) == 0)
            ce = defaultdict(set)
            for v, e in zip(tr.v, tr.event):
                ce[comp(v, CORE)].add(e)
            r['comps'] = {' | '.join(c): len(e) for c, e in ce.items()}
            for c in ce:
                comps.setdefault(' | '.join(c), dict(c=list(c)))
            if not test_comp:
                for v in te.v:
                    test_comp[' | '.join(comp(v, CORE))] += 1
            s1 = {t for v in tr.v for t in tuples(v, dims, 1)}
            s2 = {t for v in tr.v for t in tuples(v, dims, 2)}
            grp, unit = [], []
            for v in te.v:
                n1 = sorted(set(tuples(v, dims, 1)) - s1)
                n2 = sorted(set(tuples(v, dims, 2)) - s2)
                grp.append('new-value' if n1 else 'new-pair' if n2 else 'new-comp' if comp(v, CORE) not in ce else 'seen')
                unit.append([' | '.join(comp(v, CORE))])   # 11-03 (user): every group judged by the complete (core) composition
            te = te.assign(grp=grp, unit=unit)
            # 11-05: novelty order k = 1..5 (first order with an unseen sub-combination); 'comp' = every sub-combination of the values
            # it HAS is seen but the composition is not (a core dimension is missing or multi-valued); 'seen'.  full = all 5 core
            # dimensions tagged (only those records can be new at order 4 / 5 in the strict sense)
            sk = {k: {t for v in tr.v for t in tuples(v, dims, k)} for k in range(1, 6)}
            order = [next((str(k) for k in range(1, 6) if set(tuples(v, dims, k)) - sk[k]), None) or ('comp' if comp(v, CORE) not in ce else 'seen')
                     for v in te.v]
            full = np.array([all(k in v for k in CORE) for v in te.v])
            ev = te[np.isfinite(te.riou)]
            r['evaluated'] = bool(len(ev))
            r['label'] = reg.get(it, {}).get('label')
            r['measures'] = {}
            for m, (oks, _) in MEAS.items():
                tm = measure(te, it, m)
                if tm is None or (m != 'orig' and not np.isfinite(tm.riou).any()):
                    continue
                r['measures'][m] = dict(groups={g: stats(tm if g == 'all' else tm[tm.grp == g], g, oks) for g in GRPS})
                # 11-03 (user): every one of the run's K training compositions evaluated, on its own TRAINING records (the test split
                # covers only some of them, e.g. 11 / 40); fit to what was learned, not generalisation -- kept as a separate group
                tt = measure(tr.assign(unit=[[' | '.join(comp(v, CORE))] for v in tr.v]), it, m)
                r['measures'][m]['groups']['train-all'] = stats(tt, 'train-all', oks)
                # 11-05 (user, progressive framework): novelty ORDER per record = smallest k whose k-tuple of core values is unseen
                tm = tm.assign(ordr=order)
                r['measures'][m]['order'] = {str(k): stats(tm[tm.ordr == k], 'order', oks) for k in ORDERS}
                tf = tm[full]
                r['measures'][m]['order_full'] = {str(k): stats(tf[tf.ordr == k], 'order', oks) for k in ORDERS}
            r['groups'] = r['measures']['orig']['groups']
            tes[it] = te
        runs.append(r)
    common(runs, tes)
    for k, n in test_comp.items():
        comps.setdefault(k, dict(c=k.split(' | ')))['test_records'] = n
    out = dict(core=['風險物件類型', '風險物件方向', '風險物件橫向動作', '自車橫向動作', '路口'], pool_events=S['pool_events'],
               pool_comps=S['pool_comps'], U=S.get('U'), runs=runs,
               comps=[dict(k=k, **v) for k, v in sorted(comps.items(), key=lambda x: -sum(r.get('comps', {}).get(x[0], 0) for r in runs))])
    json.dump(clean(out), open(os.path.join(OUT, 'div_exp', 'summary.json'), 'w'), ensure_ascii=False)
    for r in runs:
        print(r['name'], r.get('records'), len(r.get('comps', {})), {g: (o['records'], o.get('riou')) for g, o in r.get('groups', {}).items()})


if __name__ == '__main__':
    main()
