"""Experiment D overview (fixed-budget composition coverage, user 2026-11-02) -> out/div_exp/budget_summary.json for /iso/budget.

Test groups are defined against the SHARED base (170 events), so every run is scored on the same records:
  seen      every condition pair of the record occurs in the base
  fillable  some pair is missing from the base, and every such pair occurs in the pool (the 160 events an arm can add from)
  unfill    some pair missing from the base is in neither base nor pool (no arm can add it; only new data collection can)
Per run: the coverage controls of bud_subsets.py, and, once evaluated, Risk-IoU per group with event-bootstrap 95 % intervals.
Targeted - Random: paired over the same test records (each arm = mean of its evaluated seeds), event-bootstrap 95 % interval.
"""
import json
import os

import numpy as np

from diversity import OUT, boot_mean, clean, load, tuples

GROUPS = ('seen', 'fillable', 'unfill', 'all')


def main():
    B = json.load(open(os.path.join(OUT, 'div_exp', 'budget.json')))
    F = load('rb__r2x_tyF463last_gt')
    dims = sorted({k for v in F.v for k in v})
    tr = F[F.split == 'train']
    base, pool = set(B['base']), set(B['pool'])
    pb = {t for v, e in zip(tr.v, tr.event) if e in base for t in tuples(v, dims, 2)}
    pp = {t for v, e in zip(tr.v, tr.event) if e in pool for t in tuples(v, dims, 2)}
    te = F[F.split == 'test'].reset_index(drop=True)
    grp = []
    for v in te.v:
        miss = set(tuples(v, dims, 2)) - pb
        grp.append('seen' if not miss else 'fillable' if miss <= pp else 'unfill')
    te = te.assign(grp=grp)[['variant', 'obj', 'event', 'grp']]
    sizes = {g: dict(records=int((te.grp == g).sum()) if g != 'all' else len(te),
                     events=int(te[te.grp == g].event.nunique()) if g != 'all' else int(te.event.nunique())) for g in GROUPS}
    reg = {r['id']: r for r in json.load(open(os.path.join(OUT, 'cap', 'iterations.json')))}
    runs, scores = [], {}
    base_vals = None
    for r in B['runs']:
        it = 'rb__r2x_div%s_gt' % r['name']
        o = {k: r[k] for k in ('name', 'arm', 'seed', 'base_events', 'added_events', 'risk_events', 'ni_events', 'variants', 'risk_variants',
                               'records', 'd1', 'd2', 'dc', 'missing_filled', 'missing_total', 'test_missing_filled', 'test_missing_total')}
        # value-distribution shift against the base: total-variation distance of the event share per single value (0 = identical)
        tot = sum(r['values'].values())
        share = {k: n / tot for k, n in r['values'].items()}
        if base_vals is None:
            base_vals = share
        o['tv_vs_base'] = 0.5 * sum(abs(share.get(k, 0) - base_vals.get(k, 0)) for k in set(share) | set(base_vals))
        o.update(it=it, label=reg.get(it, {}).get('label'), evaluated=False)
        p = os.path.join(OUT, 'cap', it, 'records.csv')
        if os.path.exists(p):
            d = load(it)
            x = te.merge(d[d.split == 'test'][['variant', 'obj', 'riou']], on=['variant', 'obj'], how='left')
            ev = x[np.isfinite(x.riou)]
            if len(ev):
                o['evaluated'] = True
                scores[r['name']] = x.riou.values
                o['groups'] = {}
                for g in GROUPS:
                    y = ev if g == 'all' else ev[ev.grp == g]
                    if len(y):
                        mu, lo, hi = boot_mean(y.riou, y.event)
                        o['groups'][g] = dict(records=len(y), events=int(y.event.nunique()), riou=mu, ci=[lo, hi])
        runs.append(o)
    # paired Targeted - Random on the same records
    diff = {}
    arm = lambda a: [scores[n] for n in scores if n.startswith(a)]
    if arm('Btgt') and arm('Brand'):
        dlt = np.nanmean(arm('Btgt'), axis=0) - np.nanmean(arm('Brand'), axis=0)
        for g in GROUPS:
            m = np.isfinite(dlt) & ((te.grp == g).values if g != 'all' else True)
            if m.sum():
                mu, lo, hi = boot_mean(dlt[m], te.event.values[m])
                diff[g] = dict(records=int(m.sum()), d=mu, ci=[lo, hi], seeds=[len(arm('Btgt')), len(arm('Brand'))])
    out = dict(n_base=B['n_base'], budget=B['budget'], pool=len(B['pool']), ni=len(B['ni']), missing=B['missing'],
               test_missing=B['test_missing'], sizes=sizes, runs=runs, diff=diff)
    json.dump(clean(out), open(os.path.join(OUT, 'div_exp', 'budget_summary.json'), 'w'), ensure_ascii=False)
    print(sizes)
    for o in runs:
        print(o['name'], o['records'], round(o['tv_vs_base'], 3), {g: (v['records'], round(v['riou'], 3)) for g, v in o.get('groups', {}).items()})
    print(diff)


if __name__ == '__main__':
    main()
