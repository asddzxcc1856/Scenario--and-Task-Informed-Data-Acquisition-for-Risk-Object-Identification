"""Condition counts per ISO 34504 category and the combination counts they multiply to (user 2026-10-29).
Per category (Dynamic entity counted once per role: ego, risk object): ISO leaf conditions, CARLA-generable conditions, conditions seen
in RiskBench / MCR (any value path under the category in out/scen_vectors.jsonl, one record per scenario x risk object), and the
number of distinct value combinations of that category actually seen.  Products: choose one condition per category, multiplied
over categories (the naive combination space); "seen" = number of distinct complete records in the data.
Writes out/category_counts.csv, out/combo_space.json.   Run: CRTP python counts.py"""
import json
from functools import reduce
import os
from collections import defaultdict

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
GROUPS = ('Dynamic entity', 'Scenery', 'Environment conditions')
ROLE_OF = {'Dynamic entity': ('ego', 'risk'), 'Scenery': ('scene',), 'Environment conditions': ('scene',)}


def prod(it):
    return reduce(lambda a, b: a * b, it, 1)


def main():
    V = pd.read_csv(os.path.join(OUT, 'values.csv'))
    S = [json.loads(x) for x in open(os.path.join(OUT, 'scen_vectors.jsonl'))]
    seen = defaultdict(set)          # (ds, role, group, category) -> condition paths seen
    combo = defaultdict(set)         # (ds, role, group, category) -> distinct value tuples of that category
    full = defaultdict(set)          # ds -> distinct complete records
    for r in S:
        per = defaultdict(set)
        for k, ps in r['v'].items():
            role = k.split('|')[0]
            for p in ps:
                g, c = p.split(' > ')[:2]
                seen[(r['ds'], role, g, c)].add(p); per[(role, g, c)].add(p)
        for (role, g, c), ps in per.items():
            combo[(r['ds'], role, g, c)].add(tuple(sorted(ps)))
        full[r['ds']].add(tuple(sorted((k, tuple(sorted(v))) for k, v in r['v'].items())))
    rows = []
    for g in GROUPS:
        cats = list(dict.fromkeys(V[V.group == g].category))
        for role in ROLE_OF[g]:
            for c in cats:
                x = V[(V.group == g) & (V.category == c)]
                row = dict(group=g, role=role, category=c, n_iso=len(x), n_gen=int((x.gen == 'G').sum()))
                for ds in ('rb', 'mcr'):
                    row['n_' + ds] = len(seen[(ds, role, g, c)])
                    row['combo_' + ds] = len(combo[(ds, role, g, c)])
                row['n_any'] = len(seen[('rb', role, g, c)] | seen[('mcr', role, g, c)])
                rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, 'category_counts.csv'), index=False)
    # products: categories with 0 conditions seen are left out of the "seen" product (they would make it 0) and listed
    sp = {}
    for (g, role), x in D.groupby(['group', 'role'], sort=False):
        k = g + ('' if role == 'scene' else ' (' + role + ')')
        sp[k] = {c: prod(int(v) for v in x[c] if v > 0) for c in ('n_iso', 'n_gen', 'n_rb', 'n_mcr', 'n_any')}
        sp[k]['zero'] = {c: list(x.category[x[c] == 0]) for c in ('n_rb', 'n_mcr', 'n_any')}
    tot = {c: prod(v[c] for v in sp.values()) for c in ('n_iso', 'n_gen', 'n_rb', 'n_mcr', 'n_any')}
    res = dict(groups=sp, total=tot, records={ds: sum(1 for r in S if r['ds'] == ds) for ds in ('rb', 'mcr')},
               distinct_records={ds: len(full[ds]) for ds in ('rb', 'mcr')})
    json.dump(res, open(os.path.join(OUT, 'combo_space.json'), 'w'), indent=1)
    pd.set_option('display.width', 200)
    print(D.to_string(index=False))
    for k, v in sp.items():
        print('%-34s ' % k + '  '.join('%s %.3g' % (c, v[c]) for c in ('n_iso', 'n_gen', 'n_rb', 'n_mcr', 'n_any')))
    print('TOTAL', {c: '%.3g' % v for c, v in tot.items()}, res['records'], res['distinct_records'])


if __name__ == '__main__':
    main()
