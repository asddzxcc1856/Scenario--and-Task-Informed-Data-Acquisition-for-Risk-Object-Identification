"""Tests every rule in rules.py against the combinations that really occur in RiskBench and MCR (out/scen_vectors.jsonl): any
observed pair a rule flags is either a wrong rule or a wrong label.  Also counts the observed value pairs per dimension pair.
Writes out/data_pairs.csv (dim_a, val_a, dim_b, val_b, rb, mcr) and out/rule_vs_data.csv."""
import itertools
import json
import os
from collections import Counter

import pandas as pd

import rules as R

HERE = os.path.dirname(os.path.abspath(__file__))
R.load_ugen(os.path.join(HERE, 'out', 'values.csv'))
pairs = {'rb': Counter(), 'mcr': Counter()}
hits = Counter(); ex = {}
for line in open(os.path.join(HERE, 'out', 'scen_vectors.jsonl')):
    s = json.loads(line)
    items = sorted((d, p) for d, ps in s['v'].items() for p in ps)
    for (da, pa), (db, pb) in itertools.combinations(items, 2):
        if da == db:
            continue
        pairs[s['ds']][(da, pa, db, pb)] += 1
for ds, c in pairs.items():
    for (da, pa, db, pb), n in c.items():
        v = R.violations({da: pa, db: pb})
        for r in v:
            hits[(r, ds)] += n
            ex.setdefault((r, ds), (da, pa, db, pb, n))
rows = [dict(dim_a=k[0], val_a=k[1], dim_b=k[2], val_b=k[3], rb=pairs['rb'].get(k, 0), mcr=pairs['mcr'].get(k, 0))
        for k in set(pairs['rb']) | set(pairs['mcr'])]
pd.DataFrame(rows).to_csv(os.path.join(HERE, 'out', 'data_pairs.csv'), index=False)
out = [dict(rule=r, ds=ds, scen_pairs=n, example=' ⨯ '.join(x.split(' > ')[-1] for x in (ex[(r, ds)][1], ex[(r, ds)][3])),
            example_dims=ex[(r, ds)][0] + ' ⨯ ' + ex[(r, ds)][2]) for (r, ds), n in hits.items()]
pd.DataFrame(out).to_csv(os.path.join(HERE, 'out', 'rule_vs_data.csv'), index=False)
print('observed distinct value pairs: rb %d, mcr %d, union %d' % (len(pairs['rb']), len(pairs['mcr']), len(rows)))
print('rules %d; rules flagging observed pairs: %s' % (len(R.RULES), out or 'none'))
