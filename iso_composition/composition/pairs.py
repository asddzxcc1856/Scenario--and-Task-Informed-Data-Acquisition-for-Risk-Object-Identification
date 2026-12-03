"""Step 3 of the composition study: the candidate value space and every cross-dimension value pair, classified as
  U       one of the two values cannot be generated (unary rule: CARLA cannot, or the value does not apply to that role)
  conflict  a pair rule fires (rules.py)
  rb / mcr / both  observed together in a real scenario (check_data.py, per risk object)
  open    allowed by the rules but in neither dataset -> must be generated and executed in CARLA
Also the user's 9 x 12 x 5 category grid: for every (Dynamic entity category, Scenery category, Environment category) the number of
value triples that are allowed / observed, with the subject vehicle and the risk object both counted (role-tagged values).
Values are tagged with how CARLA makes them: 內建 / 自訂腳本 / 自訂地圖 (carla_view.gen()).
Writes out/value_space.csv, out/pairs_summary.csv, out/grid.csv.  Run: CRTP python pairs.py"""
import itertools
import os
from collections import Counter, defaultdict
from multiprocessing import Pool

import pandas as pd

import rules as R

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
R.load_ugen(os.path.join(OUT, 'values.csv'))


def values():
    v = pd.read_csv(os.path.join(OUT, 'values.csv')).fillna('')
    d = pd.read_csv(os.path.join(OUT, 'dims.csv'))
    rows = []
    for r in d.itertuples():
        dm = r.dim.split('|', 1)[1]
        for x in v[v.dim == dm].itertuples():
            k = '%s|%s' % (r.role, dm)
            ok = not R.violations({k: x.path})
            rows.append(dict(dim=k, group=r.group, category=r.category, role=r.role, path=x.path, gen=x.gen, how=x.how, ok=ok,
                             why='' if ok else ','.join(R.violations({k: x.path}))))
    return pd.DataFrame(rows)


def observed():
    p = pd.read_csv(os.path.join(OUT, 'data_pairs.csv'))
    o = {}
    for r in p.itertuples():
        k = frozenset([(r.dim_a, r.val_a), (r.dim_b, r.val_b)])
        o[k] = ('both' if r.rb and r.mcr else 'rb' if r.rb else 'mcr')
    return o


def classify(a, b, obs):
    if a[2] is False or b[2] is False:
        return 'U'
    if R.violations({a[0]: a[1], b[0]: b[1]}):
        return 'conflict'
    return obs.get(frozenset([(a[0], a[1]), (b[0], b[1])]), 'open')


def count_triples(job):
    """allowed value triples (no rule fires on the triple) for one Dynamic entity category against every Scenery x Environment category"""
    ca, xa, sc_list, env_list = job
    out = {}
    for cb, xb in sc_list:
        for cc, xc in env_list:
            out[(cb, cc)] = sum(1 for a, b, c in itertools.product(xa, xb, xc) if a[0] != b[0] and not R.violations(dict([a, b, c])))
    return ca, out


def main():
    V = values()
    V.to_csv(os.path.join(OUT, 'value_space.csv'), index=False)
    obs = observed()
    items = [(r.dim, r.path, bool(r.ok), r.group, r.category, r.role) for r in V.itertuples()]
    cnt = Counter(); grid = defaultdict(Counter); dimpair = defaultdict(Counter)
    rstat = defaultdict(list)
    for a, b in itertools.combinations(items, 2):
        if a[0] == b[0]:
            continue
        c = classify(a, b, obs)
        if c == 'conflict':
            for rid in R.violations({a[0]: a[1], b[0]: b[1]}):
                rstat[rid].append((a[0], a[1], b[0], b[1]))
        cnt[c] += 1
        dimpair[(a[0], b[0])][c] += 1
    print('values: %d (allowed %d); cross-dimension value pairs %d' % (len(V), V.ok.sum(), sum(cnt.values())))
    for k in ('U', 'conflict', 'both', 'rb', 'mcr', 'open'):
        print('  %-8s %7d' % (k, cnt[k]))
    import json as _j
    _j.dump({k: dict(n=len(v), ex=v[:12]) for k, v in rstat.items()}, open(os.path.join(OUT, 'rule_pairs.json'), 'w'), ensure_ascii=False)
    pd.DataFrame([dict(dim_a=a, dim_b=b, **c) for (a, b), c in dimpair.items()]).fillna(0).to_csv(os.path.join(OUT, 'pairs_summary.csv'), index=False)
    # 9 x 12 x 5 grid of categories (Dynamic entity categories once per role)
    ok = V[V.ok]
    by = {g: ok[ok.group == g] for g in ('Dynamic entity', 'Scenery', 'Environment conditions')}
    obsv = defaultdict(set)
    import json
    for line in open(os.path.join(OUT, 'scen_vectors.jsonl')):
        s = json.loads(line)
        it = [(d, p) for d, ps in s['v'].items() for p in ps]
        de = [x for x in it if ' > ' in x[1] and x[1].startswith('Dynamic entity')]
        scn = [x for x in it if x[1].startswith('Scenery')]
        env = [x for x in it if x[1].startswith('Environment conditions')]
        for a, b, c in itertools.product(de, scn, env):
            obsv[(a[1].split(' > ')[1], b[1].split(' > ')[1], c[1].split(' > ')[1])].add((a, b, c, s['ds']))
    with Pool(16) as pool:
        allowed = dict(pool.map(count_triples, [(ca, list(zip(xa.dim, xa.path)), [(cb, list(zip(xb.dim, xb.path))) for cb, xb in by['Scenery'].groupby('category')],
                                                [(cc, list(zip(xc.dim, xc.path))) for cc, xc in by['Environment conditions'].groupby('category')])
                                               for ca, xa in by['Dynamic entity'].groupby('category')]))
    rows = []
    for (ca, xa), (cb, xb), (cc, xc) in itertools.product(by['Dynamic entity'].groupby('category'), by['Scenery'].groupby('category'),
                                                         by['Environment conditions'].groupby('category')):
        o = obsv.get((ca, cb, cc), set())
        rows.append(dict(de=ca, sc=cb, env=cc, n_values=(len(xa), len(xb), len(xc)), allowed_raw=len(xa) * len(xb) * len(xc), allowed=allowed[ca][(cb, cc)],
                         rb=len({(a, b, c) for a, b, c, ds in o if ds == 'rb'}), mcr=len({(a, b, c) for a, b, c, ds in o if ds == 'mcr'})))
    G = pd.DataFrame(rows)
    G.to_csv(os.path.join(OUT, 'grid.csv'), index=False)
    print('category triples %d (allowed value triples %d); with any observed value triple: rb %d, mcr %d, either %d; value triples observed %d' % (
        len(G), G.allowed.sum(), (G.rb > 0).sum(), (G.mcr > 0).sum(), ((G.rb > 0) | (G.mcr > 0)).sum(), G[['rb', 'mcr']].max(axis=1).sum()))


if __name__ == '__main__':
    main()
