"""Step 1 of the composition study (user 2026-10-29): a complete scenario = one value in every dimension of the three ISO 34504
groups Dynamic entity (9 categories, once for the subject vehicle and once for the risk object), Scenery (12) and Environment
conditions (5).  A category whose children are independent facets (e.g. Weather = wind + precipitation) is split into one dimension
per facet; every dimension can also be "none / not specified".  Values are leaf tags; tags CARLA cannot generate even with custom
scripts or maps (carla_view.gen() == 'U') are kept but flagged.
Reads ../carla_feasibility/carla_feasibility.csv and the verified per-scenario tags (iso_coverage/out/iso_tags.csv).
Writes out/dims.csv (dimension, values, CARLA status, data coverage) and out/scen_vectors.jsonl (one record per scenario: dim -> tags).
Run: /home/hcis-s25/miniconda3/envs/CRTP/bin/python dims.py"""
import json
import os
import sys
from collections import defaultdict

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FEAS = os.path.join(HERE, '..', 'carla_feasibility', 'carla_feasibility.csv')
TAGS = '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/six_layer/iso_coverage/out/iso_tags.csv'
sys.path.insert(0, '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/eval_framework')
GROUPS = ('Dynamic entity', 'Scenery', 'Environment conditions')
# categories whose level-3 children are independent facets (several can hold at once); the others are one exclusive choice
FACETED = {'State or initial state', 'Enhancing conspicuity', 'Drivable area geometry', 'Lane specification', 'Drivable area edge',
           'Road surface marking', 'Drivable area surface', 'Weather', 'Illumination', 'Connectivity'}
ROLES = {'Dynamic entity': ('ego', 'risk'), 'Scenery': ('scene',), 'Environment conditions': ('scene',)}
ROLE_OF = {'subject vehicle': 'ego', 'risk object': 'risk', 'scene': 'scene'}


def dim_of(path):
    """ISO leaf path -> dimension name (group > category [> facet])"""
    p = path.split(' > ')
    if p[2] == 'Precipitation' and len(p) > 4:          # rainfall / snowfall / freezing rain are separate facets
        return ' > '.join(p[:4])
    if p[1] in FACETED and len(p) > 3:
        return ' > '.join(p[:3])
    return ' > '.join(p[:2])


def load_values():
    from carla_view import gen
    d = pd.read_csv(FEAS).fillna('')
    d = d[d.group.isin(GROUPS) & (d.leaf == True) & (d.kind == 'tag') & d.status.ne('M')]
    d['gen'] = [gen(r)[0] for r in d.itertuples()]
    d['how'] = [gen(r)[1] for r in d.itertuples()]
    d['dim'] = d.path.map(dim_of)
    return d


def main():
    v = load_values()
    leaf = set(v.path)
    t = pd.read_csv(TAGS)
    t = t[t.path.isin(leaf)]
    t['role'] = t.role.map(ROLE_OF)
    t['dim'] = t.path.map(dim_of)
    t['g'] = t.path.str.split(' > ').str[0]
    t = t[(t.g != 'Dynamic entity') | t.role.isin(['ego', 'risk'])]
    t.loc[t.g != 'Dynamic entity', 'role'] = 'scene'
    vec = defaultdict(lambda: defaultdict(set))
    for r in t.itertuples():
        vec[(r.dataset, r.key)]['%s|%s' % (r.role, r.dim)].add(r.path)
    # one record per (scenario, risk object): scene + subject vehicle + that risk object (MCR has 2-4 risk objects per scenario)
    obj = defaultdict(lambda: defaultdict(set))
    for r in t[t.role == 'risk'].itertuples():
        obj[(r.dataset, r.key, r.obj)]['risk|' + r.dim].add(r.path)
    base = {k: {a: b for a, b in x.items() if not a.startswith('risk|')} for k, x in vec.items()}
    with open(os.path.join(HERE, 'out', 'scen_vectors.jsonl'), 'w') as f:
        done = set()
        for (ds, k, o), x in obj.items():
            y = dict(base[(ds, k)]); y.update(x); done.add((ds, k))
            f.write(json.dumps(dict(ds=ds, key=k, obj=str(o), v={a: sorted(b) for a, b in y.items()})) + '\n')
        for (ds, k), x in base.items():
            if (ds, k) not in done:
                f.write(json.dumps(dict(ds=ds, key=k, obj='', v={a: sorted(b) for a, b in x.items()})) + '\n')
    rows = []
    for (g, c, dm), x in v.groupby(['group', 'category', 'dim'], sort=False):
        for role in ROLES[g]:
            col = '%s|%s' % (role, dm)
            cov = {ds: sum(1 for (d2, _), y in vec.items() if d2 == ds and col in y) for ds in ('rb', 'mcr')}
            used = {ds: sorted({p for (d2, _), y in vec.items() if d2 == ds for p in y.get(col, ())}) for ds in ('rb', 'mcr')}
            rows.append(dict(dim=col, group=g, category=c, role=role, n_values=len(x), n_gen=int((x.gen == 'G').sum()),
                             values=' | '.join(x.path.str.split(' > ').str[-1]), u_values=' | '.join(x[x.gen == 'U'].path.str.split(' > ').str[-1]),
                             rb_scen=cov['rb'], mcr_scen=cov['mcr'], rb_values=len(used['rb']), mcr_values=len(used['mcr'])))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(HERE, 'out', 'dims.csv'), index=False)
    v.to_csv(os.path.join(HERE, 'out', 'values.csv'), index=False)
    n = {ds: sum(1 for (d2, _) in vec if d2 == ds) for ds in ('rb', 'mcr')}
    print('dimensions %d (DE %d x2 roles, Scenery %d, Env %d); scenarios rb %d mcr %d' % (
        len(D), (D.group == 'Dynamic entity').sum() // 2, (D.group == 'Scenery').sum(), (D.group == 'Environment conditions').sum(), n['rb'], n['mcr']))
    print(D[['dim', 'n_values', 'n_gen', 'rb_scen', 'rb_values', 'mcr_scen', 'mcr_values']].to_string())


if __name__ == '__main__':
    main()
