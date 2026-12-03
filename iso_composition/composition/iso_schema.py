"""ISO-to-Model Analysis Schema (user 11-22 pasted plan, section 12: one shared label specification before any CKA / probe / attribution).

One row per attribute = every ISO 34504 dimension of out/dims.csv (67, role ego / risk / scene) + the non-ISO dataset metadata the
DET experiments vary (town, CARLA weather preset, light, traffic-density preset, input configuration).  Per row:
  identity        attribute_id, iso34504_path, role, category
  standards       pegasus_layer (PEGASUS six layers, our assignment; behaviour = L4, user 10-27), iso34503_class (ODD taxonomy class;
                  '-' = 34504-only dynamic-entity tag, not an ODD attribute), iso_reference
  data state      levels observed per split, from out/scen_vectors.jsonl (record = scenario x risk object) joined to the DET split of
                  out/bpt/records.parquet (cs_split train / test; events = recording events, the independence unit);
                  per level: records and events in DET-train / DET-test, MCR records
  observability   source of the tag (label = dataset annotation, derived = rule on trajectories / map; iso_tags.csv rule names),
                  missing_reason for '(none)'
  use             status (varying / constant / absent in RB), in_core5, in_d3 (D1 type / D2 behaviour / D3 junction), probe_ok
                  (>= 2 levels each with >= MIN_TR train events and >= MIN_TE test events), ood_rule (how a hold-out on it can be built)
    python iso_schema.py   -> out/schema/iso_schema.csv, iso_schema.json"""
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from diversity import OUT

TAGS = '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/six_layer/iso_coverage/out/iso_tags.csv'
SD = os.path.join(OUT, 'schema')
MIN_TR, MIN_TE = 10, 5
CORE5 = {'risk|Dynamic entity > Road user type', 'risk|Dynamic entity > State or initial state > (Initial) direction',
         'risk|Dynamic entity > Lateral action', 'ego|Dynamic entity > Lateral action', 'scene|Scenery > Junctions'}
D3 = {'risk|Dynamic entity > Road user type': 'D1 type', 'risk|Dynamic entity > Lateral action': 'D2 behaviour (lateral action; Static if standing still)',
      'risk|Dynamic entity > Longitudinal action': 'D2 behaviour (Standing still -> Static)', 'scene|Scenery > Junctions': 'D3 junction'}

# PEGASUS layer and ISO 34503 ODD class per ISO 34504 category (path after the role)
def layer(path):
    p = path.split('|', 1)[1]
    if p.startswith('Dynamic entity'):
        return 'L4', '-'
    if p.startswith('Environment conditions > Traffic density'):
        return 'L4', 'Dynamic elements > Traffic > Density'
    if p.startswith('Environment conditions > Connectivity'):
        return 'L6', p.replace('Environment conditions', 'Environmental conditions')
    if p.startswith('Environment conditions'):
        return 'L5', p.replace('Environment conditions', 'Environmental conditions')
    if p.startswith('Scenery > Temporary road structure'):
        return 'L3', 'Scenery > Temporary road structures'
    if p.startswith('Scenery > Drivable area surface > Drivable area induced surface condition'):
        return 'L5', 'Scenery > Drivable area > Drivable area surface > Induced surface condition'
    if any(p.startswith('Scenery > ' + k) for k in ('Drivable area signs', 'Special structures', 'Road surface marking')):
        return 'L2', p
    return 'L1', p


MISSING = {'Dynamic entity > Lateral action': 'risk object not moving laterally / static class (ISO lateral action not applicable)',
           'Dynamic entity > State or initial state': 'rule needs a moving risk object with a trajectory; static objects get none',
           'Dynamic entity > Collision information': 'no collision label for this object (non-collision scenario types)',
           'Dynamic entity > Road user type': 'class outside the ISO type list (e.g. unmapped prop)',
           'Scenery > Junctions': 'not at a junction (straight / unspecified road) or custom town without xodr',
           'Scenery > Lane specification': 'custom town without xodr (no map) or ego not on a mapped lane',
           'Scenery > Drivable area geometry': 'only tagged when the map shows a straight segment',
           'Scenery > Drivable area surface': 'dry preset (Clear / Cloudy): no induced surface condition',
           'Scenery > Temporary road structure': 'no road work / signage in the scenario',
           'Scenery > Drivable area signs': 'no warning sign in the scenario',
           'Scenery > Special structures': 'no pedestrian crossing at the risk location',
           'Dynamic entity > Visibility': 'not occluded (only full blockage is tagged)',
           'Dynamic entity > Longitudinal action': 'moving object (only Standing still is tagged for risk objects)',
           'Dynamic entity > Role with respect to the subject vehicle': 'role only tagged for following vehicles'}


def short(v):
    return v.split(' > ')[-1]


def main():
    dims = pd.read_csv(os.path.join(OUT, 'dims.csv'))
    V = [json.loads(x) for x in open(os.path.join(OUT, 'scen_vectors.jsonl'))]
    V = [r for r in V if r['obj'] != '']
    rec = pd.read_parquet(os.path.join(OUT, 'bpt', 'records.parquet'))
    sp = {(v, int(o)): (s, e) for v, o, s, e in zip(rec.variant, rec.obj, rec.cs_split, rec.event)}
    tags = pd.read_csv(TAGS, usecols=['dataset', 'path', 'source', 'rule'])
    tags['cat'] = tags.path.str.split(' > ').str[:2].str.join(' > ')
    # per dim: levels -> {split: (records, events)}
    cnt = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    nrec = defaultdict(int)
    for r in V:
        if r['ds'] == 'rb':
            k = sp.get((r['key'], int(float(r['obj']))))
            if k is None:
                continue
            split, ev = 'det_' + k[0], k[1]
        else:
            split, ev = 'mcr', r['key']
        nrec[split] += 1
        rid = (r['key'], r['obj'])
        for d in dims.dim:
            vals = r['v'].get(d) or ['(none)']
            for v in vals:
                cnt[d][short(v)][split + '_r'].add(rid)
                cnt[d][short(v)][split + '_e'].add(ev)
    rows = []
    for _, d in dims.iterrows():
        L, odd = layer(d.dim)
        lv = []
        for v, c in sorted(cnt[d.dim].items(), key=lambda kv: -len(kv[1]['det_train_r'])):
            lv.append(dict(value=v, tr_rec=len(c['det_train_r']), tr_ev=len(c['det_train_e']), te_rec=len(c['det_test_r']), te_ev=len(c['det_test_e']),
                           mcr_rec=len(c['mcr_r'])))
        real = [x for x in lv if x['value'] != '(none)' and x['tr_rec'] + x['te_rec'] > 0]
        nlev = len([x for x in lv if x['tr_rec'] + x['te_rec'] > 0])
        status = 'absent' if not real else 'constant' if nlev < 2 else 'varying'
        ok = [x for x in lv if x['tr_ev'] >= MIN_TR and x['te_ev'] >= MIN_TE]
        cat = ' > '.join(d.dim.split('|', 1)[1].split(' > ')[:2])
        src = tags[(tags.dataset == 'rb') & (tags.cat == cat)]
        srcs = ', '.join('%s (%s)' % (s, ', '.join(sorted(g.rule.unique()))) for s, g in src.groupby('source')) if len(src) else ''
        mk = next((m for k, m in MISSING.items() if cat.startswith(k) or d.dim.split('|', 1)[1].startswith(k)), '')
        if d.dim == 'scene|Scenery > Junctions':
            ood = 'D3 hold-out: 28 fixed type|behaviour|junction compositions, whole events held out (d3h summary.json)'
        elif d.dim in ('risk|Dynamic entity > Road user type', 'risk|Dynamic entity > Lateral action', 'risk|Dynamic entity > Longitudinal action'):
            ood = 'part of the D3 composition hold-out (event level)'
        elif L == 'L5':
            ood = 'varies WITHIN events (weather variants of one event): value hold-out = drop those variants from training; test events stay disjoint'
        elif status == 'varying':
            ood = 'event-level attribute: value / pair hold-out by events possible if >= %d test events per level' % MIN_TE
        else:
            ood = 'not testable in RB (absent or constant)'
        rows.append(dict(attribute_id=d.dim, iso_reference='ISO 34504:2024 ' + d.category, iso34504_path=d.dim.split('|', 1)[1], role=d.role,
                         category=d.category, pegasus_layer=L, iso34503_class=odd, kind='ISO 34504 tag', status=status, n_levels=nlev,
                         levels=lv, probe_ok=len(ok) >= 2, probe_levels=len(ok), in_core5=d.dim in CORE5, in_d3=D3.get(d.dim, ''),
                         observability=srcs or ('not produced by the tagger' if status == 'absent' else ''), missing_reason=mk, ood_rule=ood))
    # non-ISO metadata the DET experiments vary
    rb = [r for r in V if r['ds'] == 'rb' and (r['key'], int(float(r['obj']))) in sp]
    meta = pd.DataFrame([dict(variant=r['key'], obj=r['obj'], split=sp[(r['key'], int(float(r['obj'])))][0], event=sp[(r['key'], int(float(r['obj'])))][1]) for r in rb])
    w = meta.variant.str.split('_').str[-3]
    meta['town'] = 'Town' + meta.variant.str.split('_').str[0].str.zfill(2)
    meta['weather_preset'] = w
    meta['light'] = np.where(w.str.endswith('Sunset'), 'Sunset', 'Noon')
    meta['density_preset'] = meta.variant.str.split('_').str[-2]
    MD = [('town', 'L1', '-', 'dataset metadata (variant name); not an ISO 34504 tag', 'nested in events: hold-out = whole towns (few targets per town)'),
          ('weather_preset', 'L5', 'Environmental conditions > Weather / Illumination', 'CARLA preset (variant name); ISO Rainfall + Cloudiness + induced surface are derived from it',
           'within events: drop preset variants from training'),
          ('light', 'L5', 'Environmental conditions > Illumination > Time of the day', 'from the preset name; ISO Time of the day tags BOTH as Daytime (sun altitude rule) -> Sunset is not an ISO value here',
           'within events'),
          ('density_preset', 'L4', 'Dynamic elements > Traffic > Density', 'variant name; ISO Traffic density tag says Low for ~98 % of records (known tagger limit) -> use the preset',
           'within events')]
    for f, L, odd, obs, ood in MD:
        lv = []
        for v, g in meta.groupby(f):
            lv.append(dict(value=v, tr_rec=int((g.split == 'train').sum()), tr_ev=int(g[g.split == 'train'].event.nunique()), te_rec=int((g.split == 'test').sum()),
                           te_ev=int(g[g.split == 'test'].event.nunique()), mcr_rec=0))
        ok = [x for x in lv if x['tr_ev'] >= MIN_TR and x['te_ev'] >= MIN_TE]
        rows.append(dict(attribute_id='meta|' + f, iso_reference='-', iso34504_path='-', role='scene', category=f, pegasus_layer=L, iso34503_class=odd,
                         kind='dataset metadata', status='varying', n_levels=len(lv), levels=lv, probe_ok=len(ok) >= 2, probe_levels=len(ok), in_core5=False,
                         in_d3='', observability=obs, missing_reason='', ood_rule=ood))
    rows.append(dict(attribute_id='input|configuration', iso_reference='-', iso34504_path='-', role='model', category='input configuration', pegasus_layer='(not a scene layer)',
                     iso34503_class='-', kind='evaluation condition', status='constant', n_levels=1,
                     levels=[dict(value='front camera 3 frames + GT boxes (arm A)', tr_rec=0, tr_ev=0, te_rec=0, te_ev=0, mcr_rec=0)], probe_ok=False, probe_levels=0,
                     in_core5=False, in_d3='', observability='set by the evaluation script (p1_common arm A)', missing_reason='',
                     ood_rule='separate axis (old L6 "camera-only"): report apart from scene-attribute OOD'))
    os.makedirs(SD, exist_ok=True)
    out = dict(records=dict(nrec), min_tr=MIN_TR, min_te=MIN_TE, rows=rows,
               summary=dict(iso_dims=int(len(dims)), varying=sum(r['status'] == 'varying' and r['kind'] == 'ISO 34504 tag' for r in rows),
                            constant=sum(r['status'] == 'constant' and r['kind'] == 'ISO 34504 tag' for r in rows),
                            absent=sum(r['status'] == 'absent' for r in rows), probe_ok=sum(r['probe_ok'] for r in rows),
                            by_layer={L: sum(r['pegasus_layer'] == L and r['status'] == 'varying' for r in rows) for L in ('L1', 'L2', 'L3', 'L4', 'L5', 'L6')}))
    json.dump(out, open(os.path.join(SD, 'iso_schema.json'), 'w'), indent=1)
    flat = pd.DataFrame([dict({k: v for k, v in r.items() if k != 'levels'}, levels=' | '.join('%s (tr %d ev / te %d ev)' % (x['value'], x['tr_ev'], x['te_ev']) for x in r['levels']))
                         for r in rows])
    flat.to_csv(os.path.join(SD, 'iso_schema.csv'), index=False)
    print(json.dumps(out['summary']), out['records'])
    print(flat[flat.status == 'varying'][['attribute_id', 'pegasus_layer', 'n_levels', 'probe_levels', 'in_core5', 'in_d3']].to_string())


if __name__ == '__main__':
    main()
