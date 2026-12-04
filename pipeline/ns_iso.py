"""ISO 34504 composition (D1 risk-object type | D2 behaviour | D3 junction/road geometry) of every RiskBench scenario of the new split.
Same definitions as bpt_space.py (cs_space.d1, diversity.short).  A scenario with several risk objects takes the composition of its first risk object
(lowest object id); a scenario without a risk object (non-interactive) takes 'no risk object|-|<junction>'.   python ns_iso.py -> out/newsplit/comp.json"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
O = os.path.join(HERE, 'out', 'newsplit')
K_LAT, K_LON = 'risk|Dynamic entity > Lateral action', 'risk|Dynamic entity > Longitudinal action'
K_JCT, K_GEOM = 'scene|Scenery > Junctions', 'scene|Scenery > Drivable area geometry > Horizontal plane'


def build():
    from cs_space import STATIC, d1
    from diversity import short
    seen = {}
    for l in open(os.path.join(HERE, 'out', 'scen_vectors.jsonl')):
        d = json.loads(l)
        if d['ds'] != 'rb':
            continue
        v = {k: tuple(x) for k, x in d['v'].items()}
        j = [short(x) for x in v.get(K_JCT, ())]
        jct = 'Crossroad' if len(j) > 1 else j[0] if j else ('No junction, straight' if v.get(K_GEOM) else 'No junction, unspecified')
        try:
            t, _ = d1(v)
        except Exception:
            t = None
        if t is None:
            c = 'no risk object|-|' + jct
        else:
            lat = v.get(K_LAT, ())
            motion = 'Static' if (v.get(K_LON) or t in STATIC) else 'Moving' if len(lat) == 1 else None
            beh = 'Static' if motion == 'Static' else short(lat[0]) if motion == 'Moving' else 'Unspecified'
            c = '%s|%s|%s' % (t, beh, jct)
        o = float(d['obj']) if str(d['obj']).replace('.', '').isdigit() else 1e18
        if d['key'] not in seen or o < seen[d['key']][0]:
            seen[d['key']] = (o, c)
    return {k: c for k, (o, c) in seen.items()}


if __name__ == '__main__':
    comp = build()
    json.dump(comp, open(os.path.join(O, 'comp.json'), 'w'))
    pool = json.load(open(os.path.join(O, 'pool.json')))
    import collections
    for sp in ('train', 'val'):
        cs = collections.Counter(comp.get(r['name']) for r in pool if r['split'] == sp)
        print(sp, 'scenarios', sum(cs.values()), 'compositions', len(cs), 'missing', cs.get(None, 0), 'top', cs.most_common(4))
