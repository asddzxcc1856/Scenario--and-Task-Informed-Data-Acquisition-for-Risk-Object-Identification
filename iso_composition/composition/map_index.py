"""Step 4a: index the 8 shipped CARLA 0.9.16 towns by the ISO 34504 Scenery values that hold at each driving-lane waypoint (every 5 m),
so the executor can pick a place that satisfies a scenario's scenery.  Offline (carla.Map from the OpenDRIVE file, no server):
    /media/hcis-s25/data/wang/RiskBench/Brake/lb21_venv/bin/python3.12 map_index.py
Per waypoint: number of driving lanes in the cross-section (both directions, as iso_map.py), the minimum over the next 50 m, lane types
in the cross-section, horizontal geometry (heading change over the next 30 m > 15 deg = curved), vertical geometry (height change over
30 m > 1 m), divided / undivided, pavements, drivable-area type, the first junction within 50 m ahead (T / Y / crossroad / other from
the number and angles of legs, roundabout = Town03 ring), pedestrian crossing within 40 m ahead, regulatory signs within 40 m, lane
markings of the lane.  Writes out/map_index.jsonl (town, road, lane, s, x, y, z, yaw, iso values)."""
import json
import math
import os
from multiprocessing import Pool

import carla

HERE = os.path.dirname(os.path.abspath(__file__))
XODR = '/media/hcis-s25/data/wang/CARLA_0.9.16/CarlaUE4/Content/Carla/Maps/OpenDrive/{}.xodr'
TOWNS = ['Town01', 'Town02', 'Town03', 'Town04', 'Town05', 'Town06', 'Town07', 'Town10HD']
SC = 'Scenery > '
LT = {'Driving': ['Driving', 'Normal'], 'Sidewalk': ['Sidewalk'], 'Shoulder': ['Shoulder'], 'Parking': ['Parking'], 'Biking': ['Biking'],
      'Median': ['Median'], 'Border': ['Border'], 'Bidirectional': ['Bidirectional'], 'Restricted': ['Restricted'], 'Entry': ['Entry'],
      'Exit': ['Exit'], 'OffRamp': ['Off-ramp'], 'OnRamp': ['On-ramp'], 'Stop': ['Stop'], 'Tram': ['Tram'], 'Rail': ['Rail'], 'RoadWorks': ['Road works']}
ROUNDABOUT = {'Town03': (0.0, 0.0, 45.0)}          # centre x, y and radius of the only roundabout in the shipped towns
REG = {'206', '205', '274', '1000001', '1000011'}  # stop, yield, speed limit, traffic light types in CARLA landmarks


def cross_section(w):
    """driving lanes (both directions), same-direction driving lanes, set of lane types, any opposite driving lane"""
    seen, types, drive, same, opp = {(w.section_id, w.lane_id)}, {str(w.lane_type)}, 1, 1, False
    for step in ('get_left_lane', 'get_right_lane'):
        cur = w
        for _ in range(10):
            cur = getattr(cur, step)()
            if cur is None or cur.road_id != w.road_id or (cur.section_id, cur.lane_id) in seen:
                break
            seen.add((cur.section_id, cur.lane_id)); types.add(str(cur.lane_type))
            if cur.lane_type == carla.LaneType.Driving:
                drive += 1
                if cur.lane_id * w.lane_id > 0:
                    same += 1
                else:
                    opp = True
    return drive, same, types, opp


def legs(m, jid, cache):
    if jid not in cache:
        away = {}
        for a, b in m.get_topology():
            if a.is_junction and a.junction_id == jid and not b.is_junction:
                away.setdefault(b.road_id, b.transform.rotation.yaw)
            if b.is_junction and b.junction_id == jid and not a.is_junction:
                away.setdefault(a.road_id, a.transform.rotation.yaw + 180.0)
        n, h = len(away), list(away.values())
        kind = None if n < 3 else 'Crossroad' if n == 4 else 'Other' if n >= 5 else 'Y-junction'
        if n == 3:
            d = lambda x, y: abs((x - y + 180) % 360 - 180)
            for i in range(3):
                a, b = [h[j] for j in range(3) if j != i]
                if d(a, b) >= 150 and 60 <= d(h[i], a) <= 120 and 60 <= d(h[i], b) <= 120:
                    kind = 'T-junction'
        cache[jid] = kind
    return cache[jid]


def ahead(w, dist, step=5.0):
    out, cur, d = [], w, 0.0
    while d < dist:
        nx = cur.next(step)
        if not nx:
            break
        cur = nx[0]; d += step; out.append(cur)
    return out


def in_poly(x, y, poly):
    c = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-9) + x1:
            c = not c
    return c


def town(t):
    m = carla.Map(t, open(XODR.format(t)).read())
    cw = m.get_crosswalks()
    polys, cur = [], []
    for p in cw:                                   # crosswalks come as closed polygons, the first point repeated at the end
        cur.append((p.x, p.y))
        if len(cur) > 2 and abs(cur[0][0] - p.x) < 1e-3 and abs(cur[0][1] - p.y) < 1e-3:
            polys.append(cur[:-1]); cur = []
    cache, out = {}, []
    for w in m.generate_waypoints(5.0):
        if w.lane_type != carla.LaneType.Driving or w.is_junction:
            continue
        drive, same, types, opp = cross_section(w)
        ah = ahead(w, 50.0)
        v = set()
        v.add(SC + 'Lane specification > Number of lanes > %d lane%s' % (min(drive, 6), '' if drive == 1 else 's'))
        mn = min([drive] + [cross_section(a)[0] for a in ah if not a.is_junction])
        v.add(SC + 'Lane specification > Minimum number of lanes > %d lane%s' % (min(mn, 6), '' if mn == 1 else 's'))
        for ty in types:
            for x in LT.get(ty, []):
                v.add(SC + 'Lane specification > Lane type > ' + x)
        v.add(SC + 'Lane specification > Traffic direction > Right-hand traffic')
        a30 = [a for a in ah if a.transform.location.distance(w.transform.location) <= 31]
        if a30:
            dyaw = (a30[-1].transform.rotation.yaw - w.transform.rotation.yaw + 180) % 360 - 180
            dz = a30[-1].transform.location.z - w.transform.location.z
            v.add(SC + 'Drivable area geometry > Horizontal plane > ' + ('Straight' if abs(dyaw) <= 15 else 'Curved > Left' if dyaw < 0 else 'Curved > Right'))
            v.add(SC + 'Drivable area geometry > Vertical plane > ' + ('Level plane' if abs(dz) <= 1 else 'Up-slope' if dz > 0 else 'Down-slope'))
        side = {'Sidewalk', 'Shoulder', 'Parking', 'Biking'} & types
        v.add(SC + 'Drivable area geometry > Transverse plane > ' + ('Undivided' if opp and 'Median' not in types else 'Divided'))
        if 'Sidewalk' in types:
            v.add(SC + 'Drivable area geometry > Transverse plane > Pavements')
            v.add(SC + 'Drivable area edge > Solid barriers (e.g. grating, rails, curb, cones) > Curb')
        if len(side) >= 2:
            v.add(SC + 'Drivable area geometry > Transverse plane > Types of lanes together')
        if 'Shoulder' in types:
            v.add(SC + 'Drivable area edge > Shoulder > Paved')
        hw = t in ('Town04', 'Town06') and same >= 3 and 'Sidewalk' not in types
        v.add(SC + 'Drivable area type > ' + ('Motorway, highway, or interstate' if hw else 'Slip road or off-ramp' if {'OnRamp', 'OffRamp', 'Entry', 'Exit'} & types
                                             else 'Primary road (e.g. dual-carriage way, single carriage way)' if same >= 2 else 'Minor or local road'))
        j = next((a for a in ah if a.is_junction), None)
        if j is not None:
            x, y = j.transform.location.x, j.transform.location.y
            r = ROUNDABOUT.get(t)
            if r and math.hypot(x - r[0], y - r[1]) <= r[2]:
                v.add(SC + 'Junctions > Roundabout > Normal')
            else:
                k = legs(m, j.junction_id, cache)
                if k:
                    v.add(SC + 'Junctions > Intersection > ' + k)
        L = [w] + ah[:8]
        if any(in_poly(a.transform.location.x, a.transform.location.y, p) for a in L for p in polys):
            v.add(SC + 'Special structures > Pedestrian crossing')
        try:
            if REG & {l.type for l in w.get_landmarks(40.0, False)}:
                v.add(SC + 'Drivable area signs > Regulatory sign')
        except Exception:
            pass
        lm = w.left_lane_marking
        if str(lm.type) in ('Solid', 'SolidSolid', 'SolidBroken', 'BrokenSolid'):
            v.add(SC + 'Road surface marking > Line type > Solid')
        if str(lm.type) in ('Broken', 'BrokenBroken', 'SolidBroken', 'BrokenSolid'):
            v.add(SC + 'Road surface marking > Line type > Broken')
        if str(lm.color) in ('White', 'Standard'):
            v.add(SC + 'Road surface marking > Line colour > White')
        if str(lm.color) == 'Yellow':
            v.add(SC + 'Road surface marking > Line colour > Yellow')
        if str(lm.type) != 'NONE':
            v.update({SC + 'Road surface marking > Line marker > Permanent', SC + 'Road surface marking > Marker type > Paint',
                      SC + 'Road surface marking > Quality > Good quality'})
        if str(w.right_lane_marking.type) != 'NONE':
            v.add(SC + 'Drivable area edge > Line markers > Permanent')
        v.add(SC + 'Drivable area surface > Drivable area surface type > Uniform (e.g. asphalt)')
        # what road users can do here (used for Dynamic-entity values): opposite lane, 2 / 3 same-direction lanes, junction ahead, sidewalk
        if opp:
            v.add('need:opp')
        if same >= 2:
            v.add('need:same2')
        if same >= 3:
            v.add('need:same3')
        if j is not None:
            v.add('need:junction')
        if 'Sidewalk' in types:
            v.add('need:sidewalk')
        tf = w.transform
        out.append(dict(town=t, road=w.road_id, lane=w.lane_id, s=round(w.s, 1), x=round(tf.location.x, 2), y=round(tf.location.y, 2),
                        z=round(tf.location.z, 2), yaw=round(tf.rotation.yaw, 1), same=same, opp=opp, v=sorted(v)))
    return out


def main():
    with Pool(len(TOWNS)) as p:
        res = p.map(town, TOWNS)
    n = 0
    with open(os.path.join(HERE, 'out', 'map_index.jsonl'), 'w') as f:
        for r in res:
            for x in r:
                f.write(json.dumps(x) + '\n'); n += 1
    from collections import Counter
    c = Counter(v for r in res for x in r for v in x['v'])
    print('waypoints %d; ISO scenery values found: %d' % (n, len(c)))
    for k, x in sorted(c.items()):
        print('  %6d  %s' % (x, k[len(SC):]))


if __name__ == '__main__':
    main()
