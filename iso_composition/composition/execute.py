"""Step 4b: execute complete scenarios (cover_runnable.jsonl) in CARLA 0.9.16 and check them (user 2026-10-29: a combination counts
only if it really runs in CARLA without breaking physics or plausibility).
Server (GPU 0): VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json ./CarlaUE4.sh -RenderOffScreen -carla-rpc-port=2600 -graphicsadapter=0 -quality-level=Low
Run:  /media/hcis-s25/data/wang/RiskBench/Brake/lb21_venv/bin/python3.12 execute.py [--first N] [--only i,j] [--port 2600]
Per scenario:
  1 place   pick a driving-lane waypoint whose map values (map_index.jsonl) contain every map-checkable Scenery value of the scenario and
            that has the lanes / junction the road users need; Scenery values the index cannot check are reported as "unchecked"
  2 build   subject vehicle + risk object from their road-user type, placed by (initial) longitudinal / lateral position and direction;
            weather, time of day, particulates, wind, surface condition, street lights, traffic density, temporary road structure, lights,
            V2X / GNSS sensors, occluder for the visibility value
  3 run     12 s at 20 Hz; vehicles under Traffic Manager (speed, forced lane change, route Left / Right / Straight), reversing and
            standing still by direct control, pedestrians by WalkerControl; "Collided" lets both ignore each other
  4 check   every dimension that can be measured is checked against what happened (lane change happened in that direction, heading
            change of the turn, displacement for reversing / standing still, speed trend, collision sensor, ray-cast visibility at t0,
            relative speed at t0) plus physics sanity (no fall below the road, no flip, no NaN, moving actors really move)
Writes out/exec/<i>.json and appends out/exec_results.jsonl."""
import argparse
import json
import math
import os
import random
import time
from collections import defaultdict

import carla

import needs as NEEDS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
DT, SECS = 0.05, 12.0
BP = {  # ISO road-user type (tail under Road user type) -> blueprint
    'Vehicle > Passenger car': 'vehicle.tesla.model3', 'Vehicle > Bus': 'vehicle.mitsubishi.fusorosa', 'Vehicle > Truck': 'vehicle.carlamotors.european_hgv',
    'Vehicle > Goods vehicle': 'vehicle.carlamotors.carlacola', 'Vehicle > Special convoy, slow-moving vehicle': 'vehicle.carlamotors.european_hgv',
    'Vehicle > Fire truck': 'vehicle.carlamotors.firetruck', 'Vehicle > Ambulance': 'vehicle.ford.ambulance', 'Vehicle > Police vehicle': 'vehicle.dodge.charger_police_2020',
    'Vehicle > Training car': 'vehicle.mini.cooper_s_2021', 'Vehicle > Other automated/connected (V2V) vehicle': 'vehicle.lincoln.mkz_2020',
    'Vehicle > Disabled (broken-down) vehicle': 'vehicle.audi.a2', 'Cyclist > Bicyclist': 'vehicle.diamondback.century', 'Cyclist > e-Bike user': 'vehicle.bh.crossbike',
    'Cyclist > Motorcycle': 'vehicle.yamaha.yzf', 'Cyclist > Moped/scooter': 'vehicle.vespa.zx125', 'Cyclist > Quadricycle': 'vehicle.micro.microlino',
    'Inanimate obstacle > Stationary vehicle': 'vehicle.nissan.patrol_2021', 'Inanimate obstacle > Debris': 'static.prop.dirtdebris02',
    'Inanimate obstacle > Construction equipment': 'static.prop.constructioncone', 'Inanimate obstacle > Moving obstacle': 'static.prop.box03'}
WALKER = {'Pedestrian > Child': 'child', 'Pedestrian > Adult': 'adult', 'Pedestrian > Person with disabilities': 'wheelchair',
          'Pedestrian > Person in wheelchair': 'wheelchair', 'Pedestrian > Hearing-impaired pedestrian': 'adult',
          'Pedestrian > Motorists on the roadside (e.g. person next to stranded vehicle, changing tire)': 'adult'}
STATIC = {'Inanimate obstacle > Stationary vehicle', 'Inanimate obstacle > Debris', 'Inanimate obstacle > Construction equipment', 'Vehicle > Disabled (broken-down) vehicle'}
LIGHT = {'Headlight low beam': 'LowBeam', 'Headlight high beam': 'HighBeam', 'Taillight': 'Position', 'Brake light': 'Brake', 'Hazard light': 'LeftBlinker|RightBlinker',
         'Left signal light': 'LeftBlinker', 'Right signal light': 'RightBlinker', 'Emergency signal light': 'Special1', 'Reverse driving light': 'Reverse',
         'Beacon light': 'Special1', 'Interior light': 'Interior'}
# Scenery values the executor creates at run time (not looked up on the map), and ones only assumed to exist in the town
RUNTIME_SC = ('Drivable area surface > Drivable area induced surface condition', 'Temporary road structure')
ASSUMED_SC = ('Basic road structure',)


def tail(p, cat):
    x = p.split(' > ')
    return ' > '.join(x[x.index(cat) + 1:])


class Scn:
    def __init__(self, d):
        self.d = d

    def get(self, role, cat, facet=None):
        """tail of the value under category (or category > facet) for role, else None"""
        for k, v in self.d.items():
            r, dm = k.split('|', 1)
            if r != role or dm.split(' > ')[1] != cat:
                continue
            p = v.split(' > ')
            if facet is None:
                return ' > '.join(p[2:])
            if len(p) > 3 and p[2] == facet:
                return ' > '.join(p[3:])
        return None

    def sc(self):
        return [v for k, v in self.d.items() if k.startswith('scene|Scenery')]

    def env(self, cat, facet=None):
        return self.get('scene', cat, facet)


# ------------------------------------------------------------------------------------------------ 1 place
def load_index():
    idx = defaultdict(list)
    for line in open(os.path.join(OUT, 'map_index.jsonl')):
        r = json.loads(line); r['v'] = set(r['v']); idx[r['town']].append(r)
    known = set().union(*[r['v'] for rs in idx.values() for r in rs])
    return idx, known


def needs(S):
    return NEEDS.needs(S.d)


def place(S, idx, known, rnd):
    req = [v for v in S.sc() if not any(v.startswith('Scenery > ' + x) for x in RUNTIME_SC + ASSUMED_SC)]
    unchecked = [v for v in req if v not in known]
    req = [v for v in req if v in known]
    n = needs(S)
    cands = []
    for t, rs in idx.items():
        for r in rs:
            if all(v in r['v'] for v in req) and r['same'] >= n['same'] and (r['opp'] or not n['opp']):
                if n['junction'] and not any(v.startswith('Scenery > Junctions') for v in r['v']):
                    continue
                cands.append(r)
    if not cands:
        return None, req, unchecked
    by = defaultdict(list)
    for r in cands:
        by[r['town']].append(r)
    t = max(by, key=lambda k: len(by[k]))       # the town with most matches (fewer map reloads, more room)
    return rnd.choice(by[t]), req, unchecked


# ------------------------------------------------------------------------------------------------ 2 build
def weather(S):
    w = carla.WeatherParameters()            # a new object each time (the presets are shared; see iso-carla-feasibility)
    w.sun_altitude_angle, w.cloudiness, w.precipitation, w.precipitation_deposits, w.wetness = 60.0, 10.0, 0.0, 0.0, 0.0
    w.fog_density, w.wind_intensity, w.dust_storm = 0.0, 10.0, 0.0
    t = S.env('Illumination', 'Time of the day')
    if t == 'Night time':
        w.sun_altitude_angle = -30.0
    elif t == 'Low-ambient lighting condition':
        w.sun_altitude_angle = 2.0
    c = S.env('Illumination', 'Cloudiness')
    w.cloudiness = {'Clear': 0.0, 'Partly cloudy': 50.0, 'Overcast': 90.0}.get(c, w.cloudiness)
    r = S.env('Weather', 'Precipitation') or ''
    lvl = r.split(' > ')[-1]
    w.precipitation = {'Light rain': 25.0, 'Moderate rain': 60.0, 'Heavy rain': 100.0}.get(lvl, 0.0)
    if w.precipitation:
        w.cloudiness = max(w.cloudiness, 60.0); w.wetness = 60.0; w.precipitation_deposits = w.precipitation * 0.6
    sf = S.env('Drivable area surface', 'Drivable area induced surface condition')
    if sf == 'Wet':
        w.wetness = 100.0
    elif sf in ('Standing water', 'Flooded'):
        w.precipitation_deposits = 60.0 if sf == 'Standing water' else 90.0; w.wetness = 100.0
    p = S.env('Particulates')
    if p == 'Non-precipitating water droplets (i.e. mist/fog)':
        w.fog_density, w.fog_distance = 60.0, 10.0
    elif p == 'Sand and dust':
        w.dust_storm = 80.0
    wd = S.env('Weather', 'Wind')
    w.wind_intensity = {'Constant wind': 50.0, 'Gust': 100.0}.get(wd, w.wind_intensity)
    return w


def walker_bp(lib, kind, rnd):
    bs = [b for b in lib.filter('walker.pedestrian.*')]
    if kind == 'child':
        bs = [b for b in bs if b.has_attribute('age') and b.get_attribute('age').as_str() == 'child'] or bs
    elif kind == 'wheelchair':
        bs = [b for b in bs if b.has_attribute('can_use_wheelchair') and b.get_attribute('can_use_wheelchair').as_bool()] or bs
    else:
        bs = [b for b in bs if not b.has_attribute('age') or b.get_attribute('age').as_str() == 'adult'] or bs
    b = rnd.choice(bs)
    if kind == 'wheelchair' and b.has_attribute('use_wheelchair'):
        b.set_attribute('use_wheelchair', 'true')
    if b.has_attribute('is_invincible'):
        b.set_attribute('is_invincible', 'false')
    return b


def lane_at(w, p):
    """waypoint of the lateral position p relative to ego waypoint w (None if missing)"""
    if p is None or p.startswith('In the same lane'):
        return w
    left = p.startswith('To the left')
    k = 2 if p.endswith('Next to the adjacent lane') else 1
    cur = w
    for _ in range(k):
        cur = cur.get_left_lane() if left else cur.get_right_lane()
        if cur is None or cur.lane_type != carla.LaneType.Driving:
            return None
    return cur


def risk_transform(S, m, w, rnd):
    """(transform, waypoint or None, note) of the risk object from its initial state"""
    q = S.get('risk', 'State or initial state', '(Initial) longitudinal position') or 'In front of the subject vehicle(s)'
    p = S.get('risk', 'State or initial state', '(Initial) lateral position')
    d = S.get('risk', 'State or initial state', '(Initial) direction') or 'Similar to the subject vehicle(s)'
    u = S.get('risk', 'Road user type') or 'Vehicle > Passenger car'
    dist = {'In front of the subject vehicle(s)': 22.0, 'Behind the subject vehicle(s)': -15.0, 'Beside the subject vehicle(s)': 0.0}[q]
    if d.startswith('Crossing'):
        from_left = d.endswith('From left') or d.endswith('From far side')
        if u.startswith('Pedestrian') or u.startswith('Cyclist > Bicyclist'):
            f = w.next(max(dist, 18.0))[0] if dist > 0 else w
            r = f.transform.get_right_vector(); off = (-1 if from_left else 1) * (f.lane_width * 0.5 + 2.5)
            loc = f.transform.location + carla.Location(x=r.x * off, y=r.y * off, z=0.6)
            yaw = f.transform.rotation.yaw + (90 if from_left else -90)
            return carla.Transform(loc, carla.Rotation(yaw=yaw)), None, 'pedestrian crossing from %s' % ('left' if from_left else 'right')
        # vehicle on a road entering the junction ahead from the left / right
        j = next((a for a in [w.next(s)[0] for s in range(5, 60, 5) if w.next(s)] if a.is_junction), None)
        if j is None:
            return None, None, 'no junction ahead for a crossing vehicle'
        best = None
        for a, b in j.get_junction().get_waypoints(carla.LaneType.Driving):
            pre = a.previous(18.0)
            if not pre:
                continue
            rel = (pre[0].transform.rotation.yaw - w.transform.rotation.yaw + 180) % 360 - 180
            if 60 <= abs(rel) <= 120 and (rel > 0) == from_left:
                best = pre[0]; break
        if best is None:
            return None, None, 'no crossing road from that side'
        tf = best.transform; tf.location.z += 0.5
        return tf, best, 'vehicle crossing'
    base = lane_at(w, p)
    if base is None:
        return None, None, 'lateral lane missing'
    if d == 'Oncoming' and base.lane_id * w.lane_id > 0:     # oncoming but lateral lane not given / same direction: nearest opposite lane
        cur = w
        for _ in range(4):
            cur = cur.get_left_lane()
            if cur is None:
                break
            if cur.lane_type == carla.LaneType.Driving and cur.lane_id * w.lane_id < 0:
                base = cur; break
        else:
            return None, None, 'no oncoming lane'
    opposite = base.lane_id * w.lane_id < 0
    if dist > 0:
        wp = (base.previous(dist) if opposite else base.next(dist))
    elif dist < 0:
        wp = (base.next(-dist) if opposite else base.previous(-dist))
    else:
        wp = [base]
    if not wp:
        return None, None, 'no room along the lane'
    wp = wp[0]
    tf = wp.transform; tf.location.z += 0.5
    if d == 'Oncoming' and not opposite:
        tf.rotation.yaw += 180
    if u.startswith('Pedestrian'):                           # pedestrians stand at the lane edge, not in the lane centre
        r = tf.get_right_vector(); tf.location += carla.Location(x=r.x * wp.lane_width * 0.4, y=r.y * wp.lane_width * 0.4, z=0.5)
    return tf, wp, ''


def speeds(S, motorway):
    ego = 0.0 if S.get('ego', 'Longitudinal action') == 'Standing still' else 22.0 if motorway else 9.0
    rel = S.get('risk', 'State or initial state', '(Initial) relative speed')
    risk = {'Faster': ego + 4.0, 'Slower': max(2.0, ego - 4.0)}.get(rel, ego)
    if ego == 0.0 and rel is None:
        risk = 9.0
    return ego, risk


def run_one(c, S, i, idx, known, rnd, state):
    rec = dict(i=i, ok=False, checks={}, notes=[], unchecked=[])
    r, req, unchecked = place(S, idx, known, rnd)
    rec['unchecked'] = unchecked
    if r is None:
        rec['notes'].append('no location in the 8 towns has all map values: ' + '; '.join(v.split(' > ', 1)[1] for v in req)); rec['stage'] = 'place'
        return rec
    rec['town'], rec['at'] = r['town'], [r['x'], r['y'], r['yaw']]
    if state.get('town') != r['town']:
        c.load_world(r['town']); time.sleep(2); state['town'] = r['town']
    w = c.get_world()
    st = w.get_settings(); st.synchronous_mode, st.fixed_delta_seconds = True, DT; w.apply_settings(st)
    tm = c.get_trafficmanager(8000 + state.get('port_off', 600)); tm.set_synchronous_mode(True); tm.set_random_device_seed(i)
    m, lib = w.get_map(), w.get_blueprint_library()
    actors = []
    try:
        trace('weather')
        w.set_weather(weather(S))
        lm = w.get_lightmanager()
        street = lm.get_all_lights(carla.LightGroup.Street)
        night = S.env('Illumination', 'Time of the day') in ('Night time', 'Low-ambient lighting condition')
        (lm.turn_on if (night or S.env('Illumination', 'Artificial illumination') == 'Streetlight') else lm.turn_off)(street)
        we = m.get_waypoint(carla.Location(x=r['x'], y=r['y'], z=r['z']))
        etype = S.get('ego', 'Road user type') or 'Vehicle > Passenger car'
        etf = we.transform; etf.location.z += 0.5
        ego = w.try_spawn_actor(lib.find(BP.get(etype, 'vehicle.tesla.model3')), etf)
        if ego is None:
            rec['notes'].append('ego spawn failed'); rec['stage'] = 'spawn'; return rec
        actors.append(ego)
        utype = S.get('risk', 'Road user type') or 'Vehicle > Passenger car'
        rtf, rwp, note = risk_transform(S, m, we, rnd)
        if note:
            rec['notes'].append(note)
        if rtf is None:
            rec['stage'] = 'risk place'; return rec
        if utype in WALKER:
            rbp = walker_bp(lib, WALKER[utype], rnd)
        else:
            rbp = lib.find(BP.get(utype, 'vehicle.tesla.model3'))
        risk = w.try_spawn_actor(rbp, rtf)
        if risk is None:
            rtf.location.z += 1.0; risk = w.try_spawn_actor(rbp, rtf)
        if risk is None:
            rec['notes'].append('risk spawn failed (%s)' % rbp.id); rec['stage'] = 'spawn'; return rec
        actors.append(risk)
        is_walker = risk.type_id.startswith('walker')
        is_static = utype in STATIC or risk.type_id.startswith('static')
        trace('visibility')
        # visibility: occluder between ego and risk
        vis = S.get('risk', 'Visibility')
        if vis in ('Fully blocked from view', 'Partially blocked from view'):
            a, b = ego.get_location(), risk.get_location()
            mid = carla.Location(x=a.x + (b.x - a.x) * 0.45, y=a.y + (b.y - a.y) * 0.45, z=a.z + 0.3)
            ow = m.get_waypoint(mid, lane_type=carla.LaneType.Any)
            otf = carla.Transform(mid, ow.transform.rotation if ow else etf.rotation)
            occ = w.try_spawn_actor(lib.find('vehicle.carlamotors.european_hgv' if vis.startswith('Fully') else 'vehicle.audi.a2'), otf)
            if occ:
                actors.append(occ); occ.set_simulate_physics(False)
            else:
                rec['notes'].append('occluder spawn failed')
        trace('temporary road structure')
        # temporary road structure props ahead on the roadside
        trs = S.env('Temporary road structure')
        if trs:
            f = we.next(35.0)[0]; rv = f.transform.get_right_vector()
            for k, name in enumerate({'Road work': ['static.prop.constructioncone'] * 3 + ['static.prop.warningconstruction'],
                                      'Construction site detour': ['static.prop.trafficcone01'] * 5, 'Road signage': ['static.prop.warningconstruction'],
                                      'Emergency corridor': ['static.prop.warningaccident']}.get(trs, [])):
                g = f.next(2.0 * k + 0.1)[0].transform.location + carla.Location(x=rv.x * f.lane_width * 0.45, y=rv.y * f.lane_width * 0.45, z=0.1)
                pa = w.try_spawn_actor(lib.find(name), carla.Transform(g, f.transform.rotation))
                if pa:
                    actors.append(pa)
        trace('traffic density')
        # traffic density
        dens = {'Low traffic density': 4, 'Medium traffic density': 15, 'High traffic density': 35}.get(S.env('Traffic density'), 0)
        if dens:
            sps = sorted(m.get_spawn_points(), key=lambda s: s.location.distance(etf.location))[2:dens * 3]
            for s in rnd.sample(sps, min(dens, len(sps))):
                b = w.try_spawn_actor(rnd.choice(lib.filter('vehicle.*.*')), s)
                if b:
                    b.set_autopilot(True, tm.get_port()); actors.append(b)
        trace('sensors')
        # sensors: collision on both, V2X / GNSS on ego
        hits = {'ego': [], 'risk': []}
        for nm, a in (('ego', ego), ('risk', risk)):
            cs = w.spawn_actor(lib.find('sensor.other.collision'), carla.Transform(), attach_to=a)
            cs.listen(lambda ev, nm=nm: hits[nm].append(ev.other_actor.id)); actors.append(cs)
        comm, pos = S.env('Connectivity', 'Communication'), S.env('Connectivity', 'Positioning')
        if comm:
            try:
                actors.append(w.spawn_actor(lib.find('sensor.other.v2x'), carla.Transform(), attach_to=ego)); rec['checks']['v2x sensor'] = True
            except Exception as ex:
                rec['checks']['v2x sensor'] = False; rec['notes'].append('v2x: %s' % ex)
        if pos:
            actors.append(w.spawn_actor(lib.find('sensor.other.gnss'), carla.Transform(), attach_to=ego)); rec['checks']['gnss sensor'] = True
        trace('lights')
        # lights
        for nm, a in (('ego', ego), ('risk', risk)):
            l = S.get(nm, 'Enhancing conspicuity', 'Light')
            if l and a.type_id.startswith('vehicle'):
                v = carla.VehicleLightState.NONE
                for f in LIGHT[l].split('|'):
                    v |= getattr(carla.VehicleLightState, f)
                a.set_light_state(carla.VehicleLightState(v))
        for nm in ('ego', 'risk'):
            if S.get(nm, 'Mixed action'):
                rec['notes'].append('%s parking manoeuvre not scripted' % nm)
        if S.get('risk', 'Enhancing conspicuity', 'Gesture'):
            rec['notes'].append('gesture not animated (set_bones sequence not implemented)')
        trace('control')
        # control
        motorway = 'Scenery > Drivable area type > Motorway, highway, or interstate' in r['v']
        ve, vr = speeds(S, motorway)
        collide = S.get('ego', 'Collision information') == 'Collided' or S.get('risk', 'Collision information') == 'Collided'
        plan = {}
        for nm, a, v in (('ego', ego, ve), ('risk', risk, vr)):
            lon = S.get(nm, 'Longitudinal action') or ''
            lat = S.get(nm, 'Lateral action') or ''
            mode = 'static' if (nm == 'risk' and is_static) or lon == 'Standing still' else 'reverse' if lon.startswith('Reversing') else \
                'walker' if a.type_id.startswith('walker') else 'tm'
            plan[nm] = dict(mode=mode, lon=lon, lat=lat, v=v)
            if mode == 'tm':
                a.set_autopilot(True, tm.get_port())
                tm.set_desired_speed(a, v * 3.6 * (0.6 if lon.endswith('Accelerating') else 1.0))
                tm.auto_lane_change(a, False); tm.ignore_lights_percentage(a, 100); tm.ignore_signs_percentage(a, 100)
                if collide:
                    tm.ignore_vehicles_percentage(a, 100); tm.ignore_walkers_percentage(a, 100)
                if lat.startswith('Turning'):
                    tm.set_route(a, ['Left' if 'Left' in lat else 'Right'] * 3)
                elif lat == 'Following lane' or lat.startswith('Changing lane'):
                    tm.set_route(a, ['Straight'] * 3)
            elif mode == 'static' and a.type_id.startswith('vehicle'):
                a.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
            if a.type_id.startswith('vehicle') and mode != 'static':      # start at speed (relative speed is checked at t0)
                fv = a.get_transform().get_forward_vector(); s0 = v * (0.6 if lon.endswith('Accelerating') else 1.0)
                if mode == 'reverse':
                    s0 = 0.0
                a.set_target_velocity(carla.Vector3D(fv.x * s0, fv.y * s0, 0))
        trace('walker crossing')
        # walker crossing / standing
        if is_walker:
            fwd = risk.get_transform().get_forward_vector()
            spd = 0.0 if (S.get('risk', 'Longitudinal action') == 'Standing still') else 1.6
            d0 = S.get('risk', 'State or initial state', '(Initial) direction') or ''
            if not d0.startswith('Crossing'):
                fwd = we.transform.get_forward_vector() if d0 != 'Oncoming' else carla.Vector3D(-we.transform.get_forward_vector().x, -we.transform.get_forward_vector().y, 0)
            risk.apply_control(carla.WalkerControl(direction=fwd, speed=spd))
        trace('3 run')
        # 3 run
        w.tick()
        t0 = dict(ego=snap(ego), risk=snap(risk))
        trace('cast_ray')
        rec['t0_visible'] = visible(w, ego, risk)
        trace('loop')
        tr = {'ego': [], 'risk': []}
        lane_seq = {'ego': [], 'risk': []}
        lc_done = set()
        first_hit = None
        for k in range(int(SECS / DT)):
            tt = k * DT
            for nm, a in (('ego', ego), ('risk', risk)):
                pl = plan[nm]
                if pl['mode'] == 'tm' and pl['lat'].startswith('Changing lane') and tt > 1.5 and nm not in lc_done:
                    tm.force_lane_change(a, 'Right' not in pl['lat']); lc_done.add(nm)
                    if 'Double' in pl['lat']:
                        lc_done.add(nm + '2')
                if pl['mode'] == 'tm' and nm + '2' in lc_done and tt > 5.0 and nm + '2done' not in lc_done:
                    tm.force_lane_change(a, 'right' not in pl['lat'].lower()); lc_done.add(nm + '2done')
                if pl['mode'] == 'tm' and pl['lon'].endswith('Decelerating') and tt > 2.0:
                    tm.set_desired_speed(a, pl['v'] * 3.6 * max(0.4, 1 - (tt - 2.0) / 10.0))
                if pl['mode'] == 'tm' and pl['lon'].endswith('Accelerating') and tt > 1.0:
                    tm.set_desired_speed(a, pl['v'] * 3.6 * min(1.4, 0.6 + (tt - 1.0) / 6.0))
                if pl['mode'] == 'reverse':
                    a.apply_control(carla.VehicleControl(throttle=0.35, reverse=True))
                if pl['mode'] == 'static' and a.type_id.startswith('vehicle'):
                    a.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
            w.tick()
            if first_hit is None and (hits['ego'] or hits['risk']):
                first_hit = k
            for nm, a in (('ego', ego), ('risk', risk)):
                tr[nm].append(snap(a))
                if a.type_id.startswith('vehicle'):
                    wp = m.get_waypoint(a.get_location())
                    lane_seq[nm].append((wp.road_id, wp.section_id, wp.lane_id, wp.is_junction))
        rec['first_hit_s'] = None if first_hit is None else round(first_hit * DT, 2)
        rec['checks'].update(checks(S, t0, tr, lane_seq, hits, ego, risk, plan, is_static, is_walker, m, first_hit))
        rec['hits'] = {k: len(v) for k, v in hits.items()}
        rec['ok'] = all(v is True for v in rec['checks'].values())
        rec['stage'] = 'run'
        return rec
    finally:
        for a in actors[::-1]:
            try:
                if a.type_id.startswith('sensor'):
                    a.stop()
                a.destroy()
            except Exception:
                pass
        w.tick()


def trace(msg):
    if os.environ.get('EXEC_TRACE'):
        print('    .', msg, flush=True)


def snap(a):
    t, v = a.get_transform(), a.get_velocity()
    return dict(x=t.location.x, y=t.location.y, z=t.location.z, yaw=t.rotation.yaw, roll=t.rotation.roll, pitch=t.rotation.pitch,
                v=math.hypot(v.x, v.y), fx=t.get_forward_vector().x, fy=t.get_forward_vector().y)       # horizontal speed


def visible(w, ego, risk):
    a = ego.get_location() + carla.Location(z=1.5); b = risk.get_location() + carla.Location(z=0.8)
    d = a.distance(b)
    try:
        pts = w.cast_ray(a, b)
    except Exception:
        return None
    blk = [p for p in pts if p.location.distance(a) < d - 1.5 and p.location.distance(a) > 2.5]
    return not blk


def checks(S, t0, tr, lane_seq, hits, ego, risk, plan, is_static, is_walker, m, first_hit=None):
    out = {}
    for nm, a in (('ego', ego), ('risk', risk)):
        T = tr[nm]
        if not T:
            continue
        T = T[20:]                                    # skip the first second (actors settle onto the road after spawning 0.5 m above it)
        zs = [p['z'] for p in T]
        fin = all(math.isfinite(p['x']) and math.isfinite(p['v']) for p in T)
        fall = min(zs) < t0[nm]['z'] - 3.0
        flip = max(max(abs(p['roll']), abs(p['pitch'])) for p in T) >= 60 and not a.type_id.startswith('walker')
        out['%s: physics (no fall%s%s%s)' % (nm, '' if not fall else ' FELL', '' if not flip else ' FLIPPED', '' if fin else ' NaN')] = fin and not fall and not flip
        disp = math.hypot(T[-1]['x'] - t0[nm]['x'], T[-1]['y'] - t0[nm]['y'])
        pl = plan[nm]
        if pl['mode'] in ('tm', 'walker') and not (nm == 'risk' and is_static) and not (is_walker and nm == 'risk' and S.get('risk', 'Longitudinal action') == 'Standing still'):
            out['%s: moves (> 3 m in 12 s)' % nm] = disp > 3.0
        lon = pl['lon']
        if lon == 'Standing still' or (nm == 'risk' and is_static):           # until the first contact (a hit may push it)
            Tb = T[:max(1, first_hit - 20)] if first_hit else T
            out['%s: standing still (max speed < 0.5 m/s)' % nm] = max(p['v'] for p in Tb) < 0.5
        if lon.startswith('Reversing'):
            back = (T[-1]['x'] - t0[nm]['x']) * t0[nm]['fx'] + (T[-1]['y'] - t0[nm]['y']) * t0[nm]['fy']
            out['%s: reversing (moved backwards > 2 m)' % nm] = back < -2.0
        if lon.startswith('Driving forward'):
            v1, v2 = sum(p['v'] for p in T[20:60]) / 40, sum(p['v'] for p in T[-40:]) / 40
            kind = lon.split(' > ')[-1]
            out['%s: %s (speed %.1f -> %.1f m/s)' % (nm, kind.lower(), v1, v2)] = (v2 > v1 + 1.0) if kind == 'Accelerating' else (v2 < v1 - 1.0) if kind == 'Decelerating' else abs(v2 - v1) < 2.0
        lat = pl['lat']
        if lat and a.type_id.startswith('vehicle'):
            dyaw = sum(((b['yaw'] - x['yaw'] + 180) % 360 - 180) for x, b in zip(T, T[1:]))
            if lat.startswith('Turning'):
                want = -1 if 'Left' in lat else 1
                ok = (135 <= abs(dyaw)) if 'U-turn' in lat else (45 <= abs(dyaw) <= 135)
                out['%s: %s (heading change %.0f deg)' % (nm, lat.lower(), dyaw)] = ok and math.copysign(1, dyaw) == want
            elif lat.startswith('Changing lane'):
                ls = [x for x in lane_seq[nm] if not x[3]]
                ch = [(p, q) for p, q in zip(ls, ls[1:]) if p[0] == q[0] and p[1] == q[1] and p[2] != q[2]]
                need = 2 if 'Double' in lat else 1
                left = 'left' in lat.lower()
                good = [1 for p, q in ch if (abs(q[2]) < abs(p[2])) == left] if ch else []      # CARLA lane ids: |id| grows to the right
                out['%s: %s (%d lane changes)' % (nm, lat.lower(), len(ch))] = len(good) >= need
            elif lat == 'Following lane':
                ls = [x for x in lane_seq[nm] if not x[3]]
                out['%s: following lane (no lane change)' % nm] = not any(p[0] == q[0] and p[1] == q[1] and p[2] != q[2] for p, q in zip(ls, ls[1:]))
    col = S.get('ego', 'Collision information')
    if col:
        got = risk.id in hits['ego'] or ego.id in hits['risk']
        anyhit = bool(hits['ego'])
        out['collision: ego %s' % col.lower()] = (anyhit if col == 'Collided' else not anyhit)
        if S.get('risk', 'Collision information') == 'Collided':
            out['collision: risk object hit the ego'] = got
    rel = S.get('risk', 'State or initial state', '(Initial) relative speed')
    if rel and not is_walker:
        dv = t0['risk']['v'] - t0['ego']['v']
        out['relative speed at t0: %s (%.1f m/s)' % (rel.split(' ')[0].lower(), dv)] = dv > 1 if rel == 'Faster' else dv < -1 if rel == 'Slower' else abs(dv) <= 1.5
    return out


CARLA = '/media/hcis-s25/data/wang/CARLA_0.9.16'


def server_pids(port):
    import subprocess
    o = subprocess.run(['ss', '-ltnp'], capture_output=True, text=True).stdout
    return sorted({int(x.split('pid=')[1].split(',')[0]) for x in o.splitlines() if ':%d ' % port in x and 'pid=' in x})


def restart_server(port, adapter):
    """kill only the CARLA server listening on this port (shared machine) and start a fresh one"""
    import signal
    import subprocess
    for p in server_pids(port):
        try:
            os.killpg(os.getpgid(p), signal.SIGKILL)
        except Exception:
            os.kill(p, signal.SIGKILL)
    time.sleep(5)
    env = dict(os.environ, VK_ICD_FILENAMES='/usr/share/vulkan/icd.d/nvidia_icd.json')
    subprocess.Popen([CARLA + '/CarlaUE4.sh', '-RenderOffScreen', '-carla-rpc-port=%d' % port, '-graphicsadapter=%d' % adapter, '-nosound'],
                     cwd=CARLA, env=env, stdout=open(os.path.join(OUT, 'carla_server.log'), 'a'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    for _ in range(90):
        if server_pids(port):
            break
        time.sleep(2)
    time.sleep(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=2600)
    ap.add_argument('--first', type=int, default=50)
    ap.add_argument('--only', default='')
    ap.add_argument('--which', default='cover_runnable')
    ap.add_argument('--adapter', type=int, default=0, help='-graphicsadapter of the server started on a crash (0 = the GPU with free memory here)')
    a = ap.parse_args()
    S_all = [json.loads(x) for x in open(os.path.join(OUT, a.which + '.jsonl'))]
    ids = [int(x) for x in a.only.split(',')] if a.only else list(range(min(a.first, len(S_all))))
    idx, known = load_index()
    c = carla.Client('localhost', a.port); c.set_timeout(120)
    os.makedirs(os.path.join(OUT, 'exec'), exist_ok=True)
    state = dict(port_off=a.port - 2000)
    # group by town to cut map reloads
    rnd = random.Random(0)
    plan = []
    for i in ids:
        S = Scn(S_all[i]); r, _, _ = place(S, idx, known, random.Random(i))
        plan.append((r['town'] if r else '', i))
    for _, i in sorted(plan):
        S = Scn(S_all[i])
        t1 = time.time()
        try:
            rec = run_one(c, S, i, idx, known, random.Random(i), state)
        except Exception as ex:
            rec = dict(i=i, ok=False, stage='error', notes=['%s: %s' % (type(ex).__name__, ex)], checks={})
            if 'time-out' in str(ex) or not server_pids(a.port):         # server crashed or hung: restart it, reload the map next time
                rec['notes'].append('CARLA server crashed or hung; restarted')
                restart_server(a.port, a.adapter); state.pop('town', None)
                c = carla.Client('localhost', a.port); c.set_timeout(120)
        rec['secs'] = round(time.time() - t1, 1)
        json.dump(rec, open(os.path.join(OUT, 'exec', '%d.json' % i), 'w'), indent=1, default=str)
        with open(os.path.join(OUT, 'exec_results.jsonl'), 'a') as f:
            f.write(json.dumps(rec, default=str) + '\n')
        bad = [k for k, v in rec.get('checks', {}).items() if v is not True]
        print('%4d %-9s %-10s %s %s' % (i, rec.get('town', ''), rec.get('stage', ''), 'PASS' if rec['ok'] else 'FAIL', '; '.join(bad + rec.get('notes', []))[:220]), flush=True)
    try:
        w = c.get_world(); st = w.get_settings(); st.synchronous_mode = False; w.apply_settings(st)
    except Exception:
        pass


if __name__ == '__main__':
    main()
