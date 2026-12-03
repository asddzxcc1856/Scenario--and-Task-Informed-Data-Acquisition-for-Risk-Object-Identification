"""Step 2 of the composition study (user 2026-10-29): explicit conflict rules between dimension values.  A complete scenario is valid
only if no rule fires.  Each rule is a predicate over a (partial) scenario S = {"role|dimension": ISO leaf path}; it fires only when
every dimension it reads is present, so the same rules serve pairs (step 2), triples and complete scenarios (step 4).
Kinds: unary   - the value alone is impossible here (CARLA cannot generate it, or it does not apply to that role)
       physics - violates kinematics / physics (a stationary object cannot be faster than the moving subject vehicle)
       law     - illegal or not built that way (pedestrians on a motorway, intersections at grade on a motorway)
       def     - contradicts the ISO 34504 definition of a tag (Missing road marking with a marking colour)
A key '__all__' in S marks a complete scenario: dimensions missing from it then mean "none" (no junction, ...), which some rules
need; in a partial scenario a missing dimension means "unknown" and those rules stay silent.
Every rule has an id, a kind and a reason; check_data.py tests all rules against the scenarios that really exist in RiskBench and
MCR (an observed combination must not be flagged)."""

RULES = []


def rule(rid, kind, reason):
    def deco(f):
        RULES.append(dict(id=rid, kind=kind, reason=reason, f=f))
        return f
    return deco


def g(S, role, cat):
    """tail of the leaf path under category `cat` (e.g. 'Vehicle > Passenger car'), searching all facets of that category, else None"""
    for k, v in S.items():
        if k == '__all__':
            continue
        r, dm = k.split('|', 1)
        if r == role and dm.split(' > ')[1] == cat:
            p = v.split(' > ')
            return ' > '.join(p[2:])
    return None


def gf(S, role, cat, facet):
    """tail under category > facet (for faceted categories), else None"""
    for k, v in S.items():
        if k == '__all__':
            continue
        r, dm = k.split('|', 1)
        x = dm.split(' > ')
        if r == role and x[1] == cat and len(x) > 2 and x[2] == facet:
            return ' > '.join(v.split(' > ')[3:])
    return None


def sc(S, cat, facet=None):
    return gf(S, 'scene', cat, facet) if facet else g(S, 'scene', cat)


# ---- road-user classes
STATIC = ('Inanimate obstacle > Stationary vehicle', 'Inanimate obstacle > Debris', 'Inanimate obstacle > Construction equipment',
          'Vehicle > Disabled (broken-down) vehicle')
VEH = 'Vehicle'
EMERGENCY = ('Vehicle > Fire truck', 'Vehicle > Ambulance', 'Vehicle > Police vehicle')


def cls(u):
    if u is None:
        return None
    if u in STATIC:
        return 'static'
    return {'Vehicle': 'vehicle', 'Pedestrian': 'pedestrian', 'Cyclist': 'cyclist', 'Inanimate obstacle': 'moving obstacle', 'Animal': 'animal'}[u.split(' > ')[0]]


def two_wheel(u):
    return u is not None and u.startswith('Cyclist')


MOTORWAY = 'Motorway, highway, or interstate'
ROUNDABOUT = ('Roundabout',)
AT_GRADE = ('Intersection > T-junction', 'Intersection > Y-junction', 'Intersection > Crossroad', 'Intersection > Staggered', 'Intersection > Other')
RAIN = ('Light rain', 'Moderate rain', 'Heavy rain', 'Violent rain', 'Cloudburst')


def rain(S):
    r = sc(S, 'Weather', 'Precipitation')
    return r is not None and r.split(' > ')[-1] in RAIN


def lanes(S):
    n = sc(S, 'Lane specification', 'Number of lanes')
    return int(n.split()[0]) if n else None


def lat_action(S, role):
    return g(S, role, 'Lateral action')


def lon_action(S, role):
    return g(S, role, 'Longitudinal action')


# ================= unary
@rule('U1', 'unary', 'CARLA 連自訂腳本與自訂地圖都無法生成（新模型、新渲染或物理、聲音）')
def u1(S):
    return any(v in UGEN for k, v in S.items() if k != '__all__')


UGEN = set()      # filled by load_ugen()


def load_ugen(values_csv):
    import pandas as pd
    v = pd.read_csv(values_csv)
    UGEN.update(v[v.gen == 'U'].path)


@rule('U2', 'unary', '自車必須是可駕駛的機動車（不能是行人、自行車、障礙物或故障車）')
def u2(S):
    u = g(S, 'ego', 'Road user type')
    return u is not None and not ((cls(u) == 'vehicle' and u not in STATIC) or u in ('Cyclist > Motorcycle', 'Cyclist > Moped/scooter'))


@rule('U3', 'unary', '相對於自車的屬性（初始位置、方向、相對速度、角色、可見性）不適用於自車本身')
def u3(S):
    return any(g(S, 'ego', c) is not None for c in ('State or initial state', 'Role with respect to the subject vehicle', 'Visibility'))


@rule('U4', 'unary', '自車（車輛）不做手勢')
def u4(S):
    return gf(S, 'ego', 'Enhancing conspicuity', 'Gesture') is not None


# ================= dynamic entity, within one road user
@rule('D1', 'physics', '靜止障礙物（停放車、故障車、碎片、工程機具）不會移動：不能有縱向或橫向動作（Standing still 除外）')
def d1(S):
    for role in ('risk', 'ego'):
        if cls(g(S, role, 'Road user type')) == 'static':
            a, b = lon_action(S, role), lat_action(S, role)
            if (a and a != 'Standing still') or b or g(S, role, 'Mixed action'):
                return True
    return False


@rule('D2', 'physics', '靜止障礙物不會比自車快')
def d2(S):
    return cls(g(S, 'risk', 'Road user type')) == 'static' and gf(S, 'risk', 'State or initial state', '(Initial) relative speed') == 'Faster'


@rule('D3', 'def', '行人只能做 Other 類橫向動作（例如穿越）：不換車道、不轉彎、不迴轉、不偏移；也不倒車、不停車操作')
def d3(S):
    for role in ('risk', 'ego'):
        if cls(g(S, role, 'Road user type')) == 'pedestrian':
            b, a = lat_action(S, role), lon_action(S, role)
            if (b and b != 'Other') or (a and a.startswith('Reversing')) or g(S, role, 'Mixed action'):
                return True
    return False


@rule('D4', 'def', '車燈只屬於車輛；自行車只可有頭燈（近光）與尾燈；行人、障礙物沒有車燈（故障車與停放車可開警示燈）')
def d4(S):
    for role in ('risk', 'ego'):
        u, l = g(S, role, 'Road user type'), gf(S, role, 'Enhancing conspicuity', 'Light')
        if u is None or l is None:
            continue
        c = cls(u)
        if c == 'pedestrian' or u in ('Inanimate obstacle > Debris', 'Inanimate obstacle > Construction equipment', 'Inanimate obstacle > Moving obstacle'):
            return True
        if c == 'cyclist' and l not in ('Headlight low beam', 'Taillight'):
            return True
        if u in ('Inanimate obstacle > Stationary vehicle', 'Vehicle > Disabled (broken-down) vehicle') and l not in ('Hazard light', 'Taillight'):
            return True
    return False


@rule('D5', 'def', '緊急警示燈與旋轉燈只屬於消防車、救護車、警車')
def d5(S):
    for role in ('risk', 'ego'):
        u, l = g(S, role, 'Road user type'), gf(S, role, 'Enhancing conspicuity', 'Light')
        if u and l in ('Emergency signal light', 'Beacon light') and u not in EMERGENCY:
            return True
    return False


@rule('D6', 'physics', '倒車燈只在倒車時亮；煞車燈不會在加速時亮')
def d6(S):
    for role in ('risk', 'ego'):
        l, a = gf(S, role, 'Enhancing conspicuity', 'Light'), lon_action(S, role)
        if l is None or a is None:
            continue
        if l == 'Reverse driving light' and not a.startswith('Reversing'):
            return True
        if l == 'Brake light' and a.endswith('Accelerating'):
            return True
    return False


@rule('D7', 'law', '方向燈與動作方向相反（打左燈卻右轉或右切）')
def d7(S):
    for role in ('risk', 'ego'):
        l, b = gf(S, role, 'Enhancing conspicuity', 'Light'), lat_action(S, role)
        if l is None or b is None:
            continue
        side = b.split(' > ')[-1]
        if (l == 'Left signal light' and side.startswith(('Right', 'Double right'))) or (l == 'Right signal light' and side.startswith(('Left', 'Double left'))):
            return True
    return False


@rule('D8', 'def', '手勢只屬於行人或自行車騎士（車內駕駛的手勢在車外看不到）')
def d8(S):
    u = g(S, 'risk', 'Road user type')
    return u is not None and gf(S, 'risk', 'Enhancing conspicuity', 'Gesture') is not None and cls(u) not in ('pedestrian', 'cyclist')


@rule('D9', 'physics', '機車、自行車不倒車；停車操作只屬於車輛')
def d9(S):
    for role in ('risk', 'ego'):
        u = g(S, role, 'Road user type')
        if two_wheel(u) and ((lon_action(S, role) or '').startswith('Reversing') or g(S, role, 'Mixed action')):
            return True
    return False


@rule('D10', 'physics', '靜止（Standing still）的物件不會比行進中的自車快')
def d10(S):
    return lon_action(S, 'risk') == 'Standing still' and gf(S, 'risk', 'State or initial state', '(Initial) relative speed') == 'Faster'


@rule('D11', 'def', '慢速車隊（Special convoy, slow-moving vehicle）不會比自車快')
def d11(S):
    return g(S, 'risk', 'Road user type') == 'Vehicle > Special convoy, slow-moving vehicle' and gf(
        S, 'risk', 'State or initial state', '(Initial) relative speed') == 'Faster'


@rule('D13', 'def', '橫越方向與所在側相反（從左側橫越卻一開始在自車右側）')
def d13(S):
    d, p = gf(S, 'risk', 'State or initial state', '(Initial) direction'), gf(S, 'risk', 'State or initial state', '(Initial) lateral position')
    if d is None or p is None or not d.startswith('Crossing'):
        return False
    return (d.endswith('From left') and p.startswith('To the right')) or (d.endswith('From right') and p.startswith('To the left'))


@rule('D14', 'physics', '兩輛汽車不能在同一車道內並排（Beside）；行人、機車、自行車可以')
def d14(S):
    p, q = gf(S, 'risk', 'State or initial state', '(Initial) lateral position'), gf(S, 'risk', 'State or initial state', '(Initial) longitudinal position')
    return p == 'In the same lane as the subject vehicle(s)' and q == 'Beside the subject vehicle(s)' and cls(g(S, 'risk', 'Road user type')) == 'vehicle'


@rule('D16', 'law', '右側通行的路段上（非路口），對向來車不在自車右側車道')
def d16(S):
    if '__all__' not in S or sc(S, 'Junctions') is not None:
        return False
    d, p = gf(S, 'risk', 'State or initial state', '(Initial) direction'), gf(S, 'risk', 'State or initial state', '(Initial) lateral position')
    lht = sc(S, 'Lane specification', 'Traffic direction') == 'Left-hand traffic'
    return d == 'Oncoming' and p is not None and p.startswith('To the left' if lht else 'To the right')


@rule('D17', 'physics', '風險物件撞上自車時，自車一定有碰撞（反之不一定：自車可能撞到別的物件）')
def d17(S):
    return g(S, 'risk', 'Collision information') == 'Collided' and g(S, 'ego', 'Collision information') == 'Did not collide'


@rule('D18', 'physics', '自車與風險物件都靜止時不會碰撞')
def d18(S):
    return lon_action(S, 'ego') == 'Standing still' and (lon_action(S, 'risk') == 'Standing still' or cls(g(S, 'risk', 'Road user type')) == 'static') and \
        g(S, 'ego', 'Collision information') == 'Collided'


@rule('D20', 'def', '領先（Leading）＝同車道、同方向、在自車前方；跟隨（Following）＝同車道、同方向、在自車後方')
def d20(S):
    r = g(S, 'risk', 'Role with respect to the subject vehicle')
    if r not in ('Leading', 'Following'):
        return False
    q = gf(S, 'risk', 'State or initial state', '(Initial) longitudinal position')
    p = gf(S, 'risk', 'State or initial state', '(Initial) lateral position')
    d = gf(S, 'risk', 'State or initial state', '(Initial) direction')
    want = 'In front of the subject vehicle(s)' if r == 'Leading' else 'Behind the subject vehicle(s)'
    return (q is not None and q != want) or (p is not None and p != 'In the same lane as the subject vehicle(s)') or (
        d is not None and d != 'Similar to the subject vehicle(s)')


@rule('D21', 'physics', '橫越自車路徑的車輛一開始不會和自車在同一車道（行人、自行車可以已經走進車道）')
def d21(S):
    d, p = gf(S, 'risk', 'State or initial state', '(Initial) direction'), gf(S, 'risk', 'State or initial state', '(Initial) lateral position')
    return d is not None and d.startswith('Crossing') and p == 'In the same lane as the subject vehicle(s)' and cls(g(S, 'risk', 'Road user type')) == 'vehicle'


@rule('D22', 'def', '倒車時不迴轉、不換車道、不偏移')
def d22(S):
    for role in ('risk', 'ego'):
        a, b = lon_action(S, role), lat_action(S, role)
        if a and a.startswith('Reversing') and b and (b.endswith('U-turn') or b.startswith(('Changing lane', 'Swerving'))):
            return True
    return False


@rule('D23', 'def', '停車操作本身就是動作：不同時換車道、迴轉、偏移或跟車道行駛')
def d23(S):
    for role in ('risk', 'ego'):
        b = lat_action(S, role)
        if g(S, role, 'Mixed action') and b and (b.endswith('U-turn') or b.startswith(('Changing lane', 'Swerving', 'Following lane'))):
            return True
    return False


@rule('D24', 'physics', '靜止（Standing still）時沒有橫向動作，也不做停車操作')
def d24(S):
    return any(lon_action(S, r) == 'Standing still' and (lat_action(S, r) or g(S, r, 'Mixed action')) for r in ('risk', 'ego'))


@rule('D25', 'def', '停車操作需要停車位、停車場、停車塔或停車道')
def d25(S):
    if '__all__' not in S or not any(g(S, r, 'Mixed action') for r in ('risk', 'ego')):
        return False
    return not (sc(S, 'Drivable area type') == 'Parking space' or sc(S, 'Special structures') in ('Parking area', 'Parking garage')
                or sc(S, 'Lane specification', 'Lane type') == 'Parking')


@rule('D26', 'physics', '自車靜止時，風險物件不可能比自車慢；速度相近就表示風險物件也靜止，不能有行駛動作')
def d26(S):
    if lon_action(S, 'ego') != 'Standing still':
        return False
    rel = gf(S, 'risk', 'State or initial state', '(Initial) relative speed')
    if rel == 'Slower':
        return True
    a = lon_action(S, 'risk') or ''
    return rel == 'Similar to the subject vehicle(s)' and (a.startswith(('Driving forward', 'Reversing')) or lat_action(S, 'risk') is not None)


@rule('D27', 'physics', '要碰撞兩者必須互相接近：同向前方的物件在自車靜止、或比自車快且沒有減速時，只會越離越遠；同向後方的物件比自車慢且沒有加速時追不上')
def d27(S):
    if g(S, 'ego', 'Collision information') != 'Collided' and g(S, 'risk', 'Collision information') != 'Collided':
        return False
    if gf(S, 'risk', 'State or initial state', '(Initial) direction') != 'Similar to the subject vehicle(s)':
        return False
    if lat_action(S, 'risk') or lat_action(S, 'ego'):
        return False                                   # a lane change or turn can bring them together
    q = gf(S, 'risk', 'State or initial state', '(Initial) longitudinal position')
    rel = gf(S, 'risk', 'State or initial state', '(Initial) relative speed')
    ra, ea = lon_action(S, 'risk') or '', lon_action(S, 'ego') or ''
    if q == 'In front of the subject vehicle(s)':
        if ea == 'Standing still' and not ra.startswith('Reversing'):
            return True
        return rel == 'Faster' and ra.split(' > ')[-1] in ('Keeping speed', 'Accelerating') and not ra.startswith('Reversing')
    if q == 'Behind the subject vehicle(s)':
        return rel == 'Slower' and ra.split(' > ')[-1] != 'Accelerating' and not ea.startswith('Reversing') and ea.split(' > ')[-1] != 'Decelerating' \
            and ea != 'Standing still'
    return False


# ================= dynamic entity x scenery
@rule('S1', 'law', '高速公路上沒有行人、自行車、輪椅、機慢車（路肩旁的駕駛人除外）')
def s1(S):
    if sc(S, 'Drivable area type') != MOTORWAY:
        return False
    for role in ('risk', 'ego'):
        u = g(S, role, 'Road user type')
        if u and (cls(u) in ('pedestrian', 'cyclist') and u not in ('Pedestrian > Motorists on the roadside (e.g. person next to stranded vehicle, changing tire)',
                                                                     'Cyclist > Motorcycle')):
            return True
    return False


@rule('S2', 'def', '換車道需要至少 2 個車道（雙換道需要至少 3 個）')
def s2(S):
    n = lanes(S)
    if n is None:
        return False
    for role in ('risk', 'ego'):
        b = lat_action(S, role)
        if b and b.startswith('Changing lane'):
            if n < 2 or ('Double' in b and n < 3):
                return True
    return False


@rule('S3', 'def', '轉彎、迴轉需要路口、車道出入口、停車場或車道（Driveway）')
def s3(S):
    j, t, s = sc(S, 'Junctions'), sc(S, 'Drivable area type'), sc(S, 'Special structures')
    if j is not None or t in ('Driveway', 'Parking space') or s in ('Parking area', 'Parking garage'):
        return False
    if '__all__' not in S:
        return False           # partial scenario: a missing junction is unknown, not absent
    for role in ('risk', 'ego'):
        b = lat_action(S, role)
        if b and b.startswith('Turning') and not b.endswith('U-turn'):
            return True
    return False


@rule('S4', 'law', '高速公路沒有平面路口與圓環（只有立體交叉）')
def s4(S):
    j = sc(S, 'Junctions')
    return sc(S, 'Drivable area type') == MOTORWAY and j is not None and j != 'Intersection > Grade separated'


@rule('S5', 'law', '高速公路是分隔、單向至少 2 車道，沒有人行道、雙向車道、行人穿越道、停車道、電車或鐵道車道')
def s5(S):
    if sc(S, 'Drivable area type') != MOTORWAY:
        return False
    return (lanes(S) == 1 or sc(S, 'Drivable area geometry', 'Transverse plane') in ('Undivided', 'Pavements')
            or sc(S, 'Lane specification', 'Lane type') in ('Bidirectional', 'Parking', 'Sidewalk', 'Tram', 'Rail', 'Biking')
            or sc(S, 'Special structures') in ('Pedestrian crossing', 'Parking area', 'Parking garage', 'Rail crossing'))


@rule('S6', 'law', '高速公路上不迴轉、不倒車、不停車操作')
def s6(S):
    if sc(S, 'Drivable area type') != MOTORWAY:
        return False
    return any((lat_action(S, r) or '').endswith('U-turn') or (lon_action(S, r) or '').startswith('Reversing') or g(S, r, 'Mixed action')
               for r in ('risk', 'ego'))


@rule('S7', 'def', '在相鄰車道需要至少 2 個車道；在相鄰車道之外需要至少 3 個車道（以雙向合計）')
def s7(S):
    n, p = lanes(S), gf(S, 'risk', 'State or initial state', '(Initial) lateral position')
    if n is None or p is None:
        return False
    return (p.endswith('In the adjacent lane') and n < 2) or (p.endswith('Next to the adjacent lane') and n < 3)


@rule('S8', 'def', '車輛（非行人）橫越自車路徑需要路口、出入口或停車場')
def s8(S):
    d, u = gf(S, 'risk', 'State or initial state', '(Initial) direction'), g(S, 'risk', 'Road user type')
    if d is None or not d.startswith('Crossing') or cls(u) != 'vehicle':
        return False
    if '__all__' not in S:
        return False
    j, t, s = sc(S, 'Junctions'), sc(S, 'Drivable area type'), sc(S, 'Special structures')
    return j is None and t not in ('Driveway', 'Parking space') and s not in ('Parking area', 'Parking garage')


@rule('S9', 'def', '圓環不在隧道、高速公路上；隧道內沒有平面路口')
def s9(S):
    j = sc(S, 'Junctions')
    return sc(S, 'Special structures') == 'Tunnel' and j is not None and j != 'Intersection > Grade separated'


@rule('S10', 'law', '高速公路上沒有橫越自車路徑的交通（沒有平面交叉）')
def s10(S):
    d = gf(S, 'risk', 'State or initial state', '(Initial) direction')
    return sc(S, 'Drivable area type') == MOTORWAY and d is not None and d.startswith('Crossing')


@rule('S11', 'def', '停車位（Parking space）不是路口，也不換車道')
def s11(S):
    if sc(S, 'Drivable area type') != 'Parking space':
        return False
    return sc(S, 'Junctions') is not None or any((lat_action(S, r) or '').startswith('Changing lane') for r in ('risk', 'ego'))


# ================= scenery x scenery
@rule('C1', 'def', '最少車道數不能大於車道數')
def c1(S):
    a, b = sc(S, 'Lane specification', 'Minimum number of lanes'), lanes(S)
    return a is not None and b is not None and int(a.split()[0]) > b


@rule('C2', 'def', '匝道類車道型態只出現在高速公路或匝道；停車道不在高速公路')
def c2(S):
    t, l = sc(S, 'Drivable area type'), sc(S, 'Lane specification', 'Lane type')
    if t is None or l is None:
        return False
    if l in ('Entry', 'Exit', 'On-ramp', 'Off-ramp', 'Connecting ramp') and t not in (MOTORWAY, 'Slip road or off-ramp', 'Primary road (e.g. dual-carriage way, single carriage way)'):
        return True
    return False


@rule('C3', 'def', '超高（banking）只在彎道上')
def c3(S):
    return sc(S, 'Drivable area geometry', 'Transverse plane') == 'Superelevation/banking' and sc(S, 'Drivable area geometry', 'Horizontal plane') == 'Straight'


@rule('C4', 'def', '「沒有邊界」與路肩、實體護欄、邊線同時存在；「非結構化」與標線同時存在')
def c4(S):
    e = sc(S, 'Drivable area edge')
    if e is None:
        return False
    if e == 'No edge' and any(sc(S, 'Drivable area edge', f) for f in ('Shoulder', 'Solid barriers (e.g. grating, rails, curb, cones)', 'Line markers')):
        return True
    return e == 'Unstructured' and any(sc(S, 'Road surface marking', f) for f in ('Line type', 'Line colour', 'Marker type', 'Line marker'))


@rule('C5', 'def', '標線「缺少」時不會有標線型式、顏色或材料')
def c5(S):
    return sc(S, 'Road surface marking', 'Quality') == 'Missing' and any(
        sc(S, 'Road surface marking', f) for f in ('Line type', 'Line colour', 'Marker type', 'Line marker'))


@rule('C6', 'law', '鬆散路面（砂石、泥土）不是高速公路，也沒有標線')
def c6(S):
    if sc(S, 'Drivable area surface', 'Drivable area surface type') != 'Loose (e.g. gravel, earth, sand, snow)':
        return False
    return sc(S, 'Drivable area type') == MOTORWAY or any(sc(S, 'Road surface marking', f) for f in ('Line type', 'Line colour', 'Marker type'))


@rule('C8', 'def', '分隔道路（Divided）沒有雙向共用車道（Bidirectional）')
def c8(S):
    return sc(S, 'Drivable area geometry', 'Transverse plane') == 'Divided' and sc(S, 'Lane specification', 'Lane type') == 'Bidirectional'


@rule('C9', 'def', '只有 1 個車道的道路不會是分隔道路，也沒有中央分隔車道')
def c9(S):
    return lanes(S) == 1 and (sc(S, 'Drivable area geometry', 'Transverse plane') == 'Divided' or sc(S, 'Lane specification', 'Lane type') == 'Median')


# ================= environment
@rule('E1', 'physics', '下雨需要雲：下雨時天空不會是晴朗無雲')
def e1(S):
    r, c = sc(S, 'Weather', 'Precipitation'), sc(S, 'Illumination', 'Cloudiness')
    if r is None or c is None:
        return False
    return r.split(' > ')[-1] in RAIN and c == 'Clear'


@rule('E2', 'physics', '沙塵不會和中雨以上同時出現（雨水壓住沙塵）')
def e2(S):
    r = sc(S, 'Weather', 'Precipitation')
    return g(S, 'scene', 'Particulates') == 'Sand and dust' and r is not None and r.split(' > ')[-1] in ('Moderate rain', 'Heavy rain')


@rule('E3', 'def', '路燈、對向車燈等人工照明只在夜間或低照度時才是照明條件；室內照明只在停車塔或隧道')
def e3(S):
    a, t = sc(S, 'Illumination', 'Artificial illumination'), sc(S, 'Illumination', 'Time of the day')
    if a is None:
        return False
    if a == 'Indoor light (e.g. parking facilities)':
        s = sc(S, 'Special structures')
        return s is not None and s not in ('Parking garage', 'Tunnel')
    return t == 'Daytime'


@rule('E4', 'physics', '隧道、停車塔內不會下雨')
def e4(S):
    return sc(S, 'Special structures') in ('Tunnel', 'Parking garage') and rain(S)



@rule('E5', 'physics', '路面濕滑、積水或淹水時不會揚起沙塵')
def e5(S):
    return g(S, 'scene', 'Particulates') == 'Sand and dust' and sc(S, 'Drivable area surface', 'Drivable area induced surface condition') in (
        'Wet', 'Standing water', 'Flooded')


@rule('E6', 'physics', '中雨以上路面一定是濕的（濕滑、積水或淹水）')
def e6(S):
    if '__all__' not in S:
        return False
    r = sc(S, 'Weather', 'Precipitation')
    return r is not None and r.split(' > ')[-1] in ('Moderate rain', 'Heavy rain') and sc(
        S, 'Drivable area surface', 'Drivable area induced surface condition') not in ('Wet', 'Standing water', 'Flooded')

def violations(S):
    return [r['id'] for r in RULES if r['f'](S)]
