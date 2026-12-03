"""What the road users of a (complete) scenario need from the location, shared by cover.py (map bitmask) and execute.py (placement):
same-direction lanes (lane change, adjacent / next lane), an opposite lane (oncoming), a junction ahead (turning, a crossing vehicle).
Crossing pedestrians / cyclists / moving obstacles start at the roadside and need nothing extra."""


def tail(d, role, cat, facet=None):
    for k, v in d.items():
        if k == '__all__':
            continue
        r, dm = k.split('|', 1)
        if r != role or dm.split(' > ')[1] != cat:
            continue
        p = v.split(' > ')
        if facet is None:
            return ' > '.join(p[2:])
        if len(p) > 3 and p[2] == facet:
            return ' > '.join(p[3:])
    return None


def needs(d):
    n = dict(same=1, opp=False, junction=False)
    for role in ('ego', 'risk'):
        b = tail(d, role, 'Lateral action') or ''
        if b.startswith('Changing lane'):
            n['same'] = max(n['same'], 3 if 'Double' in b else 2)
        if b.startswith('Turning'):
            n['junction'] = True
    dr = tail(d, 'risk', 'State or initial state', '(Initial) direction') or ''
    p = tail(d, 'risk', 'State or initial state', '(Initial) lateral position') or ''
    u = tail(d, 'risk', 'Road user type') or 'Vehicle'
    if dr == 'Oncoming':
        n['opp'] = True
    if dr.startswith('Crossing') and u.split(' > ')[0] == 'Vehicle':
        n['junction'] = True
    if p and not p.startswith('In the same lane') and not dr.startswith('Crossing'):
        n['same'] = max(n['same'], 3 if p.endswith('Next to the adjacent lane') else 2)
    return n


def need_keys(d):
    n = needs(d)
    k = []
    if n['same'] >= 2:
        k.append('need:same%d' % min(n['same'], 3))
    if n['opp']:
        k.append('need:opp')
    if n['junction']:
        k.append('need:junction')
    return k
