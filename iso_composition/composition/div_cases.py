"""Generalisation case browser data for experiment C (user 2026-11-03: which cases really generalise, explained by what the model
learned -- the conditions, condition pairs and compositions it saw in training -- with scenario videos to compare).

For one run (capability iteration) and one test group (div_exp_summary: train-all / seen / new-comp / new-pair / new-value) every core
composition of the group (11-03, user: every group judged by the complete composition) gets
  tests      its test records with the selected measure (orig / sep), unit mean and success (mean >= threshold)
  evidence   what training offered for it, counted in training EVENTS (independent recordings):
               seen      training events with exactly this core composition
               new-comp  every core-dimension pair of the composition with its training events (all > 0 by definition), and the
                         training compositions that differ in one core dimension
               new-pair  every unseen pair in its records; per pair each value alone (events) and what it WAS paired with
               new-value every unseen value in its records with the values of that dimension the run did see
  nearest    for the unit's best and worst test record: the training record sharing the most condition values (ties: more core
             values), with shared / differing values -> side-by-side videos
    from div_cases import cases; cases('rb__r2x_divK40_s0_gt', 'risk', 0.3, 'new-pair')
"""
import itertools
from collections import defaultdict

import numpy as np

from diversity import CORE, comp, load, short, tuples
from div_exp_summary import measure

ROLE = {'ego': '自車', 'risk': '風險物件', 'scene': '場景'}


def lab(item):
    """('risk|Dynamic entity > Lateral action', 'Dynamic entity > Lateral action > Turning > Left') -> 風險物件 Lateral action: Left"""
    dim, v = item
    role, path = dim.split('|', 1) if '|' in dim else ('', dim)
    return '%s %s：%s' % (ROLE.get(role, role), short(path), short(v))


def items(v, dims):
    return {(k, x) for k in dims if k in v for x in v[k]}


def cases(it, meas, th, grp):
    d = load(it)
    m = measure(d, it, meas)
    d = d.assign(score=m.riou.values if m is not None else np.nan)
    tr, te = d[d.split == 'train'], d[d.split == 'test']
    dims = sorted({k for v in d.v for k in v})   # all 24 ISO dimensions: only for the nearest-training-scenario match and labels
    core = [k for k in CORE]                       # novelty and evidence: the 5 core dimensions (11-03, user)
    # training evidence, in events, with one example record each
    ev1, ev2, evc, ex = defaultdict(set), defaultdict(set), defaultdict(set), {}
    tri = []
    for v, e, var, o in zip(tr.v, tr.event, tr.variant, tr.obj):
        its = items(v, dims)
        tri.append((its, {i for i in its if i[0] in core}, var, int(o), e))
        for i in items(v, core):
            ev1[i].add(e); ex.setdefault(i, (var, int(o)))
        for p in tuples(v, core, 2):
            ev2[p].add(e); ex.setdefault(p, (var, int(o)))
        c = comp(v, CORE)
        evc[c].add(e); ex.setdefault(c, (var, int(o)))
    s1, s2 = {(i,) for i in ev1}, set(ev2)        # tuples(v, dims, 1) yields 1-tuples
    # non-core values seen in training: a record whose novelty is only outside the core (weather, lanes, ...) stays in its core group,
    # but is tagged so that effect stays visible
    nc_seen = {i for t in tri for i in t[0] if i[0] not in core}
    # test records -> group and units (same rule as div_exp_summary); 'train-all' (11-03): every training composition on its own
    # training records instead (fit to what was learned, no nearest-training comparison: the record IS training data)
    units = defaultdict(list)
    if grp == 'train-all':
        for v, var, o, e, sc in zip(tr.v, tr.variant, tr.obj, tr.event, tr.score):
            units[comp(v, CORE)].append(dict(variant=var, obj=int(o), event=e, score=None if sc != sc else float(sc), v=v))
    for v, var, o, e, sc in (zip(te.v, te.variant, te.obj, te.event, te.score) if grp != 'train-all' else ()):
        n1 = sorted(set(tuples(v, core, 1)) - s1)
        n2 = sorted(set(tuples(v, core, 2)) - s2)
        g = 'new-value' if n1 else 'new-pair' if n2 else 'new-comp' if comp(v, CORE) not in evc else 'seen'
        if g != grp:
            continue
        # 11-03 (user): every group judged by the complete (core) composition; the unseen pairs / values that put the record in
        # its group are kept as the composition's evidence
        units[comp(v, CORE)].append(dict(variant=var, obj=int(o), event=e, score=None if sc != sc else float(sc), v=v,
                                         n1=[x[0] for x in n1], n2=n2, env=sorted(i for i in items(v, dims) if i[0] not in core and i not in nc_seen)))

    def nearest(v):
        its = items(v, dims)
        ci = {i for i in its if i[0] in core}
        b = max(tri, key=lambda t: (len(t[0] & its), len(t[1] & ci)))
        dif = []
        for k in core + [k for k in dims if k not in core]:
            a_, b_ = sorted(x for (kk, x) in its if kk == k), sorted(x for (kk, x) in b[0] if kk == k)
            if a_ != b_:
                dif.append(dict(dim=lab((k, ''))[:-1], test=' + '.join(short(x) for x in a_) or '—', train=' + '.join(short(x) for x in b_) or '—',
                                core=k in core))
        return dict(variant=b[2], obj=b[3], event=b[4], shared=len(b[0] & its), total=len(its), diff=dif)

    out = []
    for u, recs in units.items():
        sc = [r['score'] for r in recs if r['score'] is not None]
        mean = float(np.mean(sc)) if sc else None
        recs = sorted(recs, key=lambda r: -1 if r['score'] is None else r['score'], reverse=True)
        o = dict(n_records=len(recs), n_events=len({r['event'] for r in recs}), mean=mean, ok=mean is not None and mean >= th,
                 tests=[{k: r[k] for k in ('variant', 'obj', 'event', 'score')} for r in recs[:8]])
        envc = defaultdict(int)
        for r in recs:
            for i in r.get('env', ()):
                envc[i] += 1
        o['env'] = dict(records=sum(1 for r in recs if r.get('env')), values=[dict(value=lab(i), records=n) for i, n in sorted(envc.items(), key=lambda t: -t[1])][:6])
        o['label'] = [('%s %s：%s' % (ROLE[k.split('|')[0]], short(k.split('|')[1]), x)) for k, x in zip(CORE, u)]
        if grp in ('seen', 'new-comp', 'train-all'):
            if grp in ('seen', 'train-all'):
                o['evidence'] = dict(kind='comp', events=len(evc[u]), example=ex[u], train=grp == 'train-all')
            else:
                # pairs of the record's real core values (a composition shows short names, multi-valued dims joined by ' + ')
                ci = sorted(items(recs[0]['v'], core))
                prs = []
                for x, y in itertools.combinations(ci, 2):
                    if x[0] == y[0]:
                        continue
                    p = (x, y) if (x, y) in ev2 else (y, x)
                    prs.append(dict(a=lab(x), b=lab(y), events=len(ev2.get(p, ())), example=ex.get(p)))
                one = []
                for c, es in evc.items():
                    dd = [i for i in range(len(CORE)) if c[i] != u[i]]
                    if len(dd) == 1:
                        i = dd[0]
                        one.append(dict(dim='%s %s' % (ROLE[CORE[i].split('|')[0]], short(CORE[i].split('|')[1])), test=u[i], train=c[i],
                                        events=len(es), example=ex[c]))
                o['evidence'] = dict(kind='pairs', pairs=sorted(prs, key=lambda p: p['events']), one_off=sorted(one, key=lambda x: -x['events'])[:6])
        elif grp == 'new-pair':
            # every unseen pair of the composition's records (how many of its records carry it); per pair, each value alone and what
            # it WAS paired with in the other value's dimension
            cnt = defaultdict(int)
            for r in recs:
                for pr in r['n2']:
                    cnt[pr] += 1
            prs = []
            for (a, b), n in sorted(cnt.items(), key=lambda t: -t[1]):
                side = []
                for x, y in ((a, b), (b, a)):
                    partners = defaultdict(set)
                    for i, es in ev2.items():
                        if x in i:
                            z = i[0] if i[1] == x else i[1]
                            if z[0] == y[0]:
                                partners[z] |= es
                    side.append(dict(value=lab(x), events=len(ev1[x]), example=ex.get(x), other_dim=lab((y[0], ''))[:-1],
                                     partners=[dict(value=short(z[1]), events=len(es)) for z, es in sorted(partners.items(), key=lambda t: -len(t[1]))][:6]))
                prs.append(dict(a=lab(a), b=lab(b), records=n, sides=side))
            o['evidence'] = dict(kind='pair', pairs=prs)
        else:
            cnt = defaultdict(int)
            for r in recs:
                for it_ in r['n1']:
                    cnt[it_] += 1
            vals = []
            for (dim, x), n in sorted(cnt.items(), key=lambda t: -t[1]):
                seen = sorted(((y, es) for (k, y), es in ev1.items() if k == dim), key=lambda t: -len(t[1]))
                vals.append(dict(value=lab((dim, x)), records=n, dim=lab((dim, ''))[:-1],
                                 seen=[dict(value=short(y), events=len(es), example=ex[(dim, y)]) for y, es in seen][:8]))
            o['evidence'] = dict(kind='value', values=vals)
        if recs and grp != 'train-all':
            o['nearest'] = dict(best=nearest(recs[0]['v']), worst=nearest(recs[-1]['v']) if len(recs) > 1 else None)
        out.append(o)
    out.sort(key=lambda o: (-(o['mean'] if o['mean'] is not None else -1), -o['n_records']))
    # successful compositions -> how many independent events they rest on
    ok_ev = {r['event'] for u, recs in units.items() for r in recs if r['score'] is not None and r['score'] >= th
             and np.mean([x['score'] for x in recs if x['score'] is not None]) >= th}
    return dict(it=it, meas=meas, th=th, grp=grp, units=out, n_units=len(out), n_ok=sum(o['ok'] for o in out), n_ok_events=len(ok_ev))
