"""D3T transfer with ISO conditions held fixed (user 11-22; EXPLORATORY, not part of the pre-registered H1 in d3t_analyze.py).

Question: is the transfer seen in H1 really composition transfer, or does it ride on town / weather / light / road surface /
traffic density (which differ in performance and come along with the source variants a run happens to draw)?

Condition of a variant (from its name, e.g. 10_i-1_1_c_l_r_1_0_HardRainSunset_low_):
  town     first token (Town01..Town10)             -- nested in events
  weather  Clear / Cloudy / Wet / MidRain / HardRain -- varies within an event
  light    Noon / Sunset
  road     dry = Clear, Cloudy;  wet = Wet, MidRain, HardRain (derived from the CARLA weather preset; no separate surface label)
  density  low / mid / high

analyze(filters, mode)
  filters  {factor: value}; only held-out test records of that condition enter y[r, t] (record -> event mean -> target mean)
  mode 'all'   exposure x_M[r, t] = all windows of run r from sources sharing pattern M with t (same as H1)
  mode 'match' x_M split into windows whose source variant has the SAME value on every fixed factor (x_M|same) and the rest
               (x_M|other), plus x_none|same = same-condition windows from non-sharing sources (does same-condition data alone help?)
  fit: within-target OLS, pair-clustered CR1 SE (d3t_analyze.fit), BH over the shown coefficients
Cache (python d3t_strata.py): out/d3h/transfer/strata_y.parquet (run, variant, obj, riou of held-out targets),
                              strata_x.parquet (run, variant, windows, composition, conditions)."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from capability import P1
from diversity import OUT
from d3t_analyze import TD, PATS, LEAK, fit, bh, shared

FACT = ['town', 'weather', 'light', 'road', 'density']
LAB = dict(town='城鎮', weather='天氣', light='光照', road='路面（由天氣推得）', density='交通密度')
MIN_T = 4


def cond(v):
    s = pd.Series(v)
    w = s.str.split('_').str[-3]
    out = pd.DataFrame({'town': 'Town' + s.str.split('_').str[0].str.zfill(2),
                        'light': np.where(w.str.endswith('Sunset'), 'Sunset', 'Noon'),
                        'weather': w.str.replace('Sunset', '').str.replace('Noon', '').str.replace('Mid(Rainy|Rain)', 'MidRain', regex=True),
                        'density': s.str.split('_').str[-2]})
    out['road'] = np.where(out.weather.isin(['Clear', 'Cloudy']), 'dry', 'wet')
    return out


def build():
    from bpt_space import where_map
    D = json.load(open(os.path.join(TD, 'design.json')))
    rec = pd.read_parquet(os.path.join(OUT, 'bpt', 'records.parquet'))
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    tg = set(pd.read_csv(os.path.join(TD, 'targets.csv')).target)
    T = rec[(rec.cs_split == 'test') & rec.c.isin(tg)][['variant', 'obj', 'event', 'c']]
    Y = []
    for r in D['runs']:
        d = os.path.join(P1, 'rows_detd3_%s_test' % r['name'])
        if not os.path.exists(os.path.join(d, 'done')):
            continue
        x = pd.concat([pd.read_parquet(f, columns=['variant', 'obj_id', 'risk', 'risk_iou']) for f in sorted(glob.glob(os.path.join(d, 'chunk_*.parquet')))])
        s = x[x.risk == 1].groupby(['variant', 'obj_id']).risk_iou.mean().reset_index().rename(columns={'obj_id': 'obj', 'risk_iou': 'riou'})
        Y.append(T.merge(s, on=['variant', 'obj']).dropna(subset=['riou']).assign(run=r['name'], pair=r['pair']))
    Y = pd.concat(Y, ignore_index=True)
    Y = pd.concat([Y.reset_index(drop=True), cond(Y.variant.values)], axis=1)
    # training windows per (run, single-composition variant), same rule as d3_transfer (multi-composition variants count 0)
    tr = rec[rec.cs_split == 'train'].groupby('variant').c.agg(lambda q: sorted(set(q)))
    w = where_map()
    X = []
    for r in D['runs']:
        for v in r['variants']:
            cs = tr[v]
            if len(cs) == 1:
                X.append(dict(run=r['name'], variant=v, comp=cs[0], win=len(os.listdir(os.path.join(w[v], 'rgb_front'))) - 2))
    X = pd.DataFrame(X)
    X = pd.concat([X, cond(X.variant.values)], axis=1)
    chk = X.groupby(['run', 'comp']).win.sum()
    ref = pd.Series({(r['name'], c): n for r in D['runs'] for c, n in r['used_compositions'].items()})
    bad = int((chk.reindex(ref.index).fillna(0) != ref).sum())
    Y.to_parquet(os.path.join(TD, 'strata_y.parquet'))
    X.to_parquet(os.path.join(TD, 'strata_x.parquet'))
    print('y rows %d (%d runs), x rows %d, window mismatches vs design.json %d' % (len(Y), Y.run.nunique(), len(X), bad))


_C = {}


def _load():
    fy, fx = os.path.join(TD, 'strata_y.parquet'), os.path.join(TD, 'strata_x.parquet')
    key = (os.path.getmtime(fy), os.path.getmtime(fx))
    if _C.get('key') != key:
        _C.update(key=key, Y=pd.read_parquet(fy), X=pd.read_parquet(fx), D=json.load(open(os.path.join(TD, 'design.json'))))
    return _C['Y'], _C['X'], _C['D']


def options():
    Y, X, _ = _load()
    o = {}
    for f in FACT:
        g = Y.drop_duplicates(['variant', 'obj']).groupby(f)
        o[f] = [dict(value=k, records=int(len(v)), targets=int(v.c.nunique()), events=int(v.event.nunique()),
                     train_share=float(X.loc[X[f] == k, 'win'].sum() / X.win.sum())) for k, v in g]
    return dict(factors=FACT, labels=LAB, options=o)


def _design(Y, X, filters, mode):
    pair = Y.groupby('run').pair.first()
    tgts = sorted(Y.c.unique())
    same = np.ones(len(X), bool)
    for f, v in filters.items():
        same &= (X[f] == v).to_numpy()
    X = X.assign(same=same)
    rows = []
    for run, g in X.groupby('run'):
        if run not in pair.index:
            continue
        cw = g.groupby(['comp', 'same']).win.sum()
        for t in tgts:
            tt = t.split('|')
            row = dict(run=run, pair=int(pair[run]), target=t)
            for p in PATS:
                row[p] = 0.0
                if mode == 'match':
                    row[p + '|same'] = row[p + '|other'] = 0.0
            row['none|same'] = 0.0
            for (c, s), n in cw.items():
                m = shared(c.split('|'), tt)
                if m:
                    row[m] += n / 1000
                    if mode == 'match':
                        row[m + ('|same' if s else '|other')] += n / 1000
                elif s:
                    row['none|same'] += n / 1000
            rows.append(row)
    return pd.DataFrame(rows)


def analyze(filters=None, mode='all', drop_leak=False):
    Y, X, D = _load()
    filters = {k: v for k, v in (filters or {}).items() if k in FACT and v}
    y = Y
    for f, v in filters.items():
        y = y[y[f] == v]
    if drop_leak:
        y = y[y.c != LEAK]
    info = dict(filters=filters, mode=mode, records=int(y[['variant', 'obj']].drop_duplicates().shape[0]), targets=int(y.c.nunique()),
                events=int(y.event.nunique()), runs=int(y.run.nunique()), pairs_complete=int((y.groupby('pair').run.nunique() == 2).sum()))
    # performance of the stratum (descriptive): run-mean of held-out macro Risk-IoU, per target
    yt = y.groupby(['run', 'c', 'event']).riou.mean().groupby(['run', 'c']).mean().rename('y').reset_index().rename(columns={'c': 'target'})
    info['macro_mean'] = float(yt.groupby('run').y.mean().mean()) if len(yt) else None
    info['per_target'] = [dict(target=t, y=float(g.y.mean()), sd_runs=float(g.y.std()), records=int(y[y.c == t][['variant', 'obj']].drop_duplicates().shape[0]))
                          for t, g in yt.groupby('target')]
    if info['targets'] < MIN_T or info['pairs_complete'] < 4:
        info['fit'] = None
        info['why'] = '條件下只剩 %d 個 target（至少 %d）／%d 組完整 pair（至少 4）' % (info['targets'], MIN_T, info['pairs_complete'])
        return info
    L = _design(Y, X, filters, mode).merge(yt, on=['run', 'target'])
    cols = (PATS if mode == 'all' else [p + s for p in PATS for s in ('|same', '|other')]) + (['none|same'] if filters else [])
    m = fit(L, cols=cols)
    m['p_bh'] = bh(m['p'])
    # exposure spread per column (how much variation the estimate rests on)
    m['cols'] = cols
    m['x_sd'] = [float(L.groupby('target')[c].transform(lambda v: v - v.mean()).std()) for c in cols]
    m['x_mean'] = [float(L[c].mean()) for c in cols]
    m['n_obs'] = int(len(L))
    info['fit'] = m
    return info


def overview():
    """performance of every condition value (descriptive, all finished runs) + H1-pattern betas within each value (mode all)"""
    Y, _, _ = _load()
    ev = lambda y: y.groupby(['run', 'c', 'event']).riou.mean().groupby(['run', 'c']).mean()
    base = ev(Y)
    out = {}
    for f in FACT:
        out[f] = []
        for o in options()['options'][f]:
            a = analyze({f: o['value']})
            # target-matched: same target, same run, this condition minus the target's all-condition mean -> mean over runs, then targets
            mixed = set(Y.loc[Y[f] != o['value'], 'c'])         # town is nested in events: a target seen in only this value gives 0 by construction
            dl = (ev(Y[(Y[f] == o['value']) & Y.c.isin(mixed)]) - base).dropna().groupby('c').mean()
            se = float(dl.std() / np.sqrt(len(dl))) if len(dl) >= 3 else None
            r = dict(value=o['value'], records=a['records'], targets=a['targets'], events=a['events'], macro=a['macro_mean'], train_share=o['train_share'],
                     adj=float(dl.mean()) if len(dl) else None, adj_targets=int(len(dl)), adj_ci=[float(dl.mean() - 1.96 * se), float(dl.mean() + 1.96 * se)] if se else None)
            if a['fit']:
                r.update(beta=a['fit']['beta'], ci_lo=a['fit']['ci_lo'], ci_hi=a['fit']['ci_hi'], p_bh=a['fit']['p_bh'])
            out[f].append(r)
    a = analyze()
    return dict(all=dict(beta=a['fit']['beta'], ci_lo=a['fit']['ci_lo'], ci_hi=a['fit']['ci_hi'], p_bh=a['fit']['p_bh']), factors=out,
                runs=a['runs'], pairs_complete=a['pairs_complete'], runs_total=len(_load()[2]['runs']))


if __name__ == '__main__':
    if '--no-build' not in sys.argv:
        build()
    a = analyze()
    print('all: targets %d records %d runs %d' % (a['targets'], a['records'], a['runs']))
    for p, b, q in zip(a['fit']['cols'], a['fit']['beta'], a['fit']['p_bh']):
        print('  %-8s %+.3f  p_BH %.3f' % (p, b, q))
    ov = overview()
    json.dump(ov, open(os.path.join(TD, 'strata_overview.json'), 'w'), indent=1)
    for f, rows in ov['factors'].items():
        for r in rows:
            print('%-8s %-8s rec %3d tgt %2d macro %.3f adj %+.3f %s D1 %s' % (f, r['value'], r['records'], r['targets'], r['macro'] or 0, r['adj'] or 0, np.round(r['adj_ci'], 3) if r['adj_ci'] else '',
                                                                  '%+.3f' % r['beta'][0] if r.get('beta') and r['beta'][0] is not None else '-'))
