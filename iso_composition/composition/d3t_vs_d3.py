"""Does D3T reproduce the D3 (Phase 2A) transfer conclusions?  (user 11-19: "這需要做到D3T的實驗上也要呈現是否跟D3的結論一樣")
Reads the same exploratory analysis run on both sets (d3p_transfer*.py with TR_SET=phase2a / d3t) and checks the D3 conclusions listed in
CHECKS.  The list is written to out/d3h/transfer/d3t_vs_d3_checks.json the first time (11-19, when D3T had 1 complete pair, before any
D3T transfer estimate existed) and is read from there afterwards, so it cannot be tuned to the D3T results.  Worded as learned transfer
ability.  Not the pre-registered H1 test (d3t_analyze.py) -- a side-by-side replication check.
  directional claim (> 0 / < 0)   agree = same sign and 95 % CI excludes 0; same sign, CI includes 0 = same direction, not shown;
                                  opposite sign = opposite (significant or not)
  null claim (about 0)            agree = CI includes 0
  11-20 (user: D3T must consider Single-Condition and Pairwise coverage): checks V1-V6 appended to the locked list (EXTRA); appending is
  only allowed while D3T is not ready (< 4 complete pairs, no D3T estimate), and the time is recorded
  ranking claim                   Spearman of the D3 and D3T estimates over the items estimable in both; agree = rho > 0 and p < 0.05
    python d3t_vs_d3.py   -> out/d3h/transfer/d3t_vs_d3.json"""
import datetime
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from d3t_analyze import TD

CHECKS = [
    dict(id='P1', level='pattern', item='D1', claim='>0', text='共享車種（D1）的資料有 transfer 效果（γ ＞ 0）'),
    dict(id='P2', level='pattern', item='D1+D2', claim='>0', text='共享車種＋行為（D1+D2）的資料有 transfer 效果'),
    dict(id='P3', level='pattern', item='D1+D3', claim='>0', text='共享車種＋路口（D1+D3）的資料有 transfer 效果'),
    dict(id='P4', level='pattern', item='D3', claim='=0', text='只共享路口（D3）的資料沒有 transfer 效果（γ ≈ 0）'),
    dict(id='P5', level='pattern', item='D2', claim='<=0', text='只共享行為（D2）的資料沒有正的 transfer 效果（D3 偏負，疑為混淆）'),
    dict(id='C1', level='cell', item='D1|Truck', claim='>0', text='細項 D1 = Truck 有正的 transfer 效果'),
    dict(id='C2', level='cell', item='D1|Motorcycle', claim='>0', text='細項 D1 = Motorcycle 有正的 transfer 效果'),
    dict(id='C3', level='cell', item='D1|Passenger car', claim='=0', text='細項 D1 = Passenger car 幾乎沒有效果'),
    dict(id='C4', level='cell', item='D3|No junction, straight', claim='<0', text='細項 D3 = No junction, straight 是負的'),
    dict(id='R1', level='rank', item='patterns', claim='rho>0', text='六種共享模式的強弱排序和 D3 一致'),
    dict(id='R2', level='rank', item='cells', claim='rho>0', text='細項的強弱排序和 D3 一致'),
    dict(id='R3', level='rank', item='sources', claim='rho>0', text='source 組合的效果排序和 D3 一致'),
    dict(id='F1', level='factor', item='model_evenness', claim='=0', text='控制共享資料後，整個訓練集的均勻度本身沒有效果'),
    dict(id='F2', level='factor', item='shared_evenness', claim='<0', text='共享資料在 source 之間越均勻反而略差'),
    dict(id='F3', level='factor', item='concentration', claim='=0', text='共享資料集中在單一 source 與否沒有影響'),
    dict(id='M1', level='runs', item='evenness', claim='=0', text='資料量相同時，訓練集均勻度和整體表現無關（D3 的正相關來自涵蓋度）'),
]
EXTRA = [
    dict(id='V1', level='runcorr', item='PC', claim='>0', text='成對覆蓋率（PC）越高的訓練，整體 held-out 表現越好'),
    dict(id='V2', level='runcorr', item='SC', claim='>0', text='單一條件覆蓋率（SC）越高的訓練，整體 held-out 表現越好'),
    dict(id='V3', level='cov', item='cov_D1', claim='>0', text='目標的車種有出現在訓練中（D1 有覆蓋）時，該目標表現較好'),
    dict(id='V4', level='kt', item='sc_t + k_t + total|sc_t', claim='>0', text='目標被覆蓋的單一條件數（0–3）越多越好（控制成對覆蓋）'),
    dict(id='V5', level='kt', item='sc_t + k_t + total|k_t', claim='=0', text='控制單一條件覆蓋後，成對覆蓋數（k）沒有額外效果'),
    dict(id='V6', level='kt', item='k_t + total|k_t', claim='>0', text='只看成對覆蓋數 k（0–3），k 越大目標表現越好'),
    dict(id='V7', level='runcorr', item='held_PC', claim='>0', text='held-out 上的成對覆蓋率（28 個目標的 k／3 平均）越高，整體 held-out 表現越好'),
    dict(id='V8', level='runcorr', item='held_SC', claim='>0', text='held-out 上的單一條件覆蓋率（28 個目標的 sc／3 平均）越高，整體 held-out 表現越好'),
]


def verdict(claim, b, lo, hi):
    if b is None or lo is None or hi is None or not np.isfinite([b, lo, hi]).all():
        return '無法估計'
    sig = lo > 0 or hi < 0
    if claim == '=0':
        return '一致' if not sig else '不一致（' + ('正' if b > 0 else '負') + '且顯著）'
    want = 1 if claim == '>0' else -1
    if claim == '<=0':
        return '一致' if (b <= 0 or not sig) else '不一致（正且顯著）'
    if np.sign(b) == want:
        return '一致' if sig else '方向一致（未顯著）'
    return '不一致' if sig else '方向相反（未顯著）'


def rank_check(a, b):
    k = [i for i in a if i in b and a[i] is not None and b[i] is not None]
    if len(k) < 4:
        return dict(n=len(k), rho=None, p=None, verdict='無法估計')
    r = stats.spearmanr([a[i] for i in k], [b[i] for i in k])
    v = '一致' if r.correlation > 0 and r.pvalue < 0.05 else '方向一致（未顯著）' if r.correlation > 0 else '不一致'
    return dict(n=len(k), rho=float(r.correlation), p=float(r.pvalue), verdict=v)


def main():
    cf = os.path.join(TD, 'd3t_vs_d3_checks.json')
    if not os.path.exists(cf):
        json.dump(dict(written=datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), note='written before any D3T transfer estimate (1 complete pair)',
                       checks=CHECKS), open(cf, 'w'), indent=1, ensure_ascii=False)
    checks = json.load(open(cf))
    ld = lambda s, f: json.load(open(os.path.join(TD, '%s_%s' % (s, f)))) if os.path.exists(os.path.join(TD, '%s_%s' % (s, f))) else dict(ready=False)
    A = {s: dict(tr=ld(s, 'transfer.json'), cells=ld(s, 'cells.json'), rank=ld(s, 'rank.json')) for s in ('phase2a', 'd3t')}
    have = {c['id'] for c in checks['checks']}
    add = [c for c in EXTRA if c['id'] not in have]
    if add:
        if A['d3t']['rank'].get('ready'):
            raise SystemExit('refusing to add checks after D3T estimates exist: %s' % [c['id'] for c in add])
        now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
        checks['checks'] += [dict(c, added=now) for c in add]
        checks.setdefault('additions', []).append(dict(time=now, ids=[c['id'] for c in add], d3t_pairs_complete=A['d3t']['rank'].get('pairs_complete'),
                                                       note='added before any D3T transfer estimate (user 11-20: coverage)'))
        json.dump(checks, open(cf, 'w'), indent=1, ensure_ascii=False)
    out = dict(checks_written=checks['written'], additions=checks.get('additions', []), d3t_ready=bool(A['d3t']['rank'].get('ready')), d3t_runs=len(A['d3t']['rank'].get('runs', [])),
               d3t_pairs_complete=A['d3t']['rank'].get('pairs_complete'))
    if not out['d3t_ready']:
        out['checks'] = [dict(c, d3=None, d3t=None, verdict='等待 D3T（需 ≥ 4 對完整互補訓練）') for c in checks['checks']]
        json.dump(out, open(os.path.join(TD, 'd3t_vs_d3.json'), 'w'), indent=1, ensure_ascii=False)
        print('D3T not ready', out['d3t_runs'], 'runs')
        return

    def pat(s):
        z = A[s]['tr']['all']['macro']['B']
        pats = A[s]['tr']['patterns']
        return {p: (z['beta'][i], z['ci_lo'][i], z['ci_hi'][i]) for i, p in enumerate(pats)}

    def cel(s):
        return {c['pattern'] + '|' + c['value']: (c.get('simple_beta'), c.get('simple_ci_lo'), c.get('simple_ci_hi'), bool(c.get('supported')))
                for c in A[s]['cells']['cells']}

    def src(s):
        return {z['source'] + '#' + z['pattern']: z.get('effect_full_source') for z in A[s]['rank']['sources'] if z.get('supported')}

    def fac(s, k):
        f = A[s]['rank']['factors']
        z = f['concentration']['conc'] if k == 'concentration' else f[k]
        return (z['b'], z['lo'], z['hi'])

    def runs_even(s, k='evenness'):
        o = [m for m in A[s]['rank']['models'] if m['pattern'] == 'all']
        x, y = np.array([m[k] for m in o]), np.array([m['delta'] for m in o])
        if len(o) < 4 or x.std() == 0:
            return (None, None, None)
        r = np.corrcoef(x, y)[0, 1]
        z, se = np.arctanh(r), 1 / np.sqrt(len(o) - 3)
        return (float(r), float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se)))

    P = {s: pat(s) for s in A}
    C = {s: cel(s) for s in A}
    res = []
    for c in checks['checks']:
        if c['level'] == 'pattern':
            d, t = P['phase2a'].get(c['item']), P['d3t'].get(c['item'])
        elif c['level'] == 'cell':
            d, t = C['phase2a'].get(c['item']), C['d3t'].get(c['item'])
            d, t = (d[:3] if d else None), (t[:3] if t else None)
        elif c['level'] == 'factor':
            d, t = fac('phase2a', c['item']), fac('d3t', c['item'])
        elif c['level'] == 'runs':
            d, t = runs_even('phase2a'), runs_even('d3t')
        elif c['level'] == 'runcorr':
            d, t = runs_even('phase2a', c['item']), runs_even('d3t', c['item'])
        elif c['level'] == 'cov':
            g = lambda s: next(((z['b'], z['lo'], z['hi']) for z in A[s]['rank']['factors']['coverage_coef'] if z['item'] == c['item']), None)
            d, t = g('phase2a'), g('d3t')
        elif c['level'] == 'kt':
            mdl, var = c['item'].split('|')
            g = lambda s: (lambda z: (z['b'], z['lo'], z['hi']) if z else None)(A[s]['rank']['factors']['k_t'].get(mdl, {}).get(var))
            d, t = g('phase2a'), g('d3t')
        else:
            if c['item'] == 'patterns':
                a, b = {k: v[0] for k, v in P['phase2a'].items()}, {k: v[0] for k, v in P['d3t'].items()}
            elif c['item'] == 'cells':
                a = {k: v[0] for k, v in C['phase2a'].items() if v[3]}
                b = {k: v[0] for k, v in C['d3t'].items() if v[3]}
            else:
                a, b = src('phase2a'), src('d3t')
            rk = rank_check(a, b)
            res.append(dict(c, d3=None, d3t=rk, verdict=rk['verdict']))
            continue
        res.append(dict(c, d3=list(d) if d else None, d3t=list(t) if t else None, verdict=verdict(c['claim'], *(t if t else (None, None, None)))))
    out['checks'] = res
    out['patterns'] = [dict(pattern=p, d3=list(P['phase2a'][p]), d3t=list(P['d3t'][p])) for p in P['d3t']]
    ks = sorted(set(k for k, v in C['phase2a'].items() if v[3]) | set(k for k, v in C['d3t'].items() if v[3]))
    out['cells'] = [dict(cell=k, d3=list(C['phase2a'][k][:3]) if k in C['phase2a'] else None, d3_supported=k in C['phase2a'] and C['phase2a'][k][3],
                         d3t=list(C['d3t'][k][:3]) if k in C['d3t'] else None, d3t_supported=k in C['d3t'] and C['d3t'][k][3]) for k in ks]
    sa, sb = src('phase2a'), src('d3t')
    out['sources'] = sorted([dict(source=k.split('#')[0], pattern=k.split('#')[1], d3=sa[k], d3t=sb[k]) for k in sa if k in sb], key=lambda z: -z['d3'])
    out['tally'] = pd.Series([r['verdict'] for r in res]).value_counts().to_dict()
    json.dump(out, open(os.path.join(TD, 'd3t_vs_d3.json'), 'w'), indent=1, ensure_ascii=False, default=lambda o: None)
    for r in res:
        print('%-3s %-55s %s' % (r['id'], r['text'][:40], r['verdict']))
    print(out['tally'])


if __name__ == '__main__':
    main()
