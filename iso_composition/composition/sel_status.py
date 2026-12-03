"""ISO-aware selection experiment status + results for /iso/sel (user 11-27 "new experiment page"; design out/sel/SEL_EXPERIMENT.md).
Per run SEL_<METHOD>_<base|iso>_s<seed>: state, progress and the coverage experiment's metrics (cc_status.metrics: held-out macro over
the 28 held-out compositions, scope-test macro, false alarm, per composition).  Selection diagnostics come from out/sel/split_s<seed>.json;
reference arms (SC / PC / RC / C64 / RW / FULL, V-JEPA, B = 1,600) from out/cc/metrics.json.
Finished runs are cached in out/sel/metrics.json.     python sel_status.py -> out/sel/status.json"""
import json
import os
import re
import subprocess
import time

import pandas as pd

import cc_status as S
import sel_split as SS

C = S.C
O = SS.O
MF = os.path.join(O, 'metrics.json')


def main():
    SP = C.SP
    HO, SC = SP['held_out'], SP['scope']
    rec = pd.read_parquet(os.path.join(C.R.A.OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].copy()
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    T = rec[['variant', 'obj', 'event', 'c']]
    met = json.load(open(MF)) if os.path.exists(MF) else {}
    log = open(os.path.join(O, 'log.txt')).read() if os.path.exists(os.path.join(O, 'log.txt')) else ''
    arms, splits = {}, {}
    for s in (0, 1, 2):
        f = os.path.join(O, 'split_s%d.json' % s)
        if os.path.exists(f):
            sp = json.load(open(f))
            splits[s] = sp
            for k, a in sp['arms'].items():
                arms[k] = dict(method=a['method'], iso=a['iso'], ver=k.split('_')[1], seed=a['seed'], n_comps=a['n_comps'], risk_windows=a['risk_windows'],
                               single_cov=a['single_cov'], pair_cov=a['pair_cov'], top_share=max(a['alloc'].values()) / sp['B'],
                               alloc={c: n for c, n in a['alloc'].items() if n > 0})
    runs = []
    for s in (0, 1, 2):
        lf = os.path.join(O, 'l0_s%d.json' % s)
        name = 'SELP_s%d' % s
        d = dict(name=name, key=name, proxy=True, seed=s, state='waiting')
        if 'vj train start %s ' % name in log:
            d.update(state='training', step=S.vj_step(name), steps=2000)
        if 'vj train done %s exit 0' % name in log:
            d['state'] = 'done' if os.path.exists(os.path.join(O, 'proxy_s%d.parquet' % s)) else 'scoring'
        if os.path.exists(lf):
            d['l0_segments'] = len(json.load(open(lf))['l0'])
        runs.append(d)
    VO = {'base': 0, 'isoK': 1, 'iso': 2}
    for k in sorted(arms, key=lambda k: (arms[k]['seed'], SS.METHODS.index(arms[k]['method']), VO[arms[k]['ver']])):
        a, name = arms[k], 'SEL_' + k
        d = dict(name=name, key=k, method=a['method'], iso=a['iso'], ver=a['ver'], seed=a['seed'], state='waiting')
        if re.search(r'vj train start %s GPU' % name, log):
            d.update(state='training', step=S.vj_step(name), steps=C.VJ_UPDATES,
                     started=re.findall(r'(\S+ \S+) vj train start %s GPU' % name, log)[-1])
        if 'vj train done %s exit 0' % name in log:
            d['state'] = 'evaluating'
        if 'evaluated %s\n' % name in log:
            if name not in met:
                m = S.metrics('vj', name, T, HO, SC)
                if m is not None:
                    met[name] = m
                    json.dump(met, open(MF, 'w'))
            if name in met:
                d['state'] = 'done'
                d.update({x: v for x, v in met[name].items() if x != 'per_comp'})
                d['per_comp_ho'] = {c: v for c, v in met[name]['per_comp'].items() if c in HO}
        runs.append(d)
    cm = json.load(open(os.path.join(C.R.A.OUT, 'cc', 'metrics.json')))
    refs = {}
    for mk, m in cm.items():
        if not mk.startswith('vj:'):
            continue
        k = mk[3:]
        g = 'FULL' if k == 'FULL' else k.rsplit('_s', 1)[0]
        refs.setdefault(g, []).append(dict(key=k, held_out=m['held_out'], scope_test=m['scope_test'], false_alarm=m['false_alarm'],
                                           per_comp_ho={c: v for c, v in m['per_comp'].items() if c in HO}))
    f2 = os.path.join(SS.HERE, 'out', 'sel2', 'metrics.json')         # FULL seeds 1, 2 (trained on s15, user 11-28; cached by sel2_status)
    for k, m in (json.load(open(f2)).items() if os.path.exists(f2) else []):
        if k.startswith('FULL_s'):
            refs.setdefault('FULL', []).append(dict(key=k, held_out=m['held_out'], scope_test=m['scope_test'], false_alarm=m['false_alarm'],
                                                    per_comp_ho={c: v for c, v in m['per_comp'].items() if c in HO}))
    gpus = []
    for g in (0, 1):
        try:
            u = subprocess.check_output(['nvidia-smi', '-i', str(g), '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits']).decode().split(',')
            gpus.append(dict(gpu=g, mem=int(u[0]), util=int(u[1])))
        except Exception:
            pass
    out = dict(now=time.strftime('%F %T'), B=SS.B, L0=SS.L0N, seg=SS.SEG, ni=SP['ni_windows'], pool_windows=SP['pool_windows'], methods=SS.METHODS,
               held_out=HO, n_scope=len(SC), vj_updates=C.VJ_UPDATES, quota={s: sp['quota'] for s, sp in splits.items()},
               runs=runs, arms=arms, refs=refs, gpus=gpus, log_tail=log.strip().split('\n')[-12:], errors=[l for l in log.split('\n') if 'ERROR' in l])
    json.dump(out, open(os.path.join(O, 'status.json'), 'w'), ensure_ascii=False, indent=1)
    print(sum(r['state'] == 'done' for r in runs if not r.get('proxy')), 'done of', len(arms))


if __name__ == '__main__':
    main()
