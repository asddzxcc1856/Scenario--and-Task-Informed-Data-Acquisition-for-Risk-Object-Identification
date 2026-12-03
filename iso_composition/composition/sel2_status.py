"""Status + results of the multi-round (fixed-budget replacement) selection experiment for /iso/selr (user 11-28; sel2_split.py / sel2_run.py).
Main track (user 11-28 "we don't need L0"): round t >= 2 = SEL<t>N_<arm> (no L0 replay); seed 0 also keeps the with-L0 run SEL2_<arm>
(key 'l0') and KEEP.  Per arm and round: state, held-out macro (28 held-out compositions), seen macro (the 22 seen test compositions), scope-test macro, false
alarm, selection diagnostics (compositions used, overlap with the previous round's data, W_t, fail_c).  Round 1 = the /iso/sel runs
(out/sel/metrics.json); round t >= 2 metrics cached in out/sel2/metrics.json; KEEP control SEL2K_<arm> (round-1 data, same continuation).
    python sel2_status.py -> out/sel2/status.json"""
import glob
import json
import os
import re
import subprocess
import time

import pandas as pd

import cc_status as S
import sel_split as SS
from sel2_split import O, run_name

C = S.C
MF = os.path.join(O, 'metrics.json')
ROUNDS = 2


def main():
    SP = C.SP
    HO, SC = SP['held_out'], SP['scope']
    rec = pd.read_parquet(os.path.join(C.R.A.OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].copy()
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    T = rec[['variant', 'obj', 'event', 'c']]
    m1 = json.load(open(os.path.join(SS.O, 'metrics.json')))
    met = json.load(open(MF)) if os.path.exists(MF) else {}
    log = open(os.path.join(O, 'log.txt')).read() if os.path.exists(os.path.join(O, 'log.txt')) else ''
    log1 = open(os.path.join(SS.O, 'log.txt')).read()
    arms = ['%s_%s_s%d' % (m, v, s) for s in (0, 1, 2) for m in SS.METHODS for v in ('base', 'isoK', 'iso')]

    def summ(m):
        pc = m['per_comp']
        seen = [v for c, v in pc.items() if c not in HO]
        return dict(held_out=m['held_out'], seen=sum(seen) / len(seen), scope_test=m['scope_test'], false_alarm=m['false_alarm'],
                    per_comp_ho={c: v for c, v in pc.items() if c in HO}, per_comp_seen={c: v for c, v in pc.items() if c not in HO})

    def state(name, lg, cache):
        d = dict(name=name, state='waiting')
        if re.search(r'vj train start %s GPU' % name, lg):
            d.update(state='training', step=S.vj_step(name), steps=C.VJ_UPDATES)
            tl = os.path.join(O, 'logs', 'train_%s.log' % name)
            if os.path.exists(os.path.join(C.VJ, 'runs', name, 'step%d.pt' % C.VJ_UPDATES)):
                d['state'] = 'trained'                    # finished while its scheduler was restarted: evaluated when the queue reaches it
            elif 'vj train done %s exit' % name not in lg and time.time() - max([os.path.getmtime(x) for x in glob.glob(os.path.join(C.VJ, 'runs', name, '*'))] + [os.path.getmtime(tl) if os.path.exists(tl) else 0]) > 1800:
                d['state'] = 'stopped'                    # killed (scheduler change), re-queued
        if 'vj train done %s exit 0' % name in lg:
            d['state'] = 'evaluating'
        if 'evaluated %s\n' % name in lg:
            if name not in cache and cache is met:
                m = S.metrics('vj', name, T, HO, SC)
                if m is not None:
                    met[name] = m
                    json.dump(met, open(MF, 'w'))
            if name in cache:
                d['state'] = 'done'
                d.update(summ(cache[name]))
        return d

    rows = []
    for a in arms:
        meth, ver, s = a.split('_')
        r = dict(arm=a, method=meth, ver=ver, seed=int(s[1:]), rounds={})
        r['rounds']['1'] = state(run_name(1, a), log1, m1)
        for t in range(2, ROUNDS + 1):          # main track (user 11-28 "we don't need L0, our setting is a pretrained model") = no-L0 SEL<t>N_
            d = state(run_name(t, a).replace('_', 'N_', 1), log, met)
            f = os.path.join(O, 'split_R%dN_%s.json' % (t, a))
            if os.path.exists(f):
                sp = json.load(open(f))
                if d['state'] == 'waiting':
                    d['state'] = 'selected'
                d.update(n_comps=sp['n_comps'], single_cov=sp['single_cov'], pair_cov=sp['pair_cov'], overlap_prev=sp['overlap_prev'],
                         top_share=max(sp['alloc'].values()) / SS.B, alloc={c: n for c, n in sp['alloc'].items() if n > 0},
                         W=sp['W'], fail=sp['fail'])
            r['rounds'][str(t)] = d
        if ver != 'base':                       # user 11-28: round 1 with the failure-weighted quota (sel1w_split.py, SEL1W_<arm>)
            r['w1'] = d = state('SEL1W_' + a, log, met)
            f = os.path.join(SS.HERE, 'out', 'sel1w', 'split_s%d.json' % r['seed'])
            if os.path.exists(f):
                sp = json.load(open(f))['arms'][a]
                if d['state'] == 'waiting':
                    d['state'] = 'selected'
                d.update(n_comps=sp['n_comps'], pair_cov=sp['pair_cov'], moved=sp['moved'], top_share=max(sp['alloc'].values()) / SS.B)
        if r['seed'] == 0:
            r['keep'] = state('SEL2K_' + a, log, met)
            r['l0'] = d = state(run_name(2, a), log, met)          # comparison: round 2 WITH the L0 replay set (the original design)
            f = os.path.join(O, 'split_R2_%s.json' % a)
            if os.path.exists(f):
                sp = json.load(open(f))
                if d['state'] == 'waiting':
                    d['state'] = 'selected'
                d.update(n_comps=sp['n_comps'], pair_cov=sp['pair_cov'], overlap_prev=sp['overlap_prev'], top_share=max(sp['alloc'].values()) / SS.B)
        rows.append(r)
    sp1 = {s: json.load(open(os.path.join(SS.O, 'split_s%d.json' % s))) for s in (0, 1, 2)}
    for r in rows:
        a = sp1[r['seed']]['arms'][r['arm']]
        r['rounds']['1'].update(n_comps=a['n_comps'], single_cov=a['single_cov'], pair_cov=a['pair_cov'], top_share=max(a['alloc'].values()) / SS.B,
                                alloc={c: n for c, n in a['alloc'].items() if n > 0})
    gpus = []
    for g in (0, 1):
        try:
            u = subprocess.check_output(['nvidia-smi', '-i', str(g), '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits']).decode().split(',')
            gpus.append(dict(gpu=g, mem=int(u[0]), util=int(u[1])))
        except Exception:
            pass
    # full training set (19,387 risk + 10,974 NI windows): seed 0 = cc VJ_FULL; seeds 1, 2 trained on s15 (user 11-28), evaluated here
    fs = [summ(json.load(open(os.path.join(C.R.A.OUT, 'cc', 'metrics.json')))['vj:FULL'])]
    for k in ('FULL_s1', 'FULL_s2'):
        if k not in met:
            m = S.metrics('vj', k, T, HO, SC)
            if m is not None:
                met[k] = m
                json.dump(met, open(MF, 'w'))
        if k in met:
            fs.append(summ(met[k]))
    full = {m: sum(x[m] for x in fs) / len(fs) for m in ('held_out', 'seen', 'scope_test', 'false_alarm')}
    full.update(n=len(fs), seeds={m: [x[m] for x in fs] for m in ('held_out', 'seen', 'scope_test', 'false_alarm')}, risk_windows=19387, ni_windows=10974)
    # progress of the side lines (user 11-28 "目前進度 update it"): FULL seeds, Visual-ISO pipeline, scheduler queue
    full_runs = [dict(seed=0, where='s25', state='done')]
    for sd in (1, 2):
        k = 'FULL_s%d' % sd
        st_ = 'done' if k in met else 'evaluating' if os.path.exists(os.path.join(C.VJ, 'runs', 'VJ_' + k, 'step7500.pt')) else 'training'
        full_runs.append(dict(seed=sd, where='s15 RTX 4090', state=st_))
    VO = os.path.join(SS.HERE, 'out', 'selv')
    selv = []
    for sd in (0, 1, 2):
        dd = os.path.join(C.P1, 'rows_cc_vj_SELP_s%d_pool' % sd)
        wf = os.path.join(VO, 'weights_s%d.json' % sd)
        selv.append(dict(seed=sd, dump='done' if os.path.exists(os.path.join(dd, 'done')) else 'running' if os.path.isdir(dd) else 'waiting',
                         weights=os.path.exists(wf), split=os.path.exists(os.path.join(VO, 'split_s%d.json' % sd)),
                         r2=json.load(open(wf)).get('r2_cv') if os.path.exists(wf) else None))
    for r in rows:
        if r['ver'] != 'base':
            r['v1'] = d = state('SEL1V_' + r['arm'], log, met)
            if d['state'] == 'waiting' and os.path.exists(os.path.join(VO, 'split_s%d.json' % r['seed'])):
                d['state'] = 'selected'
    for r in rows:                                          # user 11-29: round 2 + VISUAL weight, from the plain iso round-1 models (SEL2NV_<M>_iso_s0, trained on s15)
        if r['seed'] == 0 and r['ver'] == 'iso':
            r['v2'] = d = state('SEL2NV_' + r['arm'], log, met)
            f = os.path.join(O, 'split_R2NV_%s.json' % r['arm'])
            if os.path.exists(f):
                sp = json.load(open(f))
                if d['state'] == 'waiting':
                    d['state'] = 'selected'
                d.update(n_comps=sp['n_comps'], overlap_prev=sp['overlap_prev'], top_share=max(sp['alloc'].values()) / SS.B,
                         alloc={c: n for c, n in sp['alloc'].items() if n > 0}, W=sp['W'])
            d['where'] = 's15 RTX 4090'
    for r in rows:                                          # user 11-29: round 2 with the EQUAL SCC quota (W = 1, no failure/visual weight), SEL2NE_<M>_iso_s0, trained on s15
        if r['seed'] == 0 and r['ver'] == 'iso' and r['arm'].split('_')[0] != 'HERD':
            r['v3'] = d = state('SEL2NE_' + r['arm'], log, met)
            f = os.path.join(O, 'split_R2NE_%s.json' % r['arm'])
            if os.path.exists(f):
                sp = json.load(open(f))
                if d['state'] == 'waiting':
                    d['state'] = 'selected'
                d.update(n_comps=sp['n_comps'], overlap_prev=sp['overlap_prev'], top_share=max(sp['alloc'].values()) / SS.B,
                         alloc={c: n for c, n in sp['alloc'].items() if n > 0}, W=sp['W'])
            d['where'] = 's15 RTX 4090'
    def cnt(states):
        return {x: states.count(x) for x in set(states)}
    lines = [
        dict(key='w1', name='第 1 輪失敗加權（SEL1W）', n=36, st=cnt([r['w1']['state'] for r in rows if 'w1' in r])),
        dict(key='r2', name='第 2 輪無 L0（主設定，SEL2N）', n=54, st=cnt([r['rounds']['2']['state'] for r in rows])),
        dict(key='keep', name='KEEP 對照（s0）', n=18, st=cnt([r['keep']['state'] for r in rows if 'keep' in r])),
        dict(key='l0', name='有 L0 對照（s0）', n=18, st=cnt([r['l0']['state'] for r in rows if 'l0' in r])),
        dict(key='v1', name='第 1 輪視覺加權（SEL1V）', n=36, st=cnt([r['v1']['state'] for r in rows if 'v1' in r])),
        dict(key='v2', name='第 2 輪視覺加權（SEL2NV，s15）', n=6, st=cnt([r['v2']['state'] for r in rows if 'v2' in r])),
        dict(key='v3', name='第 2 輪等量 SCC（SEL2NE，s15）', n=5, st=cnt([r['v3']['state'] for r in rows if 'v3' in r]))]
    dur, t0 = [], {}
    for l in log.split('\n'):                              # recent training time per run (4 runs share the 2 GPUs) -> ETA on the page
        mm = re.match(r'(\S+ \S+) vj train (start|done) (\S+)', l)
        if mm:
            tt = time.mktime(time.strptime(mm.group(1), '%Y-%m-%d %H:%M:%S'))
            if mm.group(2) == 'start':
                t0[mm.group(3)] = tt
            elif mm.group(3) in t0:
                dur.append((tt - t0[mm.group(3)]) / 3600)
    avg_h = sum(dur[-8:]) / len(dur[-8:]) if dur else 2.0
    out = dict(now=time.strftime('%F %T'), full=full, full_runs=full_runs, selv=selv, lines=lines, avg_hours=avg_h, slots=4, rounds=ROUNDS, B=SS.B, L0=SS.L0N, ni=SP['ni_windows'], methods=SS.METHODS, held_out=HO,
               vj_updates=C.VJ_UPDATES, rows=rows, gpus=gpus, log_tail=log.strip().split('\n')[-12:],
               errors=[l for l in log.split('\n') if 'ERROR' in l])
    json.dump(out, open(os.path.join(O, 'status.json'), 'w'), ensure_ascii=False, indent=1)
    n = sum(r['rounds'][str(t)]['state'] == 'done' for r in rows for t in range(2, ROUNDS + 1))
    print(n, 'round-2+ arms done;', sum(r.get('keep', {}).get('state') == 'done' for r in rows), 'keep done;',
          sum(r.get('l0', {}).get('state') == 'done' for r in rows), 'with-L0 done;', sum(r.get('w1', {}).get('state') == 'done' for r in rows), 'SEL1W done')


if __name__ == '__main__':
    main()
