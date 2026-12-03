"""Coverage experiment status + results for /iso/cc (user 11-26 "show the page for this experiment").
Per run (model vj | det, arm): state, progress, and on the fixed D3 test root (the D3 rule: object Risk-IoU -> event mean ->
composition mean -> macro): held-out macro over the 28 held-out compositions (primary), scope-test macro over the 64 training
compositions' test clips, false alarm = share of non-interactive test clips with any predicted risk (BPT_testni).
Finished runs are cached in out/cc/metrics.json.     python cc_status.py -> out/cc/status.json"""
import glob
import json
import os
import re
import sys
import time

import pandas as pd

if len(sys.argv) > 1 and sys.argv[1] != '1600':
    os.environ['CC_B'] = sys.argv[1]          # python cc_status.py 3200 -> out/cc_b3200/status.json
sys.argv = sys.argv[:1] + ['status']
import cc_run as C   # noqa: E402

O = C.O
MF = os.path.join(O, 'metrics.json')


def rows(out, cols):
    d = os.path.join(C.P1, out)
    if not os.path.exists(os.path.join(d, 'done')):
        return None
    return pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(os.path.join(d, 'chunk_*.parquet')))])


def metrics(model, key, T, HO, SC):
    x = rows('rows_cc_%s_%s_test' % (model, key), ['variant', 'obj_id', 'risk', 'risk_iou'])
    y = rows('rows_cc_%sni_%s_test' % (model, key), ['variant', 'pred_vol'])
    if x is None or y is None:
        return None
    s = x[x.risk == 1].groupby(['variant', 'obj_id']).risk_iou.mean().reset_index().rename(columns={'obj_id': 'obj', 'risk_iou': 'riou'})
    t = T.merge(s, on=['variant', 'obj'], how='left').dropna(subset=['riou'])
    pc = t.groupby(['c', 'event']).riou.mean().groupby('c').mean()
    return dict(held_out=float(pc[pc.index.isin(HO)].mean()), scope_test=float(pc[pc.index.isin(SC)].mean()),
                n_held_out=int(pc.index.isin(HO).sum()), false_alarm=float((y.pred_vol > 0).groupby(y.variant).any().mean()),
                per_comp={k: float(v) for k, v in pc.items()})


def vj_step(run):
    fs = glob.glob(os.path.join(C.VJ, 'runs', run, 'events.out.tfevents*'))
    if not fs:
        return 0
    try:
        from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
        st = 0
        for e in EventFileLoader(max(fs, key=os.path.getmtime)).Load():
            st = max(st, e.step)
        return st
    except Exception:
        return 0


def det_epoch(name):
    f = os.path.join(O, 'logs', 'train_%s.log' % name)
    if not os.path.exists(f):
        return None
    with open(f, 'rb') as fh:
        fh.seek(max(0, os.path.getsize(f) - 20000))
        t = fh.read().decode('utf8', 'ignore')
    m = re.findall(r'Epoch (\d+):\s+(\d+)%', t)
    return [int(m[-1][0]), int(m[-1][1])] if m else [0, 0]


def main():
    SP = C.SP
    HO, SC = SP['held_out'], SP['scope']
    rec = pd.read_parquet(os.path.join(C.R.A.OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].copy()
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    T = rec[['variant', 'obj', 'event', 'c']]
    met = json.load(open(MF)) if os.path.exists(MF) else {}
    log = open(os.path.join(O, 'log.txt')).read() if os.path.exists(os.path.join(O, 'log.txt')) else ''
    log = '---- v2 scheduler' + log.split('---- v2 scheduler')[-1] if '---- v2 scheduler' in log else log   # runs restarted 21:06 (single-GPU V-JEPA, DET stopped)
    runs = []
    for model in ('vj', 'det'):
        for key in C.ORDER:
            a = SP['arms'][key]
            name = ('VJ_' if model == 'vj' else 'CC_') + key
            d = dict(model=model, key=key, name=name, arm=a['arm'], method=a['method'], N=a['N'], seed=a['seed'], state='waiting')
            if model == 'vj':
                if re.search(r'vj train start %s( GPU \d+)?\n' % name, log):
                    d.update(state='training', step=vj_step(name), steps=C.VJ_UPDATES,
                             started=re.findall(r'(\S+ \S+) vj train start %s( GPU \d+)?\n' % name, log)[-1][0])
                if re.search(r'vj train done %s exit 0' % name, log):
                    d['state'] = 'evaluating'
            else:
                if ('train start %s ' % name) in log:
                    d.update(state='training', epoch=det_epoch(name), epochs=C.R.epochs(name),
                             started=re.search(r'(\S+ \S+) train start %s ' % name, log).group(1))
                if ('train done %s exit 0' % name) in log:
                    d['state'] = 'evaluating'
            if ('evaluated %s\n' % name) in log:
                mk = model + ':' + key
                if mk not in met:
                    m = metrics(model, key, T, HO, SC)
                    if m is not None:
                        met[mk] = m
                        json.dump(met, open(MF, 'w'))
                if mk in met:
                    d['state'] = 'done'
                    d.update({k: v for k, v in met[mk].items() if k != 'per_comp'})
            runs.append(d)
    arms = lambda: {k: dict(arm=a['arm'], method=a['method'], N=a['N'], seed=a['seed'], n_comps=a['n_comps'], risk_windows=a['risk_windows'],
                    single_cov=a['single_cov'], pair_cov=a['pair_cov'], held_out_values_seen=a['held_out_values_seen'],
                    compositions=[c for c in a['compositions'] if a['alloc'].get(c, 0) > 0], alloc={c: n for c, n in a['alloc'].items() if n > 0})
            for k, a in SP['arms'].items()}
    if C.CC_B != 1600:          # FULL does not depend on B: show the B = 1,600 experiment's FULL run as the reference
        S0 = json.load(open(os.path.join(C.R.A.OUT, 'cc', 'split.json')))
        m0 = json.load(open(os.path.join(C.R.A.OUT, 'cc', 'metrics.json'))) if os.path.exists(os.path.join(C.R.A.OUT, 'cc', 'metrics.json')) else {}
        a = S0['arms']['FULL']
        SP['arms']['FULL'] = dict(a, single_cov=a['single_cov'], n_comps=a['n_comps'])
        for model in ('vj', 'det'):
            d = dict(model=model, key='FULL', name=('VJ_' if model == 'vj' else 'CC_') + 'FULL', arm='FULL', method='FULL', N=64, seed=None,
                     state='done' if model + ':FULL' in m0 else 'waiting', from_b1600=True)
            d.update({k: v for k, v in m0.get(model + ':FULL', {}).items() if k != 'per_comp'})
            runs.insert(0 if model == 'vj' else len(runs), d)
    gpus = []
    import subprocess
    for g in (0, 1):
        try:
            u = subprocess.check_output(['nvidia-smi', '-i', str(g), '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits']).decode().split(',')
            gpus.append(dict(gpu=g, mem=int(u[0]), util=int(u[1])))
        except Exception:
            pass
    out = dict(now=time.strftime('%F %T'), B=SP['B'], ni=SP['ni_windows'], pool_windows=SP['pool_windows'], n_held_out=len(HO), n_scope=len(SC),
               order=(['FULL'] if C.CC_B != 1600 else []) + C.ORDER, runs=runs, arms=arms(), gpus=gpus, held_out=HO, vj_updates=C.VJ_UPDATES, vj_bs=C.VJ_BS,
               log_tail=log.strip().split('\n')[-10:], errors=[l for l in log.split('\n') if 'ERROR' in l])
    json.dump(out, open(os.path.join(O, 'status.json'), 'w'), ensure_ascii=False, indent=1)
    print(sum(r['state'] == 'done' for r in runs), 'done of', len(runs))


if __name__ == '__main__':
    main()
