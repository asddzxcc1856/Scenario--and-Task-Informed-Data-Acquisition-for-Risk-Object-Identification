"""RSI pilot progress for /iso/rsi (user 11-26 "can you show a page for me").
Per run (R0 per seed, R1..R3 per seed x strategy): state (waiting / selected / training epoch e/E / evaluating / done), compositions, windows,
test macro Risk-IoU over the 52 test compositions (record -> event mean -> composition mean -> macro), share of test risk objects with
Risk-IoU >= 0.5, and the composition picks with their scores.  Metrics are cached per finished run in out/rsi/metrics.json.
    python rsi_status.py   -> out/rsi/status.json"""
import glob
import json
import os
import re
import sys
import time

sys.argv = sys.argv[:1] + ['status']
import rsi_run as R   # noqa: E402

O = R.O
MF = os.path.join(O, 'metrics.json')


def macro(name, cm, ev):
    x = R.rows('rows_detd3_%s_test' % name, ['variant', 'obj_id', 'risk', 'risk_iou'])
    x = x[x.risk == 1].copy()
    x['c'], x['e'] = x.variant.map(cm), x.variant.map(ev)
    r = x.groupby(['c', 'e', 'variant', 'obj_id']).risk_iou.mean().dropna().reset_index()
    pc = r.groupby(['c', 'e']).risk_iou.mean().groupby('c').mean()
    return dict(macro=float(pc.mean()), hit=float((r.risk_iou >= .5).mean()), per_comp={k: float(v) for k, v in pc.items()})


def epoch_of(name):
    f = os.path.join(O, 'logs', 'train_%s.log' % name)
    if not os.path.exists(f):
        return None
    with open(f, 'rb') as fh:
        fh.seek(max(0, os.path.getsize(f) - 20000))
        t = fh.read().decode('utf8', 'ignore')
    m = re.findall(r'Epoch (\d+):\s+(\d+)%', t)
    return [int(m[-1][0]), int(m[-1][1])] if m else [0, 0]


def main():
    rec = R.comp_of()
    one = rec.groupby('variant').c.nunique() == 1
    vm = rec.drop_duplicates('variant').set_index('variant')
    cm, ev = vm.c[one].to_dict(), vm.event.to_dict()
    met = json.load(open(MF)) if os.path.exists(MF) else {}
    log = open(os.path.join(O, 'log.txt')).read().split('---- v2')[-1]
    runs = []
    for s in R.SEEDS:
        chains = [('R0', None, 0)] + [(k, k, r) for k in R.STRATS for r in range(1, R.ROUNDS + 1)]
        for lab, k, r in chains:
            n = R.r0_name(s) if k is None else 'RSI_s%d_%s_R%d' % (s, k, r)
            d = dict(name=n, seed=s, strategy=k or 'R0', round=r, state='waiting')
            df = os.path.join(O, 'data_%s.json' % n)
            sel = os.path.join(O, 'sel', 's%d_%s_R%d.json' % (s, k, r)) if k else None
            if k is None:
                d['compositions'] = R.SP['initial'][str(s)]
            elif os.path.exists(sel):
                j = json.load(open(sel))
                d.update(compositions=j['selected'], added=j['added'], scores={c: j['scores'].get(c) for c in j['added']}, state='selected')
            if os.path.exists(df):
                j = json.load(open(df))
                d.update(risk_windows=j['risk_windows'], ni_windows=j['ni_windows'], epochs=R.epochs(n))
            if ('train start %s ' % n) in log:
                d['state'] = 'training'
                d['started'] = re.search(r'(\S+ \S+) train start %s ' % n, log).group(1)
                d['epoch'] = epoch_of(n)
            if ('train done %s ' % n) in log:
                d['state'] = 'evaluating'
                d['trained'] = re.search(r'(\S+ \S+) train done %s ' % n, log).group(1)
            if ('evaluated %s\n' % n) in log:
                d['state'] = 'done'
                d['evaluated'] = re.search(r'(\S+ \S+) evaluated %s\n' % n, log).group(1)
                if n not in met:
                    met[n] = macro(n, cm, ev)
                    json.dump(met, open(MF, 'w'))
                d.update({k2: v for k2, v in met[n].items() if k2 != 'per_comp'})
            runs.append(d)
    gpus = []
    for g in (0, 1):
        try:
            import subprocess
            u = subprocess.check_output(['nvidia-smi', '-i', str(g), '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits']).decode().split(',')
            gpus.append(dict(gpu=g, mem=int(u[0]), util=int(u[1])))
        except Exception:
            pass
    out = dict(now=time.strftime('%F %T'), strategies=R.STRATS, seeds=R.SEEDS, rounds=R.ROUNDS, steps=R.STEPS, runs=runs, gpus=gpus,
               beta=json.load(open(os.path.join(O, 'beta.json'))), log_tail=log.strip().split('\n')[-12:],
               errors=[l for l in log.split('\n') if 'ERROR' in l],
               v1=dict(R0={'RSI_s%d_R0' % s: v for s, v in zip((0, 1, 2), (.018, .011, .029))}),
               n_test=len(R.SP['test']), n_pool=len(R.SP['pool']))
    json.dump(out, open(os.path.join(O, 'status.json'), 'w'), ensure_ascii=False, indent=1)
    print(sum(r['state'] == 'done' for r in runs), 'done of', len(runs))


if __name__ == '__main__':
    main()
