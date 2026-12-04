"""Continuous health check of training and evaluation (stdout line = event).  Every 5 min it checks:
 - scheduler alive (restarts it, idempotent) while tasks remain;  - new FAILED lines in sched.log;
 - a running training whose tfevents step has not advanced for 15 min (stall) or whose loss is NaN/inf;
 - every newly finished evaluation: scenario count (test 1114 / val 586) and Risk-IoU in a sane range (0.15-0.60), else WARN;
 - progress: tasks done / total, and a line for each newly finished task."""
import glob, json, os, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
O = os.path.join(HERE, 'out', 'newsplit'); SCH = O + '/sched'
VJ = '/media/hcis-s25/data/wang/RiskBench/Brake/vjepa_risk'
PY = '/home/hcis-s25/miniconda3/envs/vjepa/bin/python'
seen_fail, seen_done, last_step = set(), None, {}


def alive():
    return bool(subprocess.run(['pgrep', '-f', '^' + PY + ' ns_sched.py run'], capture_output=True, text=True).stdout.strip())


def status():
    return json.load(open(SCH + '/status.json'))


def train_state():
    from tensorboard.backend.event_processing import event_accumulator as ea
    out = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    for run in sorted(set(re.findall(r'train\.py --config \S+ .*? --id (\S+)', out))):
        fs = sorted(glob.glob('%s/runs/%s/events*' % (VJ, run)))
        if not fs:
            continue
        try:
            a = ea.EventAccumulator(fs[-1], size_guidance={'scalars': 0}); a.Reload()
            s = a.Scalars('train/loss'); st, v = s[-1].step, s[-1].value
        except Exception:
            continue
        if v != v or abs(v) == float('inf'):
            print('WARN %s loss is %s at step %d' % (run, v, st), flush=True)
        p = last_step.get(run)
        if p and p[0] == st and time.time() - p[1] > 900:
            print('WARN %s stalled at step %d for %d min' % (run, st, (time.time() - p[1]) / 60), flush=True); last_step[run] = (st, time.time() - 600)
        elif not p or p[0] != st:
            last_step[run] = (st, time.time())


def eval_sanity(run, split):
    import ns_metrics as M
    m = M.metrics(run, '_val' if split == 'val' else '')
    if m is None:
        return 'WARN eval %s %s has no metrics' % (run, split)
    exp = 586 if split == 'val' else 1114
    bad = m['n_variants'] != exp or not (0.15 <= m['riou'] <= 0.60)
    return '%s eval %s %s: Risk-IoU %.4f on %d scenarios' % ('WARN' if bad else 'ok', run, split, m['riou'], m['n_variants'])


while True:
    try:
        st = status(); T = st['tasks']
        left = [t for t in T if not t['done'] and t.get('fails', 0) < 2]
        if left and not alive():
            subprocess.Popen('NS_SEEDS=0,1,2,3,4 NS_UPDATES=7500 NS_CP14_MAX=6 NS_CP14_PENDING_MAX=3 setsid nohup %s ns_sched.py run >> %s/sched.out 2>&1 < /dev/null &' % (PY, SCH), shell=True, cwd=HERE)
            print('WARN scheduler was not running, restarted it (%d tasks left)' % len(left), flush=True)
        for l in open(SCH + '/sched.log').read().splitlines():
            if 'FAILED' in l and l not in seen_fail:
                seen_fail.add(l); print('WARN ' + l, flush=True)
        done = {t['id'] for t in T if t['done']}
        if seen_done is None:
            seen_done = done
            print('watch started: %d/%d tasks done' % (len(done), len(T)), flush=True)
        for i in sorted(done - seen_done):
            k = i.split(':')
            print('finished ' + i, flush=True)
            if k[0] == 'eval':
                print(eval_sanity(k[1], k[2]), flush=True)
        if done - seen_done:
            print('progress %d/%d tasks done' % (len(done), len(T)), flush=True)
        seen_done = done
        train_state()
        if not left:
            print('all tasks finished', flush=True); break
    except Exception as e:
        print('watch error', repr(e)[:150], flush=True)
    time.sleep(300)
