"""Share training with s15 (RTX 4090, lab workstation).  s25 decides what to run; s15 trains; s25 pulls the weights and evaluates (as selv_s15_pull.py did).
    python ns_s15.py submit <run> <names.json> <updates> [--init <run>] [--eval val|test]
    python ns_s15.py loop            every 60 s: pull finished weights, evaluate them on a local GPU, write s15/status.json (read by ns_monitor.py)
Data on s15: fulltrain/data/NSPOOL/train (all 4,314 labelled training scenarios, rgb_front + boxes + labels only).  Worker: s15/ns_worker.py (fulltrain/ns/).
Shared-machine rules: nothing on s15 is killed or deleted by this script; the worker stops only when fulltrain/ns/STOP exists."""
import json, os, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ns_run as N

H = 'hcis-s15@140.113.240.54'
W = '/media/hcis-s15/ssd24/wang_carla10/fulltrain'
LOC = os.path.join(N.O, 's15')
os.makedirs(LOC + '/jobs', exist_ok=True)
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', H]


def sh(cmd, timeout=60):
    return subprocess.run(SSH + [cmd], capture_output=True, text=True, timeout=timeout).stdout


def scp(src, dst):
    subprocess.run(['scp', '-q', '-o', 'BatchMode=yes', src, dst], check=True, timeout=600)


def last_ckpt(run):
    import glob, re
    fs = glob.glob(os.path.join(N.VJ, 'runs', run, 'step*.pt'))
    return max(fs, key=lambda f: int(re.search(r'step(\d+)\.pt', f).group(1)))


def submit(run, names, updates, init_run=None, ev='test', seed=0):
    job = dict(run=run, names=names, updates=int(updates), init_from=init_run, eval=ev, seed=seed)
    f = '%s/jobs/%s.json' % (LOC, run)
    json.dump(job, open(f, 'w'))
    if init_run and 'ok' not in sh('test -f %s/ns/ckpt/%s.pt && echo ok' % (W, init_run)):
        scp(last_ckpt(init_run), '%s:%s/ns/ckpt/%s.pt' % (H, W, init_run))
    scp(f, '%s:%s/ns/jobs/%s.json' % (H, W, run))
    print('submitted', run, len(names), 'scenarios', updates, 'updates', 'init ' + init_run if init_run else 'from pretrained')


_eval_lock = {}


def evaluate_async(run, ev, gpu):
    def go():
        with _eval_lock.setdefault(gpu, threading.Lock()):
            if ev == 'val':
                N.evaluate(run, gpu, test=N.NS + '/VAL/val/', testni=N.NS + '/VALNI/val/', suffix='_val')
            else:
                N.evaluate(run, gpu)
    threading.Thread(target=go, daemon=True).start()


def pull_once(state):
    for f in sh('ls %s/ns/out/*.done 2>/dev/null' % W).split():
        run = os.path.basename(f)[:-5]
        if run in state['pulled']:
            continue
        job = json.load(open('%s/jobs/%s.json' % (LOC, run)))
        d = os.path.join(N.VJ, 'runs', run)
        os.makedirs(d, exist_ok=True)
        ck = '%s/step%d.pt' % (d, job['updates'])
        if not os.path.exists(ck):
            scp('%s:%s/ns/out/%s.pt' % (H, W, run), ck + '.part')
            os.replace(ck + '.part', ck)
        json.dump(dict(cfg=dict(updates=job['updates'], host='s15')), open(d + '/run.json', 'w'))
        json.dump(sorted(job['names']), open(os.path.join(N.O, 'data_%s.json' % run), 'w'))
        N.log('pulled from s15', run, job['updates'], 'updates')
        state['pulled'].add(run)
        if job.get('eval'):                 # jobs submitted by ns_sched.py have eval=None (the scheduler evaluates them itself)
            evaluate_async(run, job['eval'], state['gpu'] % 2)
            state['gpu'] += 1


STATUS_PY = r'''
import glob, json, os
W="%s"; out=[]
for f in sorted(glob.glob(W+"/ns/jobs/*.json")):
    j=json.load(open(f)); r=j["run"]; o=dict(run=r, host="s15", target=j["updates"], scen=len(j["names"]))
    o["state"]="done" if os.path.exists(W+"/ns/out/%%s.done"%%r) else "failed" if os.path.exists(W+"/ns/out/%%s.failed"%%r) else "running" if os.path.exists(W+"/ns/logs/%%s.started"%%r) else "queued"
    if o["state"]=="running":
        try:
            from tensorboard.backend.event_processing import event_accumulator as ea
            fs=sorted(glob.glob(W+"/vjepa_risk/runs/"+r+"/events*"))
            a=ea.EventAccumulator(fs[-1], size_guidance={"scalars":0}); a.Reload(); s=a.Scalars("train/loss"); o["step"]=s[-1].step; o["loss_avg5"]=sum(x.value for x in s[-5:])/len(s[-5:])
            o["ups"]=a.Scalars("perf/updates_per_s")[-1].value
        except Exception: pass
    out.append(o)
print(json.dumps(out))
''' % W


def status():
    try:
        s = json.loads(sh("%s/env/bin/python - <<'EOF'\n%s\nEOF" % (W, STATUS_PY), 90))
    except Exception as e:
        s = [dict(error=str(e)[:200])]
    json.dump(dict(time=time.strftime('%F %T'), jobs=s), open(LOC + '/status.json', 'w'))


def loop():
    state = dict(pulled=set(), gpu=0)
    while True:
        try:
            pull_once(state)
            status()
        except Exception as e:
            N.log('s15 loop error', str(e)[:200])
        time.sleep(60)


if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'submit':
        init = a[a.index('--init') + 1] if '--init' in a else None
        ev = a[a.index('--eval') + 1] if '--eval' in a else 'test'
        submit(a[2], json.load(open(a[3])), int(a[4]), init, ev)
    elif a[1] == 'loop':
        loop()
