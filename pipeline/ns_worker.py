"""Worker on s15 (RTX 4090): trains the jobs that s25 submits (jobs/<run>.json), same recipe as vjepa_risk/ns_run.train on s25:
V-JEPA 2.1 ViT-B/16 + LoRA (configs/vitb_lora.yaml), 8 windows per update, <updates> updates, from the pretrained encoder or --init_from a previous round's weights.
job = {"run":..., "names":[scenario names], "updates":7500, "init_from": null | "<run>"(weights in ns/ckpt/<run>.pt), "eval": "test"|"val"}
usage: python3 ns_worker.py <k concurrent>        daemon (s15): restart-safe; stops when ns/STOP exists.
       python3 ns_worker.py --run <run>           one job, then exit (Slurm job on the HPC; NS_W / NS_PY point at the HPC layout)
Output: ns/out/<run>.pt + <run>.done (or <run>.failed)"""
import glob, json, os, shutil, subprocess, sys, threading, time
W = os.environ.get('NS_W', '/media/hcis-s15/ssd24/wang_carla10/fulltrain')      # base dir; same layout on s15 and on the HPC: vjepa_risk/, data/NSPOOL/train, ns/{jobs,out,logs,ckpt}
VJ = W + '/vjepa_risk'
PY = os.environ.get('NS_PY', W + '/env/bin/python')
DATA = os.environ.get('NS_DATA', W + '/data/NSPOOL/train')      # HPC: the per-job copy in /tmp
NSROOT = os.environ.get('NS_ROOT', W + '/data/NS')
JOBS, OUT, LOG, CK = W + '/ns/jobs', W + '/ns/out', W + '/ns/logs', W + '/ns/ckpt'
for d in (JOBS, OUT, LOG, CK):
    os.makedirs(d, exist_ok=True)
ONE = sys.argv[1] == '--run' if len(sys.argv) > 1 else False
K = 1 if ONE else (int(sys.argv[1]) if len(sys.argv) > 1 else 1)
busy, lock = set(), threading.Lock()


def log(*a):
    with open(LOG + '/worker.log', 'a') as f:
        f.write(time.strftime('%F %T ') + ' '.join(str(x) for x in a) + '\n')


def materialize(run, names):
    root = '%s/%s/train' % (NSROOT, run)
    os.makedirs(root, exist_ok=True)
    for n in names:
        p = '%s/%s' % (root, n)
        if not os.path.lexists(p):
            os.symlink('%s/%s' % (DATA, n), p)
    return root


def train(job):
    run, U = job['run'], int(job['updates'])
    ck = '%s/runs/%s/step%d.pt' % (VJ, run, U)
    try:
        if not os.path.exists(ck):
            root = materialize(run, job['names'])
            cmd = [PY, 'train.py', '--config', 'configs/vitb_lora.yaml', '--train_root', root + '/', '--id', run, '--set',
                   'per_gpu_batch_size=8', 'grad_accum=1', 'updates=%d' % U, 'num_workers=5', 'seed=%d' % job.get('seed', 0)]
            if job.get('init_from'):
                cmd += ['--init_from', '%s/%s.pt' % (CK, job['init_from'])]
            env = dict(os.environ, OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')
            if 'SLURM_JOB_ID' not in os.environ:                # on Slurm the GPU is the one allocated to the job (Slurm sets CUDA_VISIBLE_DEVICES): never pin an index there
                env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='0')
            open('%s/%s.started' % (LOG, run), 'w').write(time.strftime('%F %T'))
            log('start', run, U, job.get('init_from'))
            for attempt in range(3):                        # cp14 shows intermittent failures in the first steps (NaN / CUDA assert, ~15-60% of the jobs, not tied to a GPU): retry early failures in place
                t_try = time.time()
                with open('%s/%s.log' % (LOG, run), 'a') as fh:
                    rc = subprocess.call(cmd, cwd=VJ, env=env, stdout=fh, stderr=subprocess.STDOUT)
                if rc == 0 or attempt == 2 or time.time() - t_try > 400:
                    break
                log('attempt', attempt + 1, 'of', run, 'failed early (exit %s), retrying' % rc)
                shutil.rmtree('%s/runs/%s' % (VJ, run), ignore_errors=True)
            if rc:
                open('%s/%s.failed' % (OUT, run), 'w').write(str(rc)); log('FAILED', run, rc); return
        shutil.copyfile(ck, '%s/%s.pt' % (OUT, run))
        json.dump(dict(run=run, updates=U, eval=job.get('eval', 'test')), open('%s/%s.done' % (OUT, run), 'w'))
        log('done', run)
    finally:
        with lock:
            busy.discard(run)


if ONE:
    _job = json.load(open('%s/%s.json' % (JOBS, sys.argv[2])))
    busy.add(_job['run'])
    train(_job)
    sys.exit(0 if os.path.exists('%s/%s.done' % (OUT, _job['run'])) else 1)

while not os.path.exists(W + '/ns/STOP'):
    for f in sorted(glob.glob(JOBS + '/*.json'), key=os.path.getmtime):
        job = json.load(open(f)); run = job['run']
        if os.path.exists('%s/%s.done' % (OUT, run)) or os.path.exists('%s/%s.failed' % (OUT, run)):
            continue
        with lock:
            if run in busy or len(busy) >= K:
                continue
            if job.get('init_from') and not os.path.exists('%s/%s.pt' % (CK, job['init_from'])):
                continue                      # waits until s25 has copied the previous round's weights
            busy.add(run)
        threading.Thread(target=train, args=(job,), daemon=True).start()
    time.sleep(20)
log('stopped')
