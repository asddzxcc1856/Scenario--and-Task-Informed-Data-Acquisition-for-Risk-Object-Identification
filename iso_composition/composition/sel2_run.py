"""Runner for round t >= 2 of the ISO-aware data-selection experiment (sel2_split.py; user 11-28 fixed-budget replacement rounds).
Per arm (same 54 arms as round 1: RAND/UNC/LOSS/GRAD/KCG/HERD x base/iso/isoK x seeds 0-2), as soon as its round t-1 model exists:
  1. score the risk pool with that model (sel_score.py --mode proxy --save_feat; every arm, RAND too: its fail_c / W_t are kept)
  2. sel2_split.py t <arm>                -> D_t (L0 replay + 1,200 re-selected windows; B = 1,600 + 2,926 NI, as round 1)
  3. train SEL<t>_<arm>: --init_from the round t-1 last checkpoint (weights only, fresh optimizer / warm-up), 7,500 updates x 8 windows
  4. evaluate on the same fixed D3 test root (rows_cc_vj_SEL<t>_<arm>_test / rows_cc_vjni_..._test)
Control (t = 2, seed 0 only, queued after all round-t arms): KEEP = SEL2K_<arm>: the same continuation (init_from round 1, 7,500
updates) on the arm's UNCHANGED round 1 data -> separates "re-selecting the data" from "training 7,500 more updates".
Ablation (user 11-28): nol0 = SEL<t>N_<arm>, seed 0 only: the same round-t selection without the L0 replay set (sel2_split.py nol0), same
init / updates / test -> round t - nol0 = the replay effect.     python sel2_run.py <t> <k> nol0   runs only these 18
    python sel2_run.py 2 <k> w1v2   (current, user 11-28) first the 36 SEL1W_<M>_<iso|isoK>_s<seed> runs (round 1 with a
                                    failure-weighted quota, sel1w_split.py; round-1 recipe from the pretrained model), then the v2 list
    python sel2_run.py <t> <k> v2   ( user 11-28 "we don't need L0, our setting is a pretrained model") main track = the no-L0
                                    selection SEL<t>N_<arm> for all 54 arms, then KEEP (seed 0), then the with-L0 runs of seed 0 (comparison)
    python sel2_run.py <t> <k>      k runs per GPU; GPUs = SEL2_GPUS (default "0,1"); a GPU listed in SEL2_WAIT_PID=<gpu>:<pid> joins
                                    only after that process exits (round 1 scheduler still on GPU 1)"""
import glob
import json
import os
import queue
import subprocess
import sys
import threading
import time

import sel_run as SR
import sel_split as SS
from div_subsets import R as ROOT
from sel2_split import O, run_name

C, R = SR.C, SR.R
SR.O = O                            # materialize / dump / logs of this runner live in out/sel2
R.O = O
os.makedirs(os.path.join(O, 'logs'), exist_ok=True)
POOLR = os.path.join(ROOT, 'SEL_POOL_RISK', 'train') + '/'
GPUS = [int(g) for g in os.environ.get('SEL2_GPUS', '0,1').split(',')]
WAIT = dict(tuple(int(x) for x in w.split(':')) for w in os.environ.get('SEL2_WAIT_PID', '').split(',') if w)
LOCK = threading.Lock()
SCORING = {}


def pool_root():
    """risk windows only (the selection never picks non-interactive windows): symlinks to the CC_FULL train clips of the 64 compositions"""
    if os.path.exists(os.path.join(POOLR, '..', 'pool.done')):
        return
    os.makedirs(POOLR, exist_ok=True)
    for v in SS.segments().variant.unique():
        p = os.path.join(POOLR, v)
        if not os.path.lexists(p):
            os.symlink(os.path.realpath(os.path.join(SR.POOL, v)), p)
    open(os.path.join(POOLR, '..', 'pool.done'), 'w').close()


def ckpt(run):
    return os.path.join(C.VJ, 'runs', run, 'step%d.pt' % C.VJ_UPDATES)


def score(prev, gpu):
    out = os.path.join(O, 'score_%s' % prev)
    with LOCK:
        ev = SCORING.get(prev)
        mine = ev is None
        if mine:
            ev = SCORING[prev] = threading.Event()
    if not mine:
        ev.wait()
        return
    try:
        if not os.path.exists(out + '.parquet'):
            with open(os.path.join(O, 'logs', 'score_%s.log' % prev), 'a') as fh:
                rc = subprocess.call([C.VPY, 'sel_score.py', '--root', POOLR, '--mode', 'proxy', '--save_feat', '--ckpt', ckpt(prev), '--out', out],
                                     cwd=C.VJ, env=SR.env(gpu), stdout=fh, stderr=subprocess.STDOUT)
            if rc:
                raise RuntimeError('scoring failed: ' + prev)
            R.log('scored', prev)
    finally:
        ev.set()


def train(run, root, init, gpu):
    if os.path.exists(ckpt(run)):
        return
    R.log('vj train start', run, 'GPU', gpu, 'init', os.path.basename(os.path.dirname(init)))
    with open(os.path.join(O, 'logs', 'train_%s.log' % run), 'a') as fh:
        rc = subprocess.call([C.VPY, 'train.py', '--config', 'configs/vitb_lora.yaml', '--train_root', root + '/', '--id', run, '--init_from', init,
                              '--set', 'per_gpu_batch_size=8', 'grad_accum=1', 'updates=%d' % C.VJ_UPDATES, 'num_workers=5'],
                             cwd=C.VJ, env=SR.env(gpu), stdout=fh, stderr=subprocess.STDOUT)
    R.log('vj train done', run, 'exit', rc)
    if rc:
        raise RuntimeError('training failed: ' + run)


def jobs(t, which='main'):
    arms = ['%s_%s_s%d' % (m, v, s) for s in SR.SEEDS for m in SS.METHODS for v in ('base', 'iso', 'isoK')]
    if which == 'w1v1v2':               # user 11-28 "ok": + round 1 with the VISUAL-analysis weight (SEL1V) right after SEL1W
        v1 = [('v1', '%s_%s_s%d' % (m, v, s)) for s in SR.SEEDS for m in SS.METHODS for v in ('iso', 'isoK')]
        return jobs(t, 'w1v2')[:36] + v1 + jobs(t, 'v2')
    if which == 'w1v2':                 # user 11-28: round 1 with a failure-weighted quota (sel1w_split.py) FIRST, then the v2 list
        w1 = [('w1', '%s_%s_s%d' % (m, v, s)) for s in SR.SEEDS for m in SS.METHODS for v in ('iso', 'isoK')]
        return w1 + jobs(t, 'v2')
    if which == 'v2':                   # user 11-28 "we don't need L0, our setting is a pretrained model": main track = no L0 (all 54 arms),
        return ([('nol0', a) for a in arms] + [('keep', a) for a in arms if a.endswith('_s0')] +     # then KEEP, then the with-L0
                [('sel', a) for a in arms if a.endswith('_s0')])                                     # comparison (seed 0 only)
    if which == 'nol0':
        return [('nol0', a) for a in arms if a.endswith('_s0')]
    out = [('sel', a) for a in arms]
    if t == 2:
        out += [('keep', a) for a in arms if a.endswith('_s0')]
    return out


def busy_elsewhere(run):
    """a run still training under a previous (restarted) scheduler: its train log is fresh and it has no final checkpoint"""
    fs = glob.glob(os.path.join(C.VJ, 'runs', run, '*'))         # tensorboard events / last.pt are written while training
    return not os.path.exists(ckpt(run)) and bool(fs) and time.time() - max(os.path.getmtime(x) for x in fs) < 900


def ready(t, kind, arm):
    if kind == 'w1':
        return not busy_elsewhere('SEL1W_' + arm)
    if kind == 'v1':
        return (os.path.exists(os.path.join(SS.HERE, 'out', 'selv', 'split_s%s.json' % arm.rsplit('_s', 1)[1]))
                and not busy_elsewhere('SEL1V_' + arm))
    if not os.path.exists(ckpt(run_name(t - 1, arm))):
        return False
    if kind in ('sel', 'nol0') and arm.split('_')[1] == 'isoK':
        m, _, s = arm.split('_')
        return os.path.exists(os.path.join(O, 'split_R%d%s_%s_base_%s.json' % (t, 'N' if kind == 'nol0' else '', m, s)))
    return True


def do(t, kind, arm, gpu):
    prev = run_name(t - 1, arm)
    if kind in ('w1', 'v1'):            # SEL1W_ / SEL1V_<arm>: round-1 recipe (pretrained init, 7,500 updates) on the failure- / visual-weighted split
        run = ('SEL1W_' if kind == 'w1' else 'SEL1V_') + arm
        sp = json.load(open(os.path.join(SS.HERE, 'out', 'sel1w' if kind == 'w1' else 'selv', 'split_s%s.json' % arm.rsplit('_s', 1)[1])))['arms'][arm]
        SR.materialize(run, sp['clips'], C.SP['ni_windows'])
        SR.vj_train(run, os.path.join(ROOT, run, 'train'), C.VJ_UPDATES, gpu)
        SR.dump(run, gpu)
        return
    if kind == 'keep':
        run = 'SEL2K_' + arm
        train(run, os.path.join(ROOT, prev, 'train'), ckpt(prev), gpu)
    else:
        n = 'N' if kind == 'nol0' else ''
        run = (run_name(t, arm).replace('_', 'N_', 1)) if n else run_name(t, arm)
        sp = os.path.join(O, 'split_R%d%s_%s.json' % (t, n, arm))
        lg = os.path.join(O, 'logs', 'select_R%d%s_%s.log' % (t, n, arm))
        if not os.path.exists(sp):
            score(prev, gpu)
            with open(lg, 'w') as fh:
                subprocess.check_call([SR.CPY, 'sel2_split.py', str(t), arm] + (['nol0'] if n else []), cwd=SS.HERE, stdout=fh, stderr=subprocess.STDOUT)
            R.log('selected', run, open(lg).read().strip().splitlines()[-1])
        SR.materialize(run, json.load(open(sp))['clips'], C.SP['ni_windows'])
        train(run, os.path.join(ROOT, run, 'train'), ckpt(prev), gpu)
    SR.dump(run, gpu)


def main(t, k, which='main'):
    pool_root()
    R.log('---- round %d %s: %d runs per GPU on %s, wait %s' % (t, which, k, GPUS, WAIT))
    todo, busy = jobs(t, which), set()

    def worker(g):
        p = WAIT.get(g)
        while p and os.path.exists('/proc/%d' % p):
            time.sleep(60)
        while True:
            with LOCK:
                left = [j for j in todo if j not in busy]
                if not left:
                    return
                j = next((j for j in left if ready(t, *j)), None)
                if j:
                    busy.add(j)
            if j is None:
                time.sleep(60)
                continue
            try:
                do(t, j[0], j[1], g)
            except Exception as e:
                R.log('ERROR', j, repr(e))
            with LOCK:
                todo.remove(j)
    ts = [threading.Thread(target=worker, args=(g,)) for g in GPUS for _ in range(k)]
    for th in ts:
        th.start()
        time.sleep(30)
    for th in ts:
        th.join()
    R.log('stage round %d %s done' % (t, which))


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else 'main')
