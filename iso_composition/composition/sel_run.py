"""Runner for the ISO-aware data-selection experiment (sel_split.py; design out/sel/SEL_EXPERIMENT.md; user 11-27).
    python sel_run.py prep          frozen features of the pool, per seed: L0 data -> proxy (vitb_lora, 2,000 updates, 8/update, from the
                                    pretrained checkpoint) -> proxy scores -> sel_split select -> materialise the 12 arms; one GPU per seed
    python sel_run.py all <k>       prep, then trains + evaluates the 36 arms, k V-JEPA runs per GPU (same recipe as cc_run: vitb_lora, 7,500
                                    updates x 8 windows, pretrained init, last checkpoint), seed 0 first
Run names SEL_<METHOD>_<base|iso>_s<seed>; rows phase1/out/rows_cc_vj_SEL_<...>_test (D3 test root) / rows_cc_vjni_SEL_<...>_test."""
import json
import os
import queue
import subprocess
import sys
import threading
import time

import cc_run as C
from div_subsets import R as ROOT

R = C.R
O = os.path.join(R.A.OUT, 'sel')
R.O = O
os.makedirs(os.path.join(O, 'logs'), exist_ok=True)
POOL = os.path.join(ROOT, 'CC_FULL', 'train') + '/'
PROXY_UPDATES = 2000
SEEDS = (0, 1, 2)
CPY = '/home/hcis-s25/miniconda3/envs/CRTP/bin/python'
GPU = int(os.environ.get('SEL_GPU', '1'))   # 11-27 user: one GPU for this experiment, the other keeps the coverage experiment


def materialize(name, clips, ni_windows):
    """clips [[variant, n windows, start window]]; contiguous pieces of one clip are merged; each piece is its own directory
    <variant>__<start> holding frames start .. start + n + 1 (n windows) as symlinks; then the first ni_windows non-interactive windows
    of the coverage split's ni_order (as cc_run)."""
    dst = os.path.join(ROOT, name, 'train')
    f = os.path.join(O, 'data_%s.json' % name)
    if os.path.exists(f):
        return dst
    os.makedirs(dst, exist_ok=True)
    by = {}
    for v, n, st in clips:
        by.setdefault(v, []).append((st, n))
    risk = 0
    for v, ps in by.items():
        ps.sort()
        merged = []
        for st, n in ps:
            if merged and merged[-1][0] + merged[-1][1] == st:
                merged[-1][1] += n
            else:
                merged.append([st, n])
        src = R.W[v]
        fr = sorted(os.listdir(os.path.join(src, 'rgb_front')))
        for st, n in merged:
            p = os.path.join(dst, '%s__%d' % (v, st))
            if os.path.lexists(p):
                continue
            os.makedirs(os.path.join(p, 'rgb_front'))
            for e in os.listdir(src):
                if e != 'rgb_front':
                    os.symlink(os.path.join(src, e), os.path.join(p, e))
            for x in fr[st:st + n + 2]:
                os.symlink(os.path.join(src, 'rgb_front', x), os.path.join(p, 'rgb_front', x))
            assert len(fr[st:st + n + 2]) == n + 2, (v, st, n)
            risk += n
    nidir, ni = os.path.join(ROOT, 'BPT_A_full', 'train'), 0
    for k in C.SP['ni_order']:
        src = os.path.realpath(os.path.join(nidir, k))
        tot = len(os.listdir(os.path.join(src, 'rgb_front'))) - 2
        n = min(tot, ni_windows - ni)
        if n <= 0:
            break
        p = os.path.join(dst, k)
        if n == tot:
            os.symlink(src, p)
        else:
            os.makedirs(os.path.join(p, 'rgb_front'))
            for e in os.listdir(src):
                if e != 'rgb_front':
                    os.symlink(os.path.join(src, e), os.path.join(p, e))
            for x in sorted(os.listdir(os.path.join(src, 'rgb_front')))[:n + 2]:
                os.symlink(os.path.join(src, 'rgb_front', x), os.path.join(p, 'rgb_front', x))
        ni += n
    assert ni == ni_windows, (name, ni)
    json.dump(dict(name=name, risk_windows=risk, ni_windows=ni), open(f, 'w'), indent=1)
    R.log('data', name, 'risk', risk, 'ni', ni)
    return dst


def env(gpu):
    return dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')


def vj_train(run, root, updates, gpu):
    if os.path.exists(os.path.join(C.VJ, 'runs', run, 'step%d.pt' % updates)):
        return
    R.log('vj train start', run, 'GPU', gpu)
    with open(os.path.join(O, 'logs', 'train_%s.log' % run), 'a') as fh:
        rc = subprocess.call([C.VPY, 'train.py', '--config', 'configs/vitb_lora.yaml', '--train_root', root + '/', '--id', run,
                              '--set', 'per_gpu_batch_size=8', 'grad_accum=1', 'updates=%d' % updates, 'num_workers=5'],
                             cwd=C.VJ, env=env(gpu), stdout=fh, stderr=subprocess.STDOUT)
    R.log('vj train done', run, 'exit', rc)
    if rc:
        raise RuntimeError('training failed: ' + run)


def score(args, gpu, out):
    if os.path.exists(out + '.parquet'):
        return
    with open(os.path.join(O, 'logs', 'score_%s.log' % os.path.basename(out)), 'a') as fh:
        rc = subprocess.call([C.VPY, 'sel_score.py', '--root', POOL, '--out', out] + args, cwd=C.VJ, env=env(gpu), stdout=fh, stderr=subprocess.STDOUT)
    if rc:
        raise RuntimeError('scoring failed: ' + out)
    R.log('scored', os.path.basename(out))


def prep_seed(s, gpu):
    l0 = json.load(open(os.path.join(O, 'l0_s%d.json' % s)))
    run = 'SELP_s%d' % s
    vj_train(run, materialize(run, l0['clips'], l0['ni_windows']), PROXY_UPDATES, gpu)
    score(['--mode', 'proxy', '--ckpt', os.path.join(C.VJ, 'runs', run, 'step%d.pt' % PROXY_UPDATES)], gpu, os.path.join(O, 'proxy_s%d' % s))
    while not os.path.exists(os.path.join(O, 'feat.parquet')):
        time.sleep(30)
    with open(os.path.join(O, 'logs', 'select_s%d.log' % s), 'w') as fh:
        subprocess.check_call([CPY, 'sel_split.py', str(s), 'select'], stdout=fh, stderr=subprocess.STDOUT)
    for k, a in json.load(open(os.path.join(O, 'split_s%d.json' % s)))['arms'].items():
        materialize('SEL_' + k, a['clips'], C.SP['ni_windows'])
    R.log('prep done seed', s)


def prep():
    R.log('---- prep')
    ts = [threading.Thread(target=lambda: score(['--mode', 'feat'], GPU, os.path.join(O, 'feat')))]
    ts += [threading.Thread(target=prep_seed, args=(s, GPU)) for s in SEEDS]
    for t in ts:
        t.start()
        time.sleep(20)
    for t in ts:
        t.join()
    R.log('stage prep done')


def dump(run, gpu):
    for out, root in (('rows_cc_vj_%s_test' % run, C.TE), ('rows_cc_vjni_%s_test' % run, C.TN)):
        d = os.path.join(C.P1, out)
        if os.path.exists(os.path.join(d, 'done')):
            continue
        with open(os.path.join(O, 'logs', 'dump_%s.log' % out), 'a') as fh:
            rc = subprocess.call([C.VPY, os.path.join(C.VJ, 'dump_vj.py'), '--all_objects', '--gt_windows_only', '--root', root, '--det', 'rbF_s1',
                                  '--arms', 'A', '--models', 'vj_' + run, '--chunk', '100', '--workers', '6', '--out_dir', d],
                                 cwd=C.VJ, env=env(gpu), stdout=fh, stderr=subprocess.STDOUT)
        if rc:
            raise RuntimeError('dump failed: ' + out)
        open(os.path.join(d, 'done'), 'w').close()
    R.log('evaluated', run)


def order():
    out = []
    for s in SEEDS:
        sp = json.load(open(os.path.join(O, 'split_s%d.json' % s)))
        out += ['SEL_' + k for k in sp['arms']]
    return out


def train(k):
    while 'stage prep done' not in open(os.path.join(O, 'log.txt')).read():
        time.sleep(60)
    R.log('---- train: %d V-JEPA runs per GPU' % k)
    q = queue.Queue()
    for r in order():
        q.put(r)

    def worker(g):
        while True:
            try:
                r = q.get_nowait()
            except queue.Empty:
                return
            try:
                vj_train(r, os.path.join(ROOT, r, 'train'), C.VJ_UPDATES, g)
                dump(r, g)
            except Exception as e:
                R.log('ERROR', repr(e))
    ts = [threading.Thread(target=worker, args=(g,)) for g in [GPU] for _ in range(k)]
    for t in ts:
        t.start()
        time.sleep(20)
    for t in ts:
        t.join()
    R.log('stage all done')


if __name__ == '__main__':
    if sys.argv[1] in ('prep', 'all'):
        prep()
    if sys.argv[1] in ('train', 'all'):
        train(int(sys.argv[2]))
