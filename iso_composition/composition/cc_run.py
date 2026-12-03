"""Coverage experiment runner (cc_split.py -> out/cc/split.json; user 11-26 "stop old go new").
For every arm (SC/PC/RC x N 8/16/32 x seed 0-2, C64 x seed, RW x seed, FULL; fixed data volume, see cc_split.py):
  data   ROOT/CC_<arm>/train: risk clips (whole or cut, centred on the risk interval) + non-interactive windows, exactly
         split['ni_windows'] (FULL: all non-interactive clips); out/cc/data_CC_<arm>.json
  VJ     V-JEPA 2.1 ViT-B/16 + LoRA (vjepa_risk/configs/vitb_lora.yaml), DDP on both GPUs, 4 windows/GPU, 7,500 updates
         = 60,000 windows seen (= DET's 12,000 batches x 5), from the pretrained checkpoint every time; runs/VJ_<arm>/step7500.pt
  DET    Deterministic_Base_Model from scratch (--seed 0, ImageNet ResNet), 12,000 batches (rsi_run.train / epochs rule)
  eval   both on the fixed D3 test root BPT_test (rows_cc_<model>_<arm>_test; 28 held-out compositions = primary) and on BPT_testni
         (false alarms).  Nothing about the test root is used for selection, training or checkpoints (last checkpoint).
    python cc_run.py <V-JEPA runs per GPU> <DET runs in parallel>   (v2; v1 = DDP, one run at a time)
    CC_B=3200 python cc_run.py ...   the B = 3,200 split (out/cc_b3200, arm keys 'B3200_*', no FULL; user 11-27)"""
import json
import os
import subprocess
import sys
import threading
import time

import rsi_run as R
from div_subsets import R as ROOT

CC_B = int(os.environ.get('CC_B', '1600'))
O = os.path.join(R.A.OUT, 'cc' if CC_B == 1600 else 'cc_b%d' % CC_B)
R.O = O                                     # rsi_run helpers (log, epochs, ckpt, train) write under out/cc
SP = json.load(open(os.path.join(O, 'split.json')))
DATA = '/media/hcis-s25/data/wang/RiskBench/subset_probe_mcr'
TE, TN = DATA + '/BPT_test/test/', DATA + '/BPT_testni/test/'
VJ = '/media/hcis-s25/data/wang/RiskBench/Brake/vjepa_risk'
VPY = '/home/hcis-s25/miniconda3/envs/vjepa/bin/python'
P1 = R.P1
ORDER = (['FULL'] if not SP.get('tag') else []) + [SP.get('tag', '') + '%s_s%d' % (a, s) for s in SP['seeds'] for a in
                    ['C64', 'SC8', 'PC8', 'RC8', 'SC16', 'PC16', 'RC16', 'SC32', 'PC32', 'RC32', 'RW']]
VJ_UPDATES, VJ_BS = 7500, 4


def materialize(key):
    name = 'CC_' + key
    f = os.path.join(O, 'data_%s.json' % name)
    if os.path.exists(f):
        return name
    a = SP['arms'][key]
    dst = os.path.join(ROOT, name, 'train')
    os.makedirs(dst, exist_ok=True)

    def link(src, v, st, n):
        p = os.path.join(dst, v)
        if os.path.lexists(p):
            return
        tot = len(os.listdir(os.path.join(src, 'rgb_front'))) - 2
        if n == tot:
            os.symlink(src, p)
            return
        os.makedirs(p)
        for e in os.listdir(src):
            if e != 'rgb_front':
                os.symlink(os.path.join(src, e), os.path.join(p, e))
        os.makedirs(os.path.join(p, 'rgb_front'))
        for x in sorted(os.listdir(os.path.join(src, 'rgb_front')))[st:st + n + 2]:
            os.symlink(os.path.join(src, 'rgb_front', x), os.path.join(p, 'rgb_front', x))

    risk = 0
    for v, n, st in a['clips']:
        link(R.W[v], v, st, n)
        risk += n
    nidir, ni = os.path.join(ROOT, 'BPT_A_full', 'train'), 0
    target = None if key == 'FULL' else SP['ni_windows']
    for k in SP['ni_order']:
        src = os.path.realpath(os.path.join(nidir, k))
        tot = len(os.listdir(os.path.join(src, 'rgb_front'))) - 2
        n = tot if target is None else min(tot, target - ni)
        if n <= 0:
            break
        link(src, k, 0, n)
        ni += n
    assert key == 'FULL' or (risk == SP['B'] and ni == SP['ni_windows']), (key, risk, ni)
    json.dump(dict(arm=key, risk_windows=risk, ni_windows=ni, compositions=a['compositions']), open(f, 'w'), indent=1)
    R.log('data', name, 'risk', risk, 'ni', ni)
    return name


def vj_dump(key, gpu):
    for out, root in (('rows_cc_vj_%s_test' % key, TE), ('rows_cc_vjni_%s_test' % key, TN)):
        d = os.path.join(P1, out)
        if os.path.exists(os.path.join(d, 'done')):
            continue
        env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1')
        with open(os.path.join(O, 'logs', 'dump_%s.log' % out), 'a') as fh:
            rc = subprocess.call([VPY, os.path.join(VJ, 'dump_vj.py'), '--all_objects', '--gt_windows_only', '--root', root, '--det', 'rbF_s1',
                                  '--arms', 'A', '--models', 'vj_VJ_' + key, '--chunk', '100', '--workers', '6', '--out_dir', d],
                                 cwd=VJ, env=env, stdout=fh, stderr=subprocess.STDOUT)
        if rc:
            R.log('ERROR dump', out, rc)
            return
        open(os.path.join(d, 'done'), 'w').close()
    R.log('evaluated', 'VJ_' + key)


def vj_train(key, gpu):
    """v2 (user 11-26 "the GPUs are barely used, put more on at once"): one GPU per run, 8 windows per update (= the DDP 2 x 4 global
    batch), so several V-JEPA runs share a GPU; same 7,500 updates.  VJ_FULLddp (the first FULL run, DDP) is kept as a check."""
    name = materialize(key)
    run = 'VJ_' + key
    if os.path.exists(os.path.join(VJ, 'runs', run, 'step%d.pt' % VJ_UPDATES)):
        return run
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')
    R.log('vj train start', run, 'GPU', gpu)
    with open(os.path.join(O, 'logs', 'train_%s.log' % run), 'a') as fh:
        rc = subprocess.call([VPY, 'train.py', '--config', 'configs/vitb_lora.yaml', '--train_root', os.path.join(ROOT, name, 'train') + '/', '--id', run,
                              '--set', 'per_gpu_batch_size=%d' % (2 * VJ_BS), 'grad_accum=1', 'updates=%d' % VJ_UPDATES, 'num_workers=5'],
                             cwd=VJ, env=env, stdout=fh, stderr=subprocess.STDOUT)
    R.log('vj train done', run, 'exit', rc)
    if rc:
        raise RuntimeError('vj training failed: ' + run)
    return run


def det_one(key):
    name = materialize(key)
    R.train(name)
    R.dump('rows_cc_det_%s_test' % key, TE, name)
    R.dump('rows_cc_detni_%s_test' % key, TN, name)
    R.log('evaluated', name)


def run_all(vj_slots, det_slots):
    """V-JEPA: vj_slots workers per GPU, each train -> dump on its GPU.  DET (concurrently): det_slots workers, one GPU each
    (rsi_run.train waits for 19 GB free)."""
    import queue
    vq, dq = queue.Queue(), queue.Queue()
    for k in ORDER:
        vq.put(k)
        dq.put(k)
    for g in (0, 1)[:det_slots]:
        R.GPUS.put(g)

    def vworker(g):
        while True:
            try:
                k = vq.get_nowait()
            except queue.Empty:
                return
            try:
                vj_train(k, g)
                vj_dump(k, g)
            except Exception as e:
                R.log('ERROR', repr(e))

    def dworker():
        while True:
            try:
                k = dq.get_nowait()
            except queue.Empty:
                return
            try:
                det_one(k)
            except Exception as e:
                R.log('ERROR', repr(e))
    gl = [int(g) for g in os.environ.get('CC_GPUS', '0,1').split(',')]      # 11-27 user: CC on one GPU, the other for the selection experiment
    ts = [threading.Thread(target=vworker, args=(g,)) for g in gl for _ in range(vj_slots)]
    ts += [threading.Thread(target=dworker) for _ in range(det_slots)]
    for i, t in enumerate(ts):
        t.start()
        time.sleep(20)          # stagger start-up (dataset indexing, model load)
    for t in ts:
        t.join()
    R.log('stage all done')


if __name__ == '__main__':
    os.makedirs(os.path.join(O, 'logs'), exist_ok=True)
    for k in ORDER:
        materialize(k)
    R.log('---- v2 scheduler: V-JEPA single-GPU runs, %s per GPU, DET %s in parallel' % (sys.argv[1], sys.argv[2]))
    run_all(int(sys.argv[1]), int(sys.argv[2]))
