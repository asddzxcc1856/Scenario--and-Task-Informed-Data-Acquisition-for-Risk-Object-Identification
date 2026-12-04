"""New-setting runner (user 12-03): train V-JEPA 2.1 ViT-B/16 + LoRA on a set of whole variants, evaluate on the BP/BCP test maps.
  python ns_run.py run <run> <gpu> <names.json> [updates]     train (7,500 updates, from the pretrained checkpoint, as every earlier run) then evaluate
  python ns_run.py eval <run> <gpu>                          evaluate only
names.json = list of variant names (out/newsplit/pool.json 'name').  Rows: rows_ns_vj_<run>_test (risk) / rows_ns_vjni_<run>_test (non-interactive)."""
import time, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from capability import P1
B = '/media/hcis-s25/data/wang/RiskBench'
NS = B + '/newsplit'
VJ = B + '/Brake/vjepa_risk'
VPY = '/home/hcis-s25/miniconda3/envs/vjepa/bin/python'
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'newsplit')
os.makedirs(O + '/logs', exist_ok=True)
POOL = {r['name']: r for r in json.load(open(O + '/pool.json'))}


def env(gpu):
    return dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')


def log(*a):
    with open(O + '/ns_run.log', 'a') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a) + '\n')


def materialize(run, names):
    dst = os.path.join(NS, 'NS_' + run, 'train')
    os.makedirs(dst, exist_ok=True)
    for n in names:
        p = os.path.join(dst, n)
        if not os.path.lexists(p):
            os.symlink(POOL[n]['src'], p)
    json.dump(sorted(names), open(os.path.join(O, 'data_%s.json' % run), 'w'))
    return dst


def _last_ckpt(run):
    import glob, re
    fs = glob.glob(os.path.join(VJ, 'runs', run, 'step*.pt'))
    return max(fs, key=lambda f: int(re.search(r'step(\d+)\.pt', f).group(1)))


def train(run, names, gpu, updates=7500, init_from=None, seed=0):
    if os.path.exists(os.path.join(VJ, 'runs', run, 'step%d.pt' % updates)):
        return
    import re as _re
    while subprocess.run(['pgrep', '-f', r'train\.py --config .* --id %s( |$)' % _re.escape(run)], capture_output=True).stdout.strip():
        time.sleep(30)                                  # adopt a training that is already running (scheduler restart): wait for it instead of starting a second one
    if os.path.exists(os.path.join(VJ, 'runs', run, 'step%d.pt' % updates)):
        return
    root = materialize(run, names)
    log('train start', run, 'GPU', gpu, len(names), 'scenarios', updates, 'updates', ('init_from ' + init_from) if init_from else 'from pretrained')
    with open(O + '/logs/train_%s.log' % run, 'a') as fh:
        rc = subprocess.call([VPY, 'train.py', '--config', 'configs/vitb_lora.yaml', '--train_root', root + '/', '--id', run,
                              '--set', 'per_gpu_batch_size=8', 'grad_accum=1', 'updates=%d' % updates, 'num_workers=5', 'seed=%d' % seed] + (['--init_from', _last_ckpt(init_from)] if init_from else []),
                             cwd=VJ, env=env(gpu), stdout=fh, stderr=subprocess.STDOUT)
    log('train done', run, 'exit', rc)
    if rc:
        raise RuntimeError('train failed ' + run)


def evaluate(run, gpu, test=NS + '/TEST/test/', testni=NS + '/TESTNI/test/', suffix=''):
    for out, root in (('rows_ns_vj_%s_test' % run + suffix, test), ('rows_ns_vjni_%s_test' % run + suffix, testni)):
        d = os.path.join(P1, out)
        if os.path.exists(os.path.join(d, 'done')):
            continue
        with open(O + '/logs/eval_%s.log' % out, 'a') as fh:
            rc = subprocess.call([VPY, os.path.join(VJ, 'dump_vj.py'), '--all_objects', '--gt_windows_only', '--root', root, '--det', 'rbF_s1',
                                  '--arms', 'A', '--models', 'vj_' + run, '--chunk', '100', '--workers', '6', '--out_dir', d],
                                 cwd=VJ, env=env(gpu), stdout=fh, stderr=subprocess.STDOUT)
        if rc:
            raise RuntimeError('eval failed ' + out)
        open(os.path.join(d, 'done'), 'w').close()
    log('evaluated', run)


if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'run':
        train(a[2], json.load(open(a[4])), int(a[3]), int(a[5]) if len(a) > 5 else 7500)
        evaluate(a[2], int(a[3]))
    elif a[1] == 'eval':
        evaluate(a[2], int(a[3]))
