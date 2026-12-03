"""RSI pilot (user 11-25 "go RSI pilot"): ISO-composition recursive data selection with a fixed DET architecture and continual training.
Split      out/rsi/split.json (rsi_split.py): pool 40 / test 52 compositions, i.i.d. in single conditions, <= 50 windows per composition.
Chains     seed s in {0,1,2} x strategy in {S0 Random, S2 Pairwise coverage, S7 Uncertainty, S14 Failure rate, S15 Transferability}
Rounds     R0 = the seed's initial 8 compositions, trained from scratch (seed 0, ImageNet weights); R1..R3 add K = 8 compositions each,
           scored with the chain's own previous model, then CONTINUE training from that model (--init_from, fresh Adam, v2: STEPS = 12,000 batches per round).
Training   Deterministic_Base_Model as queue_d3.sh (batch 5 x 2, 40 slots, --seed 0, last checkpoint); validation only after the last epoch
           (--val_every 15: the last checkpoint is used everywhere, validation does not touch training).
Data       each selected composition: its <= 50 windows (cut clips = contiguous frames centred on the risk interval);
           non-interactive clips = prefix of split['ni_order'] until >= 1.83 x the risk windows.
Evaluation every model: rows_detd3_<run>_test on RSI_test (52 test compositions), rows_detd3ni_<run>_test on BPT_testni,
           rows_rsiprobe_<run> on RSI_probe (all clips of the 40 pool compositions; used ONLY for selection scores).
Scores     S7  mean binary entropy of the 8-step risk scores, all objects, candidate's probe clips (label-free)
           S14 mean (1 - Risk-IoU) of the candidate's risk objects (oracle-assisted; v1 used the share < 0.5)
           S15 mean_{j unselected, j != c} beta[shared(c, j)] * Fail(j); beta fitted once on the 40 Random32 models' probe dumps,
               targets = pool compositions that model never trained on (never any test composition), then frozen (beta.json)
           S2  greedy: number of new value pairs;  S0 seeded random.  Ties: seeded random order.
    python rsi_run.py r0       # data roots, 3 R0 models + dumps, beta probe dumps + fit
    python rsi_run.py rounds   # R1..R3 for all 15 chains (needs r0)"""
import glob
import json
import os
import queue
import random
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd

import d3t_analyze as A
from bpt_space import where_map
from capability import P1
from div_subsets import R as ROOT

O = os.path.join(A.OUT, 'rsi')
SP = json.load(open(os.path.join(O, 'split.json')))
U = '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/baselines_um'
PH = os.path.dirname(P1)
PY = '/home/hcis-s25/miniconda3/envs/CRTP/bin/python'
VAL = '/media/hcis-s25/data/wang/RiskBench/crtp_rb_full_mcr/val/'
TESTNI = os.path.join(ROOT, 'BPT_testni', 'test') + '/'
RTEST, RPROBE = os.path.join(ROOT, 'RSI_test', 'test') + '/', os.path.join(ROOT, 'RSI_probe', 'test') + '/'
STRATS, SEEDS, K, ROUNDS = ['S0', 'S2', 'S7', 'S14', 'S15'], SP['seeds'], SP['K'], 3
# v2 (11-25, after R0 underfit at 15 epochs = 3.4k batches: test Risk-IoU .01-.03, own training clips ~.2): every round gets the same
# budget of STEPS training batches (batch 5); epochs = ceil(STEPS / batches per epoch), e.g. R0 ~1,137 windows -> 53 epochs
STEPS = 12000
PATS = A.PATS
GPUS = queue.Queue()
LOCK = threading.Lock()
W = where_map()


def log(*a):
    with LOCK:
        s = time.strftime('%F %T ') + ' '.join(str(x) for x in a)
        print(s, flush=True)
        open(os.path.join(O, 'log.txt'), 'a').write(s + '\n')


def comp_of():
    rec = pd.read_parquet(os.path.join(A.OUT, 'bpt', 'records.parquet'))
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    return rec


def nwin(v):
    return len(os.listdir(os.path.join(W[v], 'rgb_front'))) - 2


def roots():
    rec = comp_of()
    vc = rec.groupby('variant').c.agg(lambda x: frozenset(x))
    pool = set(SP['pool'])
    probe = sorted(v for v, c in vc.items() if c <= pool)
    for d, vs in ((RTEST, SP['test_clips']), (RPROBE, probe)):
        os.makedirs(d, exist_ok=True)
        for v in vs:
            if not os.path.lexists(d + v):
                os.symlink(W[v], d + v)
    log('roots: test %d clips, probe %d clips' % (len(SP['test_clips']), len(probe)))


def materialize(name, comps):
    dst = os.path.join(ROOT, name, 'train')
    os.makedirs(dst, exist_ok=True)
    risk = 0
    for c in comps:
        for v, n, st in SP['train_clips'][c]:
            risk += n
            p = os.path.join(dst, v)
            if os.path.lexists(p):
                continue
            if n == nwin(v):
                os.symlink(W[v], p)
                continue
            os.makedirs(p)
            for e in os.listdir(W[v]):
                if e != 'rgb_front':
                    os.symlink(os.path.join(W[v], e), os.path.join(p, e))
            os.makedirs(os.path.join(p, 'rgb_front'))
            for f in sorted(os.listdir(os.path.join(W[v], 'rgb_front')))[st:st + n + 2]:
                os.symlink(os.path.join(W[v], 'rgb_front', f), os.path.join(p, 'rgb_front', f))
    a, ni = os.path.join(ROOT, 'BPT_A_full', 'train'), 0
    for k in SP['ni_order']:
        if ni >= SP['ni_ratio'] * risk:
            break
        src = os.path.realpath(os.path.join(a, k))
        ni += len(os.listdir(os.path.join(src, 'rgb_front'))) - 2
        if not os.path.lexists(os.path.join(dst, k)):
            os.symlink(src, os.path.join(dst, k))
    json.dump(dict(compositions=sorted(comps), risk_windows=risk, ni_windows=ni), open(os.path.join(O, 'data_%s.json' % name), 'w'), indent=1)
    return risk, ni


def epochs(name):
    d = json.load(open(os.path.join(O, 'data_%s.json' % name)))
    return int(np.ceil(STEPS / np.ceil((d['risk_windows'] + d['ni_windows']) / 5)))


def ckpt(name):
    f = os.path.join(U, 'log_d3', name, 'epoch=%d-last.ckpt' % (epochs(name) - 1))
    return f if os.path.exists(f) else None


def train(name, init=None):
    if ckpt(name):
        return
    g = GPUS.get()
    try:
        while int(subprocess.check_output(['nvidia-smi', '-i', str(g), '--query-gpu=memory.free', '--format=csv,noheader,nounits'])) < 19000:
            time.sleep(60)
        log('train start', name, 'GPU', g, 'init', os.path.basename(os.path.dirname(init)) if init else 'scratch')
        last = sorted(glob.glob(os.path.join(U, 'log_d3', name, 'epoch=*-last.ckpt')))
        E = str(epochs(name))
        log('epochs', name, E)
        cmd = [PY, 'train.py', '--epochs', E, '--batch_size', '5', '--accumulate', '2', '--val_every', E,
               '--train_root', os.path.join(ROOT, name, 'train') + '/', '--val_root', VAL, '--logdir', os.path.join(U, 'log_d3'), '--id', name, '--seed', '0']
        if last:
            cmd += ['--resume', last[-1]]
        elif init:
            cmd += ['--init_from', init]
        env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(g), UM_NUM_BOX='40', PYTHONUNBUFFERED='1')
        with open(os.path.join(O, 'logs', 'train_%s.log' % name), 'a') as fh:
            rc = subprocess.call(cmd, cwd=os.path.join(U, 'Deterministic_Base_Model'), env=env, stdout=fh, stderr=subprocess.STDOUT)
        log('train done', name, 'exit', rc)
        if rc or not ckpt(name):
            raise RuntimeError('training failed: %s' % name)
    finally:
        GPUS.put(g)


def dump(out, root, model):
    if os.path.exists(os.path.join(P1, out, 'done')):
        return
    env = dict(os.environ, MINFREE='5000', GTONLY='1')
    with open(os.path.join(O, 'logs', 'dump_%s.log' % out), 'a') as fh:
        rc = subprocess.call([os.path.join(PH, 'run_allobj.sh'), out, root, 'rbF_s1', 'A', 'um_d3_' + model], env=env, stdout=fh, stderr=subprocess.STDOUT)
    if rc or not os.path.exists(os.path.join(P1, out, 'done')):
        raise RuntimeError('dump failed: %s' % out)


def evaluate(name):
    dump('rows_detd3_%s_test' % name, RTEST, name)
    dump('rows_rsiprobe_%s' % name, RPROBE, name)
    dump('rows_detd3ni_%s_test' % name, TESTNI, name)
    log('evaluated', name)


def rows(out, cols):
    return pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(os.path.join(P1, out, 'chunk_*.parquet')))])


def probe_stats(name, vmap):
    """per pool composition: y = event-mean Risk-IoU, fail = mean (1 - Risk-IoU) over risk objects (v2: continuous, the < 0.5 share
    saturated at 1.0 for every composition after R0), unc = mean binary entropy"""
    S = ['s%d' % k for k in range(8)]
    x = rows('rows_rsiprobe_%s' % name, ['variant', 'obj_id', 'risk', 'risk_iou'] + S)
    x['c'] = x.variant.map(vmap)
    s = np.clip(x[S].to_numpy(), 1e-9, 1 - 1e-9)
    x['h'] = (-(s * np.log(s) + (1 - s) * np.log(1 - s))).mean(1)
    r = x[x.risk == 1].groupby(['c', 'variant', 'obj_id']).risk_iou.mean().dropna().reset_index()
    ev = vmap_event
    r['event'] = r.variant.map(ev)
    out = pd.DataFrame(dict(y=r.groupby(['c', 'event']).risk_iou.mean().groupby('c').mean(), fail=(1 - r.risk_iou).groupby(r.c).mean(),
                            unc=x.groupby('c').h.mean()))
    return out


def shared(a, b):
    return A.shared(tuple(a.split('|')), tuple(b.split('|')))


def fit_beta(vmap):
    """beta from the 40 Random32 models; targets = pool compositions the model never trained on (no test composition is used)"""
    f = os.path.join(O, 'beta.json')
    if os.path.exists(f):
        return json.load(open(f))
    D = json.load(open(os.path.join(A.TD, 'design.json')))
    L = []
    for r in D['runs']:
        st = probe_stats(r['name'], vmap)
        for j in SP['pool']:
            if j in set(r['selected']) or j not in st.index or not np.isfinite(st.y[j]):
                continue
            row = dict(run=r['name'], target=j, y=float(st.y[j]), **{p: 0.0 for p in PATS})
            for c, n in r['used_compositions'].items():
                m = shared(c, j)
                if m and m != 'D1+D2+D3':
                    row[m] += n / 1000
            L.append(row)
    L = pd.DataFrame(L)
    dm = lambda c: L[c] - L.groupby('target')[c].transform('mean')
    X = np.column_stack([dm(c) for c in PATS])
    keep = X.std(0) > 0
    b = np.zeros(len(PATS))
    b[keep] = np.linalg.lstsq(X[:, keep], dm('y').to_numpy(), rcond=None)[0]
    bs = []
    rng = np.random.default_rng(0)
    runs = L.run.unique()
    for _ in range(500):   # run-level bootstrap
        q = pd.concat([L[L.run == r] for r in rng.choice(runs, len(runs))], ignore_index=True)
        d2 = lambda c: q[c] - q.groupby('target')[c].transform('mean')
        Xq = np.column_stack([d2(c) for c in PATS])
        kq = Xq.std(0) > 0
        bb = np.zeros(len(PATS))
        bb[kq] = np.linalg.lstsq(Xq[:, kq], d2('y').to_numpy(), rcond=None)[0]
        bs.append(bb)
    bs = np.array(bs)
    out = dict(beta=dict(zip(PATS, b.tolist())), ci_lo=dict(zip(PATS, np.percentile(bs, 2.5, 0).tolist())),
               ci_hi=dict(zip(PATS, np.percentile(bs, 97.5, 0).tolist())), rows=len(L), targets=int(L.target.nunique()), runs=int(L.run.nunique()))
    json.dump(out, open(f, 'w'), indent=1)
    log('beta', {p: round(v, 3) for p, v in out['beta'].items()})
    return out


def select(strategy, seed, rnd, cur, prev_model, vmap):
    f = os.path.join(O, 'sel', 's%d_%s_R%d.json' % (seed, strategy, rnd))
    if os.path.exists(f):
        return json.load(open(f))['selected']
    cand = sorted(set(SP['pool']) - set(cur))
    order = cand[:]
    random.Random(1000 * seed + rnd).shuffle(order)
    tie = {c: i for i, c in enumerate(order)}
    score = {}
    if strategy == 'S0':
        new = order[:K]
    elif strategy == 'S2':
        pairs = lambda c: {(i, j, c.split('|')[i], c.split('|')[j]) for i, j in ((0, 1), (0, 2), (1, 2))}
        cov, new = set().union(*[pairs(c) for c in cur]), []
        for _ in range(K):
            g = {c: len(pairs(c) - cov) for c in cand if c not in new}
            c = min(g, key=lambda c: (-g[c], tie[c]))
            new.append(c)
            score[c] = g[c]
            cov |= pairs(c)
    else:
        st = probe_stats(prev_model, vmap)
        if strategy == 'S7':
            score = {c: float(st.unc.get(c, 0)) for c in cand}
        elif strategy == 'S14':
            score = {c: float(st.fail.get(c, 0)) for c in cand}
        else:
            b = fit_beta(vmap)['beta']
            score = {c: float(np.mean([b.get(shared(c, j), 0.0) * float(st.fail.get(j, 0)) for j in cand if j != c])) for c in cand}
        new = sorted(cand, key=lambda c: (-score[c], tie[c]))[:K]
    out = dict(strategy=strategy, seed=seed, round=rnd, model=prev_model, selected=sorted(cur + new), added=new, scores=score)
    json.dump(out, open(f, 'w'), indent=1)
    log('select', strategy, 's%d' % seed, 'R%d' % rnd, 'added', new)
    return out['selected']


def r0_name(s):
    return 'RSI_s%d_R0' % s


def run_r0(s):
    n = r0_name(s)
    materialize(n, SP['initial'][str(s)])
    train(n)
    evaluate(n)


def chain(s, strategy, vmap):
    cur, prev = SP['initial'][str(s)], r0_name(s)
    for rnd in range(1, ROUNDS + 1):
        cur = select(strategy, s, rnd, cur, prev, vmap)
        n = 'RSI_s%d_%s_R%d' % (s, strategy, rnd)
        materialize(n, cur)
        train(n, init=ckpt(prev))
        evaluate(n)
        prev = n


def par(fns):
    err = []

    def wrap(f):
        try:
            f()
        except Exception as e:   # keep the other chains running
            log('ERROR', repr(e))
            err.append(e)
    ts = [threading.Thread(target=wrap, args=(f,)) for f in fns]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return err


vmap_event = {}


def main():
    global vmap_event
    os.makedirs(os.path.join(O, 'logs'), exist_ok=True)
    os.makedirs(os.path.join(O, 'sel'), exist_ok=True)
    for g in (0, 1):
        GPUS.put(g)
    rec = comp_of()
    one = rec.groupby('variant').c.nunique() == 1
    vmap = rec.drop_duplicates('variant').set_index('variant').c[one]
    vmap_event = rec.drop_duplicates('variant').set_index('variant').event.to_dict()
    vmap = vmap.to_dict()
    stage = sys.argv[1]
    if stage == 'r0':
        roots()
        D = json.load(open(os.path.join(A.TD, 'design.json')))
        bdump = lambda: [dump('rows_rsiprobe_%s' % r['name'], RPROBE, r['name']) for r in D['runs']]
        err = par([lambda s=s: run_r0(s) for s in SEEDS] + [bdump])
        if not err:
            fit_beta(vmap)
            log('stage r0 done')
    elif stage == 'rounds':
        err = par([lambda s=s, k=k: chain(s, k, vmap) for s in SEEDS for k in STRATS])
        log('stage rounds done, errors %d' % len(err))


if __name__ == '__main__':
    main()
