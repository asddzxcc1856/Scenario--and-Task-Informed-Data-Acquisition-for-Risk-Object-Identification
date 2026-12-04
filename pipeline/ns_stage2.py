"""Stage 2 of the two-stage protocol: select the next scenarios with a baseline, up to the window budget.
  python ns_stage2.py extract <run> <gpu>                       label-free summaries of the model <run> over the whole train pool (ns_extract.py)
  python ns_stage2.py select  <method> <p> <prev_run> <prev_set.json> [seed]
        p = 20 or 30 (target budget, % of train windows).  prev_set.json = scenarios already labelled (stage 1 set, or the previous round's set of this method);
        prev_run = the model trained on prev_set.  Writes sel/<method>_s<seed>_<p>.json (complete scenarios; total FRAMES <= B_p, the longest ranked prefix that fits, see ns_budget.py)
        and sel/<method>_s<seed>_<p>.info.json.
Methods: coreset, sift, kecor, sead, sead_mean, vaal (vfmsel needs its one-time contrastive fine-tuning: not wired yet).
Only label-free outputs of the previous model are used (features, object queries, predicted risk probabilities, boxes as model input); labels of unselected scenarios are never read."""
import json, os, subprocess, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, HERE + '/refm', HERE + '/refm/official']
import ns_budget as BU
import ns_run as N

VJ = N.VJ
FEAT = os.path.join(N.O, 'feat')
SEL = os.path.join(N.O, 'sel')
TRAIN = BU.TRAIN                                  # sorted scenario names = row order of every per-scenario array below
IDX = {n: i for i, n in enumerate(TRAIN)}
WIN = np.array([BU.POOL[n]['windows'] for n in TRAIN])
FR = np.array([BU.FR[n] for n in TRAIN])        # frames = windows + 2: the BUDGET unit (user 12-03); windows are an auxiliary statistic


def extract(run, gpu):
    out = os.path.join(FEAT, run)
    if os.path.exists(out + '.parquet'):
        return
    os.makedirs(FEAT, exist_ok=True)
    with open(os.path.join(N.O, 'logs', 'extract_%s.log' % run), 'a') as fh:
        rc = subprocess.call([N.VPY, 'ns_extract.py', '--root', N.NS + '/POOL/train/', '--ckpt', 'runs/%s/step7500.pt' % run, '--out', out, '--bs', '32', '--workers', '8'],
                             cwd=VJ, env=N.env(gpu), stdout=fh, stderr=subprocess.STDOUT)
    if rc:
        raise RuntimeError('extract failed ' + run)


def load(run, need_seq=False):
    """per-scenario summaries of the model <run>, in TRAIN order."""
    p = os.path.join(FEAT, run)
    df = pd.read_parquet(p + '.parquet')
    F = np.load(p + '_feat.npy').astype(np.float32)
    Y = np.load(p + '_y.npy')
    rows = {}
    for i, (v, w) in enumerate(zip(df.variant.values, df.win.values)):
        rows.setdefault(v, []).append((w, i))
    z = np.zeros((len(TRAIN), F.shape[1]), np.float32); y = np.zeros((len(TRAIN), Y.shape[1]), np.float32); ent = np.zeros(len(TRAIN), np.float32)
    seq_idx = []
    for k, n in enumerate(TRAIN):
        ix = [i for _, i in sorted(rows[n])]
        assert len(ix) == WIN[k], (n, len(ix), WIN[k])
        z[k] = F[ix].mean(0); y[k] = Y[ix].mean(0); ent[k] = df.ent.values[ix].mean()
        seq_idx.append(ix)
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)
    out = dict(z=z, y=y, ent=ent, seq_idx=seq_idx, F=F)
    if need_seq:
        A = np.load(p + '_agent.npy', mmap_mode='r'); V = np.load(p + '_valid.npy')
        out['agent'] = [(np.asarray(A[ix], dtype=np.float32), V[ix]) for ix in seq_idx]
        out['scene'] = [F[ix] for ix in seq_idx]
    return out


def _order(method, S, labeled, n, seed, device):
    if method == 'coreset':
        import coreset_official as M
        return M.rank(S['z'], labeled, n, seed=seed)
    if method == 'sift':
        import sift_official as M
        return M.rank(S['z'], labeled, n, seed=seed, device=device)
    if method == 'kecor':
        import kecor_official as M
        return M.rank(S['z'], S['y'], labeled, S['ent'], n, seed=seed)
    raise ValueError(method)


def select(method, p, prev_run, prev_set, seed=0, device='cuda:0'):
    if method in ('ours', 'sccrand', 'evalguided'):
        import ns_ours
        return ns_ours.select(method, p, prev_run, prev_set, seed)
    key = method                                   # '<m>_scc' = the same selector on the SCC-initialised model; files keep the full key
    method = method[:-4] if method.endswith('_scc') else method
    prev = json.load(open(prev_set))
    lab = np.array(sorted(IDX[n] for n in prev))
    B = BU.BUDGET_F[p]
    need = B - BU.frames(prev)
    free = len(TRAIN) - len(lab)
    t0 = time.time()
    sead = method.startswith('sead')
    S = load(prev_run, need_seq=sead or method == 'vaal')
    if sead:
        import sead_recon as M
        sc = M.scores(S['agent'], S['scene'], 'none')
        s = sc['mean'] if method == 'sead_mean' else sc['sum']
        u = np.setdiff1d(np.arange(len(TRAIN)), lab)
        order = u[np.argsort(-s[u], kind='stable')]
    elif method == 'vaal':
        import vaal_official as M
        per = M.frame_scores([os.path.join(N.NS, 'POOL/train', n) for n in TRAIN], lab, seed=seed, device=device)
        order = M.rank_from_scores(per, lab, free)
    else:
        n = min(free, int(1.3 * need / FR.mean()) + 20)
        while True:
            order = np.asarray(_order(method, S, lab, n, seed, device))
            if FR[order].sum() >= need or n >= free:
                break
            n = min(free, int(n * 1.5))
    names = BU.prefix_leq([TRAIN[i] for i in order], B, start=prev)
    assert set(prev) <= set(names) and len(names) == len(set(names))
    os.makedirs(SEL, exist_ok=True)
    f = os.path.join(SEL, '%s_s%d_%d.json' % (key, seed, p))
    json.dump(sorted(names), open(f, 'w'))
    info = dict(method=key, seed=seed, p=p, budget_frames=B, frames=BU.frames(names), under_pct=100.0 * (B - BU.frames(names)) / B, windows=BU.win(names), scenarios=len(names), added=len(names) - len(prev),
                prev_run=prev_run, seconds=round(time.time() - t0, 1))
    json.dump(info, open(f.replace('.json', '.info.json'), 'w'), indent=1)
    print(json.dumps(info))
    return f


if __name__ == '__main__':
    a = sys.argv
    if a[1] == 'extract':
        extract(a[2], int(a[3]))
    elif a[1] == 'select':
        select(a[2], int(a[3]), a[4], a[5], int(a[6]) if len(a) > 6 else 0)
