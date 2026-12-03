"""Representation space of the D3 / D3T DET models per scenario prediction (user 11-22: "keep k using D1~D5 scope to see what happens in the
representation space for each scenario prediction"; single and pair conditions, D3 + D3T runs).  Inference only, no training.

Runs   every um_d3_* model with a finished test dump (rows_detd3_<run>_test/done): Full-64 x3 seeds, Full-87, 12 pilots, finished D3T runs;
       LAST checkpoint (D3 rule).
Data   BPT_test, GT boxes, arm A; target frames = the same <= 4 frames per risk record as sfd_attr.py (evenly spaced over the record).
       Every object of a target frame is kept (risk object + all other objects = the negatives of the same scene).
Per object  h      object-node LSTM state after the 3 frames (512)          -> what the object branch encodes
            x      out_layer feature = ReLU(W (a_o h)) (128)               -> the space the score head reads
            gate   a_o = softmax over [ego, objects] (message_passing)     -> how much the object is let through
            logit  score_head pre-sigmoid, 8 steps; score = sigmoid
Check: scores equal the dump's s0..s7 (max abs diff reported per run).
    REP_GROUP=4 python rep_extract.py [--runs a,b]   -> out/d3h/rep/<run>.parquet (+ <run>.npz: h, x float16, row-aligned)"""
import argparse
import glob
import os
import sys
import time

os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
import numpy as np
import pandas as pd
import torch

from capability import P1
from diversity import OUT

sys.path.insert(0, '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/six_layer/riskbench/phase1')
os.environ.setdefault('UM_NUM_BOX', '40')
import p1_common as P                      # noqa: E402
from p1_dump import Variants               # noqa: E402

ROOT = '/media/hcis-s25/data/wang/RiskBench/subset_probe_mcr/BPT_test/test'
RD = os.environ.get('REP_DIR', os.path.join(OUT, 'd3h', 'rep'))
GROUP = int(os.environ.get('REP_GROUP', 4))


def runs():
    return sorted(os.path.basename(d)[len('rows_detd3_'):-len('_test')] for d in glob.glob(os.path.join(P1, 'rows_detd3_*_test'))
                  if os.path.exists(os.path.join(d, 'done')))


def targets():
    """(variant, frame) target frames: <= 4 per risk record, evenly spaced (same rule as sfd_attr.samples with PER_REC = 4)"""
    fs = sorted(glob.glob(os.path.join(P1, 'rows_detd3_D3_FULL_N64_test', 'chunk_*.parquet')))
    x = pd.concat([pd.read_parquet(f, columns=['variant', 'frame', 'obj_id', 'risk', 'matched', 'slot']) for f in fs])
    x = x[(x.risk == 1) & (x.matched == 1) & (x.slot >= 0)]
    out = []
    for _, g in x.groupby(['variant', 'obj_id']):
        g = g.sort_values('frame')
        out.append(g.iloc[np.unique(np.linspace(0, len(g) - 1, min(4, len(g))).round().astype(int))][['variant', 'frame']])
    return pd.concat(out).drop_duplicates()


def dump_rows(run):
    fs = sorted(glob.glob(os.path.join(P1, 'rows_detd3_%s_test' % run, 'chunk_*.parquet')))
    x = pd.concat([pd.read_parquet(f, columns=['variant', 'frame', 'obj_id', 'slot', 'risk', 'matched'] + ['s%d' % k for k in range(8)]) for f in fs])
    return x[x.slot >= 0].set_index(['variant', 'frame', 'slot'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='')
    a = ap.parse_args()
    os.makedirs(RD, exist_ok=True)
    if os.environ.get('P1_MEMFRAC'):
        torch.cuda.set_per_process_memory_fraction(float(os.environ['P1_MEMFRAC']))
    todo = [r for r in (a.runs.split(',') if a.runs else runs()) if not os.path.exists(os.path.join(RD, r + '.parquet'))]
    T = targets()
    keys = sorted(T.variant.unique())
    keys = keys[:int(os.environ.get('REP_LIMIT') or len(keys))]
    tf = T.groupby('variant').frame.apply(list).to_dict()
    print('runs to do', len(todo), '| target frames', len(T), 'variants', len(keys), flush=True)
    dev = 'cuda'
    for g0 in range(0, len(todo), GROUP):
        grp = todo[g0:g0 + GROUP]
        t0 = time.time()
        M = {r: P.load_model('um_d3_' + r, dev)[0] for r in grp}
        DR = {r: dump_rows(r) for r in grp}
        rows = {r: [] for r in grp}
        H_ = {r: [] for r in grp}
        X_ = {r: [] for r in grp}
        ds = Variants(ROOT, keys, 'rb_s1', need_det=False)
        for i in range(len(ds)):
            v = ds[i]
            st = {s: j for j, s in enumerate(v['stems'])}
            fr = [f for f in tf[v['key']] if st.get(f, -1) >= 2]
            if not fr:
                continue
            need = sorted({st[f] + d for f in fr for d in (-2, -1, 0)})
            pos = {j: n for n, j in enumerate(need)}
            win = [[pos[st[f] - 2], pos[st[f] - 1], pos[st[f]]] for f in fr]
            og = [[P.order_gt(v['gt'][st[f] + d], 'A', v['key'], 0, v['stems'][st[f] + d]) for d in (-2, -1, 0)] for f in fr]
            bx = [[torch.tensor([o[2] for o in g], dtype=torch.float32, device=dev).reshape(-1, 4) for g in w] for w in og]
            imgs = v['imgs'][need].to(dev)
            for r, m in M.items():
                with torch.no_grad():
                    eo = [P.frame_features(m, imgs[c:c + 6]) for c in range(0, len(imgs), 6)]   # chunks: long variants need many frames
                    ego, obj = torch.cat([e[0] for e in eo]), torch.cat([e[1] for e in eo])
                    del eo
                    for mod in m.modules():                                 # PartialConv caches its full-size masks per layer: free them
                        if hasattr(mod, 'mask_ratio'):
                            mod.update_mask = mod.mask_ratio = None; mod.last_size = (None, None, None, None)
                    parts = []
                    for c in range(0, len(win), 4):                       # 4 windows at a time: RoIAlign keeps 40 boxes x 2048 x 8 x 8 per frame
                        o = P.head(m, ego, obj, win[c:c + 4], bx[c:c + 4], dev, zs=True)
                        hx = torch.cat([o['h_ego'][:, None], o['h_obj']], 1).reshape(-1, m.hidden_size)
                        padded, _ = P.pad_trackers(bx[c:c + 4], m.num_box, dev)
                        _, at = m.message_passing(hx, padded, dev)
                        parts.append((o['score_H8'].cpu().numpy(), o['h_obj'].cpu().numpy().astype(np.float16), o['x'].cpu().numpy().astype(np.float16),
                                      at.reshape(len(win[c:c + 4]), 1 + m.num_box)[:, 1:].cpu().numpy(), m.score_head(o['x']).cpu().numpy()))
                    del ego, obj
                sc, h, x, attn, lg = [np.concatenate([q[i] for q in parts]) for i in range(5)]
                for b, f in enumerate(fr):
                    n = len(og[b][2])
                    for s in range(n):
                        k = (v['key'], f, s)
                        d = DR[r].loc[k] if k in DR[r].index else None
                        rows[r].append(dict(variant=v['key'], frame=f, slot=s, obj_id=int(og[b][2][s][1]), cat=og[b][2][s][0], n_obj=n,
                                            risk=int(d.risk) if d is not None else -1, matched=int(d.matched) if d is not None else -1,
                                            gate=float(attn[b, s]), smax=float(sc[b, s].max()),
                                            dump_diff=float(np.abs(sc[b, s] - d[['s%d' % q for q in range(8)]].to_numpy(float)).max()) if d is not None else np.nan,
                                            **{'l%d' % q: float(lg[b, s, q]) for q in range(8)}))
                        H_[r].append(h[b, s])
                        X_[r].append(x[b, s])
        for r in grp:
            df = pd.DataFrame(rows[r])
            np.savez_compressed(os.path.join(RD, r + '.npz'), h=np.stack(H_[r]), x=np.stack(X_[r]))
            df.to_parquet(os.path.join(RD, r + '.parquet'))
            print('%s  objects %d  risk %d  dump maxdiff %.2e  %.1f min (group)' % (r, len(df), int((df.risk == 1).sum()), df.dump_diff.max(), (time.time() - t0) / 60), flush=True)
        del M
        torch.cuda.empty_cache()
    print('done', flush=True)


if __name__ == '__main__':
    main()
