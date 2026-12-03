"""Label-free per-window summaries of a risk-tube model over a scenario root, for the stage-2 baselines (iso34504_tags/composition/refm).
Uses only the model's forward pass (inputs: 3 frames + the object boxes of the dataset), never the risk labels / loss / gradient of the pool.
Out (<out>_*.npy / .parquet; row order = windows clip by clip in frame order):
  _feat.npy   (W,768) fp16   mean of the encoder tokens (LoRA-adapted if --ckpt), L2-normalised    [Core-Set, VAAL-feature, SIFT, vfmsel]
  _agent.npy  (W,40,256) fp16  per-object decoder query (head input averaged over the 8 horizons)    [SEAD agent stream]
  _valid.npy  (W,40) bool     object slot valid
  _y.npy      (W,16) fp32     per-horizon max and mean over valid objects of the predicted risk prob [KECOR proxy target]
  .parquet    variant, win, ent (mean binary entropy over valid objects x 8 horizons), maxr (mean over valid objects of max-horizon prob)
    python ns_extract.py --root /media/.../newsplit/POOL/train/ --ckpt runs/ns_rand10_s0/step7500.pt --out /media/.../out/newsplit/feat/ns_rand10_s0"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train import build_model, load_cfg, load_ckpt
from vjrisk.data import RiskWindows, collate

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--ckpt', default=None, help='none = frozen pretrained encoder + untrained head (features only are meaningful)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    cfg = load_cfg(os.path.join(HERE, 'configs', 'vitb_lora.yaml'))
    model = build_model(cfg).cuda().eval()
    if a.ckpt:
        load_ckpt(a.ckpt, model)
    ds = RiskWindows(a.root)
    sid = ds.scenario_id_list
    win, seen = [], {}
    for s in sid:
        win.append(seen.get(s, 0)); seen[s] = win[-1] + 1
    if a.limit:
        ds = torch.utils.data.Subset(ds, range(a.limit)); sid = sid[:a.limit]; win = win[:a.limit]
    dl = DataLoader(ds, batch_size=a.bs, shuffle=False, num_workers=a.workers, collate_fn=collate, pin_memory=True)
    nb = model.num_box
    cap = {}
    model.head.register_forward_hook(lambda m, i, o: cap.__setitem__('q', i[0]))
    model.encoder.register_forward_hook(lambda m, i, o: cap.__setitem__('tok', o))
    F, A, V, Y, S = [], [], [], [], []
    for batch in dl:
        x = batch['front_imgs'].cuda(non_blocking=True)
        trk = [[t.cuda() for t in tt] for tt in batch['all_objs_bbs']]
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(x, trk, return_logits=True)
        F.append(torch.nn.functional.normalize(cap['tok'].float().mean(1), dim=1).half().cpu().numpy())
        q = cap['q'].float()                                   # (B, N, K, D)
        A.append(q.mean(2).half().cpu().numpy())
        p = torch.sigmoid(out['logits'].float()).clamp(1e-6, 1 - 1e-6)   # (B, N, K)
        B, N, K = p.shape
        valid = torch.stack([torch.tensor([(len(b[-1]) > j) for j in range(N)]) for b in batch['all_objs_bbs']]).to(p.device)
        m = valid[..., None].float().expand_as(p)
        h = -(p * p.log() + (1 - p) * (1 - p).log())
        ent = (h * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1)
        pm = p * m
        pmax = pm.max(1).values                                # (B, K)
        pmean = pm.sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
        maxr = (p.max(2).values * valid.float()).sum(1) / valid.sum(1).clamp(min=1)
        V.append(valid.cpu().numpy()); Y.append(torch.cat([pmax, pmean], 1).cpu().numpy())
        S.append(np.stack([ent.cpu().numpy(), maxr.cpu().numpy()], 1))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.save(a.out + '_feat.npy', np.concatenate(F)); np.save(a.out + '_agent.npy', np.concatenate(A))
    np.save(a.out + '_valid.npy', np.concatenate(V)); np.save(a.out + '_y.npy', np.concatenate(Y).astype(np.float32))
    s = np.concatenate(S)
    pd.DataFrame({'variant': sid, 'win': win, 'ent': s[:, 0], 'maxr': s[:, 1]}).to_parquet(a.out + '.parquet')
    print('windows', len(sid))


if __name__ == '__main__':
    main()
