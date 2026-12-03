"""Per-window scores for the ISO-aware data-selection experiment (composition/sel_*.py, user 11-27).
Pool = every window of <root> (the CC_FULL train root: all 64-composition risk clips + non-interactive clips; the test root is never read).
  --mode feat           frozen pretrained V-JEPA 2.1 ViT-B (no fine-tuning): feature = mean of the encoder tokens (768-d), L2-normalised
                        -> used by K-center greedy and Herding
  --mode proxy --ckpt   a proxy model (vitb_lora trained on the seed's random start set L0):
                        entropy  = mean binary entropy of the predicted risk probability over valid objects x 8 steps   (Uncertainty)
                        loss     = the training loss (risk_tube_loss, the same as every run) of this window             (Loss-based)
                        grad     = || dL/d(head weight, bias) ||_2, the last layer's per-window gradient (GraNd-style)   (Gradient-based)
Out: <out>.parquet  (variant, win = window index in the clip, + the scores) and for feat <out>_feat.npy (float16, same row order).
    python sel_score.py --root .../CC_FULL/train/ --mode feat --out .../out/sel/feat
    python sel_score.py --root .../CC_FULL/train/ --mode proxy --ckpt runs/SELP_s0/step2000.pt --out .../out/sel/proxy_s0
  --save_feat (proxy mode, round 2+ of the selection experiment, user 11-28): also save the scoring model's OWN encoder feature (mean of
                        its LoRA-adapted tokens, L2-normalised) as <out>_feat.npy -> K-center / Herding with the previous round's model"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train import build_model, load_cfg, load_ckpt
from vjrisk.data import RiskWindows, collate
from vjrisk.encoder import frames_to_clip
from vjrisk.loss import risk_tube_loss

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--mode', choices=['feat', 'proxy'], required=True)
    ap.add_argument('--ckpt')
    ap.add_argument('--out', required=True)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--save_feat', action='store_true')
    a = ap.parse_args()
    cfg = load_cfg(os.path.join(HERE, 'configs', 'vitb_frozen.yaml' if a.mode == 'feat' else 'vitb_lora.yaml'))
    model = build_model(cfg).cuda().eval()
    if a.mode == 'proxy':
        load_ckpt(a.ckpt, model)
    ds = RiskWindows(a.root)
    sid = ds.scenario_id_list
    win, seen = [], {}
    for s in sid:                                   # windows are enumerated clip by clip in frame order
        win.append(seen.get(s, 0))
        seen[s] = win[-1] + 1
    dl = DataLoader(ds, batch_size=a.bs, shuffle=False, num_workers=a.workers, collate_fn=collate, pin_memory=True)
    nb = model.num_box
    cap = {}
    model.head.register_forward_hook(lambda m, i, o: cap.__setitem__('q', i[0]))
    if a.save_feat:
        model.encoder.register_forward_hook(lambda m, i, o: cap.__setitem__('tok', o))
    feats, rows = [], []
    for batch in dl:
        x = batch['front_imgs'].cuda(non_blocking=True)
        trk = [[t.cuda() for t in tt] for tt in batch['all_objs_bbs']]
        if a.mode == 'feat':
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                tok = model.encoder(frames_to_clip(x))
            f = torch.nn.functional.normalize(tok.float().mean(1), dim=1)
            feats.append(f.half().cpu().numpy())
            continue
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(x, trk, return_logits=True)
        if a.save_feat:
            feats.append(torch.nn.functional.normalize(cap['tok'].float().mean(1), dim=1).half().cpu().numpy())
        q = cap['q'].float()                                        # (B, N, K, D) head input
        logit = out['logits'].detach().float().requires_grad_(True)   # grad w.r.t. the logits only, then chain to the head analytically
        B, N, K = logit.shape
        boxes_valid = torch.stack([torch.tensor([(len(b[-1]) > j) for j in range(N)]) for b in batch['all_objs_bbs']]).to(logit.device)
        score = torch.sigmoid(logit) * boxes_valid[..., None].float()
        per = []
        for i in range(B):
            one = {k: [v[i]] for k, v in batch.items() if k != 'front_imgs'}
            per.append(risk_tube_loss(score[i:i + 1], one, nb))
        per = torch.stack(per)
        g, = torch.autograd.grad(per.sum(), logit)                   # per-window dL/dlogit (losses are separable)
        gw = torch.einsum('bnk,bnkd->bd', g, q)                      # dL/dW_head (D) per window
        gb = g.sum((1, 2))
        grad = torch.sqrt((gw ** 2).sum(1) + gb ** 2)
        p = torch.sigmoid(logit.detach()).clamp(1e-6, 1 - 1e-6)
        h = -(p * p.log() + (1 - p) * (1 - p).log())
        m = boxes_valid[..., None].float().expand_as(h)
        ent = (h * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1)
        rows.append(np.stack([ent.cpu().numpy(), per.detach().cpu().numpy(), grad.cpu().numpy()], 1))
    df = pd.DataFrame({'variant': sid, 'win': win})
    if a.mode == 'feat' or a.save_feat:
        np.save(a.out + '_feat.npy', np.concatenate(feats))
    if a.mode == 'proxy':
        r = np.concatenate(rows)
        df['entropy'], df['loss'], df['grad'] = r[:, 0], r[:, 1], r[:, 2]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_parquet(a.out + '.parquet')
    print('windows', len(df))


if __name__ == '__main__':
    main()
