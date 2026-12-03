"""Stage 1 / Milestone 1 (user 11-20): Spatial Focus Discrepancy -- attribution extraction.  Inference only, no training.

Model: DET Full-64 seed 0 (um_d3_D3_FULL_N64, last ckpt), the model of the D3 / D3T studies.  Data: BPT_test, GT boxes, arm A
(the same windows / box order as the dump rows_detd3_D3_FULL_N64_test; every sample's re-computed scores are checked against it).

What DET is (Deterministic_Base_Model/model.py): input = 3 frames + every object's GT box; output = per object 8 future-step risk
scores (sigmoid).  Object o's score comes from (i) its own RoI-aligned box features through its own LSTM and (ii) one scalar gate
a_o = softmax over [ego, objects] (message_passing) that depends on the scene vector and on every object.  The GT risk box is an
input, so attribution is taken at the INPUT PIXELS (not on the RoI feature map, where it would sit inside the box by construction).

Sample = (scenario v, risk object o, target frame t): up to 4 target frames per risk record, evenly spaced over its frames.
Attribution target = mean pre-sigmoid LOGIT of o over its GT-risky steps (all 8 if none) -- logit, because held-out failures are
confident misses (score ~0.08) where the sigmoid gradient is small.
  (own box looked up by actor id in each frame; the 3-frame mean skips frames where o has no box)
  IG     Integrated Gradients, baseline = dataset-mean image (0 after normalisation), 16 steps, all 3 frames; map = sum_c |IG|
  CAMe   Grad-CAM on the ego (scene) backbone layer4, target frame;  CAMo  Grad-CAM on the object backbone layer4, target frame
  gate   a_o, its rank among the frame's objects, a_o / max other object's a
Features per map (target frame; IG also 3-frame mean with each frame's own boxes):
  RFR  mass inside o's box   OFR  mass inside other objects' boxes (not o's)   BGR  1 - RFR - OFR  (BFR of the plan = OFR + BGR)
  SFD  |centroid(map) - centre(box)| / image diagonal          NH  entropy / log(#pixels)
  area box area / image (RFR control: uniform attribution gives RFR = area);  lift = RFR / area
  IG steps check (2 scenarios, 30 samples): 16 vs 64 steps, Spearman RFR .987 / OFR .996 / SFD .995 / NH .982 / lift .954 -> 16 used
  all-frame pass (11-20, user: GIF per scenario over time): SFD_PER_REC=0 SFD_SKIP_PLANNED=1 SFD_DIR=out/d3h/sfd_all
    python sfd_attr.py [--limit N]   -> out/d3h/sfd/attr.parquet (+ maps.npz: IG 32x80, CAMs 8x20 per sample)"""
import argparse
import glob
import os
import sys
import time

os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from capability import P1
from diversity import OUT

sys.path.insert(0, '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/six_layer/riskbench/phase1')
os.environ.setdefault('UM_NUM_BOX', '40')
import p1_common as P                      # noqa: E402
from p1_dump import Variants               # noqa: E402

ROOT = '/media/hcis-s25/data/wang/RiskBench/subset_probe_mcr/BPT_test/test'
MODEL = 'um_d3_D3_FULL_N64'
SD = os.environ.get('SFD_DIR', os.path.join(OUT, 'd3h', 'sfd'))
STEPS, SB, PER_REC = int(os.environ.get('SFD_STEPS', 16)), int(os.environ.get('SFD_SB', 2)), int(os.environ.get('SFD_PER_REC', 4))
SKIP = os.environ.get('SFD_SKIP_PLANNED', '')   # 11-20 all-frame pass (SFD_PER_REC=0): skip the first pass's planned <= 4 frames per record
H, W = 256, 640


def samples():
    fs = sorted(glob.glob(os.path.join(P1, 'rows_detd3_D3_FULL_N64_test', 'chunk_*.parquet')))
    x = pd.concat([pd.read_parquet(f) for f in fs])
    x = x[(x.risk == 1) & (x.matched == 1) & (x.slot >= 0)].copy()
    out = []
    for (v, o), g in x.groupby(['variant', 'obj_id']):
        g = g.sort_values('frame')
        out.append(g if PER_REC == 0 else g.iloc[np.unique(np.linspace(0, len(g) - 1, min(PER_REC, len(g))).round().astype(int))])
    S = pd.concat(out)
    if SKIP:
        k = pd.concat([g.sort_values('frame').iloc[np.unique(np.linspace(0, len(g) - 1, min(4, len(g))).round().astype(int))]
                       for _, g in x.groupby(['variant', 'obj_id'])])[['variant', 'frame', 'obj_id']]
        S = S.merge(k.assign(_s=1), on=['variant', 'frame', 'obj_id'], how='left')
        S = S[S._s.isna()].drop(columns='_s')
    return S


def feats(A, own, others):
    """A (h, w) >= 0 map on the image grid (H, W after upsampling); own [x1,y1,x2,y2]; others list of boxes."""
    A = A / max(A.sum(), 1e-12)
    yy, xx = np.mgrid[0:A.shape[0], 0:A.shape[1]]
    sy, sx = A.shape[0] / H, A.shape[1] / W

    def box(b):
        m = np.zeros(A.shape, bool)
        x1, y1, x2, y2 = [int(round(c)) for c in (max(b[0], 0) * sx, max(b[1], 0) * sy, min(b[2], W) * sx, min(b[3], H) * sy)]
        m[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)] = True
        return m
    mo = box(own)
    mx = np.zeros(A.shape, bool)
    for b in others:
        mx |= box(b)
    mx &= ~mo
    rfr, ofr = float(A[mo].sum()), float(A[mx].sum())
    cy, cx = float((A * yy).sum()) / sy, float((A * xx).sum()) / sx
    bx, by = (own[0] + own[2]) / 2, (own[1] + own[3]) / 2
    area = float(mo.mean())
    return dict(RFR=rfr, OFR=ofr, BGR=1 - rfr - ofr, SFD=float(np.hypot(cx - bx, cy - by) / np.hypot(W, H)),
                NH=float(-(A * np.log(A + 1e-12)).sum() / np.log(A.size)), area=area, lift=rfr / max(area, 1e-6),
                oarea=float(mx.mean()))


class Net:
    """differentiable DET forward on a batch of 3-frame windows, capturing logits, gate and layer4 activations"""

    def __init__(self, m):
        self.m, self.cap = m, {}
        m.score_head.register_forward_hook(lambda mod, i, o: self.cap.__setitem__('logit', o))
        mp = m.message_passing

        def mp_wrap(*a, **k):
            f, attn = mp(*a, **k)
            self.cap['attn'] = attn
            return f, attn
        m.message_passing = mp_wrap

    def __call__(self, imgs, boxes, keep=False):
        """imgs (S*3, 3, H, W) requires grad; boxes: list of 3 tensors (n, 4) shared by every window"""
        m = self.m
        ego = m.backbone.features(imgs, torch.ones_like(imgs))
        obj = m.object_backbone.backbone(imgs)[0]
        if keep:
            ego.retain_grad(); obj.retain_grad(); self.cap['ego'], self.cap['obj'] = ego, obj
        S = imgs.shape[0] // 3
        win = [[3 * s, 3 * s + 1, 3 * s + 2] for s in range(S)]
        out = P.head.__wrapped__(m, ego, obj, win, [boxes] * S, imgs.device)
        return out['score_H8'], self.cap['logit']


def run(limit=0):
    os.makedirs(SD, exist_ok=True)
    dev = 'cuda'
    if os.environ.get('P1_MEMFRAC'):
        torch.cuda.set_per_process_memory_fraction(float(os.environ['P1_MEMFRAC']))
    S = samples()
    keys = sorted(S.variant.unique())
    if limit:
        keys = keys[:limit]
    m, _ = P.load_model(MODEL, dev)
    for p in m.parameters():
        p.requires_grad_(False)
    net = Net(m)
    print('samples', len(S[S.variant.isin(keys)]), 'variants', len(keys), flush=True)
    t0 = time.time()
    CH = 50
    for c in range(0, len(keys), CH):
        fo = os.path.join(SD, 'attr_%04d.parquet' % (c // CH))
        if os.path.exists(fo):
            continue
        rows, maps = [], {k: [] for k in ('ig', 'came', 'camo')}
        ds = Variants(ROOT, keys[c:c + CH], 'rb_s1', need_det=False)
        for i in range(len(ds)):
            v = ds[i]
            st = {s: j for j, s in enumerate(v['stems'])}
            for _, r in S[S.variant == v['key']].iterrows():
                t = st[r.frame]
                w = [t - 2, t - 1, t]
                og = [P.order_gt(v['gt'][f], 'A', v['key'], 0, v['stems'][f]) for f in w]
                bx = [torch.tensor([o[2] for o in g], dtype=torch.float32, device=dev).reshape(-1, 4) for g in og]
                pi = int(r.slot)
                gsteps = [k for k in range(8) if r['g%d' % k] == 1] or list(range(8))
                x = v['imgs'][w].to(dev)
                # gradient at the input (alpha = 1): check vs dump, Grad-CAM, gate
                xi = x.clone().requires_grad_(True)
                sc, lg = net(xi, bx, keep=True)
                attn = net.cap['attn'].reshape(1, -1)[0, 1:].detach().cpu().numpy()     # objects' gates (ego slot dropped)
                f1 = lg[0, pi, gsteps].mean()
                f1.backward()
                ge, go = net.cap['ego'], net.cap['obj']
                came = F.relu((ge.grad[2].mean((1, 2), keepdim=True) * ge[2]).sum(0)).detach().cpu().numpy()
                camo = F.relu((go.grad[2].mean((1, 2), keepdim=True) * go[2]).sum(0)).detach().cpu().numpy()
                dmax = float(np.abs(sc[0, pi].detach().cpu().numpy() - r[['s%d' % k for k in range(8)]].to_numpy(float)).max())
                # Integrated Gradients (baseline 0 = mean image)
                gsum = torch.zeros_like(x)
                al = (torch.arange(STEPS, device=dev, dtype=torch.float32) + 0.5) / STEPS
                for s in range(0, STEPS, SB):
                    a = al[s:s + SB]
                    xs = (a.view(-1, 1, 1, 1, 1) * x.unsqueeze(0)).reshape(-1, 3, H, W).requires_grad_(True)
                    _, lgs = net(xs, bx)
                    lgs[:, pi, gsteps].mean(1).sum().backward()
                    gsum += xs.grad.reshape(len(a), 3, 3, H, W).sum(0)
                ig = (x * gsum / STEPS)
                with torch.no_grad():
                    _, lb = net(torch.zeros_like(x), bx)
                    f0 = float(lb[0, pi, gsteps].mean())
                A = ig.abs().sum(1).cpu().numpy()                     # (3, H, W)
                oid = int(r.obj_id)
                assert og[2][pi][1] == oid, (v['key'], r.frame, pi, og[2][pi][1], oid)
                own = [next((o[2] for o in og[k] if o[1] == oid), None) for k in range(3)]   # by id: slots shift between frames
                oth = [[o[2] for o in og[k] if o[1] != oid] for k in range(3)]
                n = len(og[2])
                a_o = float(attn[pi])
                ao = np.delete(attn[:n], pi)
                row = dict(variant=v['key'], frame=r.frame, obj_id=int(r.obj_id), slot=pi, n_obj=n, gt_cat=r.gt_cat,
                           risk_iou=float(r.risk_iou), covered=float(r.covered), smax=float(r[['s%d' % k for k in range(8)]].max()),
                           pred_vol=int(r.pred_vol), gt_vol=int(r.gt_vol), logit=float(f1), logit0=f0,
                           ig_sum=float(ig.sum()), ig_complete=float(ig.sum()) / (float(f1) - f0) if abs(float(f1) - f0) > 1e-6 else np.nan,
                           dump_maxdiff=dmax, gate=a_o, gate_rank=int((ao > a_o).sum()) + 1,
                           gate_ratio=a_o / float(ao.max()) if len(ao) else np.nan,
                           top1=int(len(ao) == 0 or a_o >= ao.max()))
                for k, vv in feats(A[2], own[2], oth[2]).items():
                    row['ig_' + k] = vv
                f3 = [feats(A[k], own[k], oth[k]) for k in range(3) if own[k] is not None]   # frames where o is visible
                for k in f3[0]:
                    row['ig3_' + k] = float(np.mean([f[k] for f in f3]))
                for nm, cm in (('came', came), ('camo', camo)):
                    up = F.interpolate(torch.tensor(cm)[None, None], size=(H, W), mode='bilinear', align_corners=False)[0, 0].numpy()
                    for k, vv in feats(np.maximum(up, 0), own[2], oth[2]).items():
                        row[nm + '_' + k] = vv
                rows.append(row)
                maps['ig'].append(F.adaptive_avg_pool2d(torch.tensor(A[2])[None], (32, 80))[0].numpy().astype(np.float16))
                maps['came'].append(came.astype(np.float16)); maps['camo'].append(camo.astype(np.float16))
        np.savez(fo[:-8] + '.maps.npz', **{k: np.stack(vv) if vv else np.zeros((0,)) for k, vv in maps.items()})
        pd.DataFrame(rows).to_parquet(fo + '.tmp', index=False)
        os.replace(fo + '.tmp', fo)
        d = pd.DataFrame(rows)
        print('  %d/%d variants  samples %d  %.1f min  dump maxdiff %.2e  IG completeness median %.2f' % (
            min(c + CH, len(keys)), len(keys), len(rows), (time.time() - t0) / 60, d.dump_maxdiff.max() if len(d) else 0,
            d.ig_complete.median() if len(d) else 0), flush=True)
    fs = sorted(glob.glob(os.path.join(SD, 'attr_*.parquet')))
    pd.concat([pd.read_parquet(f) for f in fs]).to_parquet(os.path.join(SD, 'attr.parquet'), index=False)
    print('done', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    run(ap.parse_args().limit)
