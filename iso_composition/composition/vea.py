"""Visual Evidence Attribution for the V-JEPA risk models of /iso/selr (user 11-29: "look at what averages cannot show").
Runs in the vjepa env.  For a FIXED sample of test (window, risk object) pairs, covering every test composition (K per composition), and for every model:
 - attribution on the scene map (B,16,40,D) that sits between the V-JEPA encoder and the object decoder: relu(grad x activation) of the object's
   mean GT-risky-step logit, normalised to mass 1; mass inside the object's own box / other objects' boxes / a 1-cell ring around the own box / background,
   own-box area fraction (so box size is not mistaken for attention), concentration (mass of the top 5 % cells);
 - counterfactual logit changes on the same model (negative = the prediction relied on it): geometry removed (box-track geometry input zeroed),
   all spatial content removed (scene := its spatial mean), own-box cells replaced by the mean, background cells replaced by the mean;
 - outcome: tube IoU at 0.5 of the object's 8-step tube, mean probability on the GT-risky steps.
    python vea.py <run> [<run> ...]    -> out/vea/<run>.parquet  (samples fixed in out/vea/samples.json, built on first use)"""
import json, os, random, sys
import numpy as np, pandas as pd, torch, torch.nn.functional as Fn
from torchvision.ops import roi_align
HERE = '/media/hcis-s25/data/wang/RiskBench/Brake/vjepa_risk'
CMP = '/media/hcis-s25/data/wang/RiskBench/Brake/iso34504_tags/composition'
OUT = CMP + '/out/vea/'
TE = '/media/hcis-s25/data/wang/RiskBench/subset_probe_mcr/BPT_test/test/'
sys.path.insert(0, HERE)
from vjrisk.data import RiskWindows
from vjrisk.encoder import frames_to_clip
from vjrisk.model import pad_trackers
K = int(os.environ.get('VEA_K', 10))


def samples(ds):
    f = OUT + 'samples.json'
    if os.path.exists(f):
        return json.load(open(f))
    cm = json.load(open(OUT + 'comp_map.json'))['map']
    cand = {}
    for i in range(len(ds)):
        v = ds.scenario_id_list[i]
        if v not in cm:
            continue
        iv = np.load(ds.risk_interval_H8_list[i], allow_pickle=True).item()
        for key, vals in iv.items():
            c = cm[v].get(str(int(key)))
            if c is not None and float(np.asarray(vals).sum()) > 0:
                cand.setdefault(c, []).append((i, int(key), v))
    rng, out = random.Random(0), []
    for c, L in sorted(cand.items()):
        rng.shuffle(L)
        per, n = {}, 0
        for i, r, v in L:
            if per.get(v, 0) >= 3:
                continue
            per[v] = per.get(v, 0) + 1
            out.append(dict(i=i, obj=r, comp=c, variant=v)); n += 1
            if n >= K:
                break
    json.dump(out, open(f, 'w'))
    print('samples', len(out), 'compositions', len(cand), flush=True)
    return out


def load(run):
    import importlib.util
    sp = importlib.util.spec_from_file_location('vj_train', HERE + '/train.py'); tr = importlib.util.module_from_spec(sp); sys.modules['vj_train'] = tr; sp.loader.exec_module(tr)
    build_model, load_ckpt = tr.build_model, tr.load_ckpt
    import glob, re
    fs = glob.glob(os.path.join(HERE, 'runs', run, 'step*.pt'))
    path = max(fs, key=lambda f: int(re.search(r'step(\d+)\.pt', f).group(1)))
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = build_model(ck['cfg']); load_ckpt(path, m); return m.cuda().eval()


def down(m, scene, boxes, valid, geo_zero=False):
    B, h, w, D = scene.shape
    T, N = boxes.shape[1], m.num_box
    last = boxes[:, -1]
    rois = torch.cat([torch.arange(B, device=last.device, dtype=last.dtype).repeat_interleave(N)[:, None], last.reshape(-1, 4)], 1)
    fm = scene.permute(0, 3, 1, 2).contiguous()
    o = roi_align(fm, rois.to(fm.dtype), (m.roi, m.roi), spatial_scale=1 / 16, sampling_ratio=2, aligned=True)
    o = m.obj_roi(o.flatten(1)).reshape(B, N, -1)
    geo = (boxes / boxes.new_tensor([640, 256, 640, 256])).permute(0, 2, 1, 3).reshape(B, N, T * 4)
    if geo_zero:
        geo = torch.zeros_like(geo)
    obj = m.obj_norm(o + m.obj_geo(geo.to(o.dtype)))
    s = scene.reshape(B, h * w, -1) + m.scene_pos
    g = m.glob(s.mean(1, keepdim=True))
    q = m.decoder(obj + g, torch.cat([g, s], 1), valid)
    return m.head(q).squeeze(-1).float()


def cells(b):                                   # pixel box -> boolean (16, 40) mask of the cells it overlaps
    mk = torch.zeros(16, 40, dtype=torch.bool)
    x1, y1, x2, y2 = [float(t) for t in b]
    if x2 <= x1 or y2 <= y1:
        return mk
    mk[max(0, int(y1 // 16)):min(16, int(np.ceil(y2 / 16))), max(0, int(x1 // 16)):min(40, int(np.ceil(x2 / 16)))] = True
    return mk


@torch.no_grad()
def scene_of(m, x):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        tok = m.encode(frames_to_clip(x))
        z = tok.reshape(x.shape[0], -1, 16, 40, tok.shape[-1])
        return m.temporal(z)


def run_model(run, ds, S):
    m = load(run); rows = []
    by = {}
    for s in S:
        by.setdefault(s['i'], []).append(s)
    for n_, (i, L) in enumerate(sorted(by.items())):
        d = ds[i]
        x = d['front_imgs'][None].cuda()
        bx = [[b[..., :4] for b in d['all_objs_bbs']]]
        boxes = pad_trackers(bx, m.num_box, x.device)
        last = boxes[:, -1]
        valid = (last[..., 2] + last[..., 3]) != 0
        scene0 = scene_of(m, x).detach()
        ids = [int(t) for t in d['all_objs_id'][-1]]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            sc = scene0.clone().requires_grad_(True)
            lg = down(m, sc, boxes, valid)
            if n_ == 0:                          # the replica must equal the model's own forward
                ref = m(x, bx, return_logits=True)['logits']
                assert (ref - lg).abs().max() < 0.05, float((ref - lg).abs().max())
            with torch.no_grad():
                l_geo = down(m, scene0, boxes, valid, geo_zero=True)
                mean = scene0.mean((1, 2), keepdim=True).expand_as(scene0)
                l_vis = down(m, mean, boxes, valid)
                allb = torch.zeros(16, 40, dtype=torch.bool)
                for k in range(min(len(ids), m.num_box)):
                    allb |= cells(last[0, k].cpu())
                sb = scene0.clone(); sb[0][~allb.cuda()] = mean[0][~allb.cuda()]
                l_bg = down(m, sb, boxes, valid)
        for s in L:
            rid = d['risk_id']; k = rid.index(s['obj']) if s['obj'] in rid else None
            if k is None or s['obj'] not in ids:
                continue
            n = ids.index(s['obj'])
            if n >= m.num_box:
                continue
            gt = (d['risk_interval_H8'][k] > 0).float().cuda()
            if gt.sum() == 0:
                continue
            with torch.autocast('cuda', dtype=torch.bfloat16):
                t = (lg[0, n] * gt).sum() / gt.sum()
                g, = torch.autograd.grad(t, sc, retain_graph=True)
            A = torch.relu((g * sc.detach()).sum(-1))[0].float().cpu()
            own = cells(last[0, n].cpu())
            oth = torch.zeros_like(own)
            for kk in range(min(len(ids), m.num_box)):
                if kk != n:
                    oth |= cells(last[0, kk].cpu())
            ring = Fn.max_pool2d(own[None, None].float(), 3, 1, 1)[0, 0] > 0
            tot = float(A.sum())
            sh = lambda mk: float(A[mk].sum() / tot) if tot > 0 else float('nan')
            own_only, oth_only = own, oth & ~own
            ring_only = ring & ~own & ~oth
            bg = ~(own | oth | ring)
            with torch.autocast('cuda', dtype=torch.bfloat16), torch.no_grad():
                sown = scene0.clone(); sown[0][own.cuda()] = mean[0][own.cuda()]
                l_own = down(m, sown, boxes, valid)
            def tl(l):
                return float((l[0, n] * gt).sum() / gt.sum())
            p = torch.sigmoid(lg[0, n].detach()).float(); pred = (p > 0.5); gtb = gt > 0
            inter = float((pred & gtb).sum()); uni = float((pred | gtb).sum())
            top = torch.topk(A.flatten(), max(1, int(0.05 * A.numel()))).values.sum() / A.sum() if tot > 0 else torch.tensor(float('nan'))
            rows.append(dict(run=run, i=i, variant=s['variant'], obj=s['obj'], comp=s['comp'], own=sh(own_only), other=sh(oth_only), ring=sh(ring_only),
                             bg=sh(bg), own_area=float(own.float().mean()), conc_top5=float(top), logit=tl(lg.detach()), d_geo=tl(l_geo) - tl(lg.detach()),
                             d_vis=tl(l_vis) - tl(lg.detach()), d_own=tl(l_own) - tl(lg.detach()), d_bg=tl(l_bg) - tl(lg.detach()),
                             tube_iou=inter / uni if uni else 0.0, p_gt=float(p[gtb].mean())))
        if n_ % 50 == 0:
            print(run, n_, len(by), flush=True)
    df = pd.DataFrame(rows); df.to_parquet(OUT + run + '.parquet'); print('saved', run, len(df), flush=True)
    del m; torch.cuda.empty_cache()


if __name__ == '__main__':
    ds = RiskWindows(TE); S = samples(ds)
    for r in sys.argv[1:]:
        if not os.path.exists(OUT + r + '.parquet'):
            run_model(r, ds, S)
