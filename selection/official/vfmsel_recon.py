"""VFMSEL reconstruction: Keser, Simsek, Karacor, Knoll, "Subset Selection for Autonomous Driving Datasets via Fine-Tuning Vision
Foundation Models" (IEEE IV 2025).  NO official code exists -> 'Faithful Adaptation (reconstructed from paper)'.
Every choice the paper does not state is marked  # NOT STATED  here and listed in README_vfmsel.md.

Pipeline (paper Sec. III-B)
  stage 1  contrastive fine-tuning of the image encoder f_theta (Eq. 1-4): k stochastic views per sample, cosine InfoNCE across samples
  stage 2  e_i = f(x_i)/|f(x_i)| (Eq. 5) -> DBSCAN(eps, minPts) (Eq. 6) -> per cluster keep top floor(alpha |C_j|) closest to the centroid
           mu_j (Eq. 7, cosine)                         one-shot, label-free.

Our adaptation (foundation model = V-JEPA 2.1 ViT-B/16 of vjepa_risk, selection unit = scenario)
  * sample x_i  = a 3-frame window (the encoder's native input, same as the risk model); `unit='frame'` = one frame repeated 3x (paper-like image).
  * f_theta     = V-JEPA encoder tokens, mean-pooled over (time, h, w) -> R^768.  No projection head (Eq. 3: z = f_theta(v) directly).
  * fine-tuning = LoRA r16 alpha32 on attn.qkv/attn.proj (vjrisk/lora.py, identical to configs/vitb_lora.yaml).  Weights saved in lora.pt.
  * scenario embedding = mean of its window embeddings, re-normalised.  rank() clusters scenarios and returns an ORDER whose prefixes are the
    per-cluster proportional allocation of Eq. 7 (see rank.__doc__).

Usage
  python vfmsel_recon.py finetune --out DIR [--epochs 10 --batch 32 ...]    # writes DIR/lora.pt, DIR/embeddings.npz, DIR/config.json
  python vfmsel_recon.py embed    --out DIR [--lora DIR/lora.pt]            # embeddings only (lora omitted = frozen pretrained: 'w/o FT' arm)
  python vfmsel_recon.py smoke                                              # tiny CPU test (8 windows, 64x160) + synthetic DBSCAN/rank test
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time

import numpy as np

VJROOT = '/media/hcis-s25/data/wang/RiskBench/Brake/vjepa_risk'
POOL_JSON = '/media/hcis-s25/data/wang/RiskBench/Brake/iso34504_tags/composition/out/newsplit/pool.json'
POOL_ROOT = '/media/hcis-s25/data/wang/RiskBench/newsplit/POOL'
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # V-JEPA / data.py normalisation

# ============================================================== defaults (STATED = paper, NOT STATED = our choice; see README)
DEFAULTS = dict(
    k=2,                      # NOT STATED (Eq. 2 only says "k"): 2 views = SimCLR pair; Eq. 4 then has exactly one (j,l) pair per image
    tau=0.1,                  # NOT STATED: SimCLR uses 0.1-0.5 (0.1 best for large batch with cosine), OpenCLIP inits 0.07
    lr=1e-4, wd=0.05,         # NOT STATED: = lr_encoder / weight_decay of configs/vitb_lora.yaml (common LoRA lr 1e-4)
    warmup_frac=0.05,         # NOT STATED: short linear warm-up + cosine decay (SimCLR / OpenCLIP recipe)
    epochs=10, batch=32,      # NOT STATED: epoch = every scenario once (one random window of it); batch = images per step (in-batch negatives)
    lora_r=16, lora_alpha=32, lora_targets=('attn.qkv', 'attn.proj'),   # NOT STATED (paper: "fine-tune the encoder", scheme unknown): = risk-model LoRA
    denominator='paper',      # Eq. 4 as printed: sum over m != i  (positive excluded); 'infonce' = standard (m over all i, positive included)
    hflip=False,              # horizontal flip is NAMED by the paper but is DROPPED by default for driving (swaps left/right semantics)
    # augmentation strengths: NOT STATED -> SimCLR defaults
    jitter=(0.4, 0.4, 0.4, 0.1), p_jitter=0.8, p_gray=0.2, p_posterize=0.2, posterize_bits=(3, 4, 5), p_hflip=0.5,
    min_pts=5,                # NOT STATED: sklearn / Ester et al. default 4-5
    noise_frac=0.10,          # NOT STATED: how eps is set; ours = smallest eps leaving <= 10% DBSCAN noise
    noise_policy='drop',      # NOT STATED explicitly; Eq. 7's union is over clusters only -> noise is not selected (tail-fill only)
)


# ============================================================== views (Eq. 2)
class ViewMaker(object):
    """T(x): stochastic augmentation of one sample.  Operates on a float tensor window (T,3,H,W) in [0,1].
    The four augmentations the paper names (Fig. 2): grayscale, colour jitter, horizontal flip, posterize.
    The SAME random parameters are used for all frames of a window (a video view must be temporally consistent); different views draw
    different parameters.
    Validity for driving:  grayscale / colour jitter / posterize change appearance (colour, illumination, texture depth) but keep the
    geometry, so they are valid.  Horizontal flip is geometrically valid for a scene but swaps the left/right meaning (left- vs right-hand
    traffic, side of a cut-in / turn / junction arm, ego-side of an oncoming vehicle), i.e. it maps a scenario to a *different* scenario in the
    left/right-semantic space; treating flipped views as positives would erase exactly the distinctions a scenario-diversity selector needs.
    -> OFF by default (hflip=False), switchable with --hflip for a faithful-to-the-letter run.
    NOT STATED: strengths / probabilities (SimCLR defaults), and whether T composes or picks one (we compose independently).
    No crops / blur / cutout: not named by the paper (and crops change the object scale cue)."""

    def __init__(self, jitter=DEFAULTS['jitter'], p_jitter=DEFAULTS['p_jitter'], p_gray=DEFAULTS['p_gray'],
                 p_posterize=DEFAULTS['p_posterize'], posterize_bits=DEFAULTS['posterize_bits'], hflip=DEFAULTS['hflip'],
                 p_hflip=DEFAULTS['p_hflip']):
        self.jitter, self.p_jitter, self.p_gray, self.p_post = jitter, p_jitter, p_gray, p_posterize
        self.bits, self.hflip, self.p_hflip = posterize_bits, hflip, p_hflip

    def __call__(self, x, rng):
        import torch
        import torchvision.transforms.v2.functional as F
        b, c, s, h = self.jitter
        if rng.random_sample() < self.p_jitter:
            ops = [0, 1, 2, 3]
            rng.shuffle(ops)
            fb, fc, fs, fh = (rng.uniform(1 - b, 1 + b), rng.uniform(1 - c, 1 + c), rng.uniform(1 - s, 1 + s), rng.uniform(-h, h))
            for o in ops:
                if o == 0:
                    x = F.adjust_brightness(x, fb)
                elif o == 1:
                    x = F.adjust_contrast(x, fc)
                elif o == 2:
                    x = F.adjust_saturation(x, fs)
                else:
                    x = F.adjust_hue(x, fh)
        if rng.random_sample() < self.p_post:
            bits = int(rng.choice(list(self.bits)))
            x = F.posterize((x.clamp(0, 1) * 255).round().to(torch.uint8), bits).float() / 255.
        if rng.random_sample() < self.p_gray:
            x = F.rgb_to_grayscale(x, num_output_channels=3)
        if self.hflip and rng.random_sample() < self.p_hflip:
            x = x.flip(-1)
        return x.clamp(0, 1)


# ============================================================== data
def scenario_frames(name, split='train', root=POOL_ROOT):
    return sorted(glob.glob(os.path.join(root, split, name, 'rgb_front', '*.jpg')))


def window_paths(frames, n_windows=None):
    """3 consecutive frames per window, stride 1: window i = frames[i:i+3].  n_windows (pool.json 'windows') caps the count.
    Caveat: pool.json defines the exact window->frame offset inside the original dataloader; we take the first windows (embedding of a scenario
    is a mean over its windows, so an offset of a few frames changes it negligibly)."""
    n = max(1, len(frames) - 2)
    if n_windows:
        n = min(n, int(n_windows))
    return [frames[i:i + 3] if len(frames) >= 3 else (frames + [frames[-1]] * 3)[:3] for i in range(n)]


def load_window(paths, hw, unit='window'):
    """-> float tensor (3,3,H,W) in [0,1]; unit='frame': the (middle) frame repeated 3x (paper-like single image)."""
    import torch
    from PIL import Image
    if unit == 'frame':
        paths = [paths[len(paths) // 2]] * 3
    fr = []
    for p in paths:
        im = Image.open(p).convert('RGB')
        if im.size != (hw[1], hw[0]):
            im = im.resize((hw[1], hw[0]), Image.BILINEAR)
        fr.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.)
    return torch.stack(fr)


def normalise(x):
    import torch
    m = torch.tensor(IMNET_MEAN, device=x.device, dtype=x.dtype).view(1, 1, 3, 1, 1)
    s = torch.tensor(IMNET_STD, device=x.device, dtype=x.dtype).view(1, 1, 3, 1, 1)
    return (x - m) / s


# ============================================================== encoder f_theta (Eq. 1) + LoRA
def build_f(img_hw=(256, 640), lora=True, r=DEFAULTS['lora_r'], alpha=DEFAULTS['lora_alpha'], targets=DEFAULTS['lora_targets'],
            grad_ckpt=False, backbone='vjepa2_1_vit_base_384', lora_path=None, pretrained=True):
    """V-JEPA 2.1 ViT-B encoder (same builder as the risk model); LoRA on attention qkv/proj as in configs/vitb_lora.yaml.
    Everything else frozen.  lora=False -> frozen pretrained encoder (configs/vitb_frozen.yaml, the 'w/o FT' arm)."""
    import torch
    if VJROOT not in sys.path:
        sys.path.insert(0, VJROOT)
    from vjrisk.encoder import build_encoder
    from vjrisk.lora import apply_lora
    enc, _ = build_encoder(backbone, tuple(img_hw), 'interpolate', grad_ckpt and lora, pretrained)
    for p in enc.parameters():
        p.requires_grad = False
    names = apply_lora(enc, tuple(targets), r, alpha) if lora else []
    if lora_path:
        sd = torch.load(lora_path, map_location='cpu')
        res = enc.load_state_dict(sd, strict=False)
        assert not res.unexpected_keys, res.unexpected_keys
    return enc, names


def encode(enc, x):
    """x (B,3,3,H,W) ImageNet-normalised -> (B, 768) mean-pooled token embedding (NOT yet L2-normalised)."""
    if VJROOT not in sys.path:
        sys.path.insert(0, VJROOT)
    from vjrisk.encoder import frames_to_clip
    tok = enc(frames_to_clip(x))              # (B, T'*h*w, C)
    return tok.float().mean(1)


def lora_state(enc):
    return {k: v.detach().cpu() for k, v in enc.state_dict().items() if 'lora_' in k}


# ============================================================== loss (Eq. 4)
def multiview_infonce(z, tau=DEFAULTS['tau'], denominator=DEFAULTS['denominator']):
    """z (B, k, d): embeddings of k views of B distinct images.
    L = - sum_i sum_j sum_{l>j} log [ exp(cos(z_i^j, z_i^l)/tau) / sum_{m != i} exp(cos(z_i^j, z_m^l)/tau) ]            (Eq. 4 as printed)
    denominator='paper'  : m != i exactly as printed (positive not in the denominator).
    denominator='infonce': m over all images incl. i (standard InfoNCE / NT-Xent one-direction).
    Returned value is the MEAN over (i, j<l) pairs instead of the sum (only a constant factor B*k(k-1)/2; keeps lr independent of batch / k)."""
    import torch
    import torch.nn.functional as F
    B, k, _ = z.shape
    zn = F.normalize(z.float(), dim=-1)           # cosine similarity = dot of normalised vectors
    eye = torch.eye(B, dtype=torch.bool, device=z.device)
    tot, n = 0., 0
    for j in range(k):
        for l in range(j + 1, k):
            S = zn[:, j] @ zn[:, l].t() / tau     # S[i, m] = cos(z_i^j, z_m^l)/tau
            pos = S.diag()
            den = torch.logsumexp(S.masked_fill(eye, float('-inf')), 1) if denominator == 'paper' else torch.logsumexp(S, 1)
            tot = tot + (den - pos).mean()
            n += 1
    return tot / n


# ============================================================== stage 1: fine-tuning
class _Sampler(object):
    """one random window per scenario per epoch (distinct scenarios inside a batch -> no same-scenario false negatives; NOT STATED)"""

    def __init__(self, items, seed):
        self.items, self.rng = items, random.Random(seed)

    def epoch(self):
        idx = list(range(len(self.items)))
        self.rng.shuffle(idx)
        return [self.rng.choice(self.items[i]) for i in idx]


def finetune(window_items, out_dir=None, img_hw=(256, 640), unit='window', k=DEFAULTS['k'], tau=DEFAULTS['tau'], lr=DEFAULTS['lr'],
             wd=DEFAULTS['wd'], warmup_frac=DEFAULTS['warmup_frac'], epochs=DEFAULTS['epochs'], batch=DEFAULTS['batch'],
             lora_r=DEFAULTS['lora_r'], lora_alpha=DEFAULTS['lora_alpha'], denominator=DEFAULTS['denominator'], hflip=DEFAULTS['hflip'],
             device=None, max_steps=None, seed=0, grad_ckpt=True, bf16=None, fixed_views=False, log=print, enc=None):
    """Stage 1.  window_items: list (one per scenario/image) of lists of candidate samples; a sample is a list of 3 frame paths.
    Each step: B distinct scenarios -> one random window each -> k independent views each (ViewMaker) -> z = f_theta(view) -> Eq. 4.
    Optimiser AdamW(lr, wd) on LoRA params only, linear warm-up + cosine.  bf16 autocast on CUDA (fp32 on CPU).
    fixed_views=True (smoke test): draw the views once and re-use them, so the loss on the same data must go down.
    Returns (enc, losses).  If out_dir: writes lora.pt and train_log.json."""
    import torch
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    bf16 = (device == 'cuda') if bf16 is None else bf16
    torch.manual_seed(seed)
    if enc is None:
        enc, _ = build_f(img_hw, True, lora_r, lora_alpha, grad_ckpt=grad_ckpt and device == 'cuda')
    enc.to(device).train()
    params = [p for n, p in enc.named_parameters() if p.requires_grad]
    assert params and all('lora_' in n for n, p in enc.named_parameters() if p.requires_grad)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=(.9, .999))
    sampler = _Sampler(window_items, seed)
    steps_per_epoch = max(1, len(window_items) // batch)
    total = steps_per_epoch * epochs if max_steps is None else max_steps
    wu = max(1, int(warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / wu if s < wu else .5 * (1 + math.cos(math.pi * (s - wu) / max(1, total - wu))))
    vm = ViewMaker(hflip=hflip)
    rng = np.random.RandomState(seed)
    losses, step, cache = [], 0, None
    t0 = time.time()
    while step < total:
        samples = sampler.epoch()
        for b0 in range(0, max(1, len(samples) - batch + 1), batch):
            if step >= total:
                break
            if cache is None or not fixed_views:
                chunk = samples[b0:b0 + batch]
                base = [load_window(p, img_hw, unit) for p in chunk]
                cache = torch.stack([torch.stack([vm(x, rng) for _ in range(k)]) for x in base])   # (B, k, 3, 3, H, W)  Eq. 2
            views = cache.to(device)
            B = views.shape[0]
            flat = normalise(views.flatten(0, 1))
            with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                z = encode(enc, flat).reshape(B, k, -1)        # Eq. 3
            loss = multiview_infonce(z, tau, denominator)    # Eq. 4
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)      # NOT STATED (common): clip 1.0 as in the risk model
            opt.step()
            sched.step()
            losses.append(float(loss))
            step += 1
            if step % 10 == 0 or step == 1 or step == total:
                log('step %d/%d loss %.4f lr %.2e %.0fs' % (step, total, losses[-1], sched.get_last_lr()[0], time.time() - t0))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        torch.save(lora_state(enc), os.path.join(out_dir, 'lora.pt'))
        json.dump(dict(losses=losses), open(os.path.join(out_dir, 'train_log.json'), 'w'))
    return enc, losses


# ============================================================== embeddings (Eq. 5)
def _l2(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def extract_embeddings(enc, window_items, img_hw=(256, 640), unit='window', batch=16, device=None, bf16=None, log=print):
    """window_items: list (per scenario) of lists of 3-frame samples (ALL windows of the scenario).
    Returns per-scenario embedding (N,d) = L2-normalised mean of its L2-normalised window embeddings, and the per-window list.
    Eq. 5: e_i = f(x_i)/|f(x_i)|."""
    import torch
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    bf16 = (device == 'cuda') if bf16 is None else bf16
    enc.to(device).eval()
    per_win, scen = [], []
    with torch.no_grad():
        for si, items in enumerate(window_items):
            outs = []
            for b0 in range(0, len(items), batch):
                x = torch.stack([load_window(p, img_hw, unit) for p in items[b0:b0 + batch]]).to(device)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
                    outs.append(encode(enc, normalise(x)).float().cpu().numpy())
            w = _l2(np.concatenate(outs))
            per_win.append(w.astype(np.float32))
            scen.append(_l2(w.mean(0)))
            if si % 200 == 0:
                log('embed %d/%d' % (si, len(window_items)))
    return np.asarray(scen, dtype=np.float32), per_win


# ============================================================== stage 2: DBSCAN (Eq. 6) + proportional selection (Eq. 7)
def dbscan(E, eps, min_pts=DEFAULTS['min_pts']):
    """Eq. 6 on L2-normalised embeddings; euclidean radius eps (|e_p - e_q| <= eps); sklearn counts the point itself (as Eq. 6 does).
    Returns labels, -1 = noise ('outlier')."""
    from sklearn.cluster import DBSCAN
    return DBSCAN(eps=float(eps), min_samples=int(min_pts), metric='euclidean').fit_predict(E)


def eps_for_noise(E, min_pts=DEFAULTS['min_pts'], noise_frac=DEFAULTS['noise_frac'], iters=16):
    """NOT STATED in the paper.  Ours: the SMALLEST eps whose DBSCAN leaves <= noise_frac of the points as noise (bisection on (0, 2]; unit
    vectors have distance <= 2).  Smallest = finest clusters that still cover >= 90% of the pool, so the per-cluster proportional rule is
    not collapsed into a single giant cluster.  Independent of the budget (alpha only acts through the prefix length)."""
    lo, hi = 1e-4, 2.0
    for _ in range(iters):
        mid = .5 * (lo + hi)
        if (dbscan(E, mid, min_pts) == -1).mean() > noise_frac:
            lo = mid
        else:
            hi = mid
    return hi


def rank(embeddings, windows, labeled=(), B_windows=None, eps=None, min_pts=DEFAULTS['min_pts'], noise_frac=DEFAULTS['noise_frac'],
         noise_policy=DEFAULTS['noise_policy'], return_info=False):
    """Ordered UNLABELLED scenario indices; taking the prefix up to a window budget reproduces Eq. 7's per-cluster proportional allocation.

    embeddings (N,d) per-scenario embeddings (mean of window embeddings; re-normalised here), windows (N,) windows per scenario,
    labeled = indices already labelled (excluded; clustering runs on the unlabelled pool only), B_windows = budget (only used for the info /
    the nominal alpha = B_windows / sum(windows of the unlabelled pool); the ORDER does not depend on it).

    Construction.  DBSCAN on the unlabelled pool -> clusters C_j (noise label -1).  Inside C_j sort members by cosine to the centroid mu_j
    (Eq. 7) descending.  Let W_j = total windows of C_j and cum_r = windows of the first r+1 members.  Each member gets the key
        key = cum_r / W_j  in (0, 1]       (the fraction of the cluster consumed once that member is included)
    and the output order sorts all clustered scenarios by (key, -cosine).  A prefix thus equals { members with key <= f } for a common
    fraction f, i.e. every cluster is cut at the same fraction f of its size: the per-cluster proportional rule.  With one window per unit this is
    exactly Eq. 7: member r (0-based) is selected iff (r+1)/|C| <= alpha  <=>  r+1 <= floor(alpha |C|).  With unequal window counts the size
    |C_j| is measured in windows, because the budget is in windows (our adaptation).  The set {key <= alpha} is returned in info['paper_S']
    (the literal Eq. 7 S for alpha = B/W).
    Noise (NOT STATED; Eq. 7's union runs over clusters only):
      'drop'  : noise scenarios are not selected by the rule; appended at the END of the order (farthest-first among themselves, for diversity)
                so the order is still a full permutation and the budget can always be filled.   [default]
      'group' : noise points form one extra pseudo-cluster, cut proportionally like any cluster, ordered farthest-first (not by centroid).
    The caller takes the nearest prefix with take_budget(order, windows, B).
    Returns order (np.ndarray of ORIGINAL indices) [, info dict]."""
    E_all = _l2(embeddings)
    windows = np.asarray(windows, dtype=np.int64)
    N = len(E_all)
    mask = np.ones(N, bool)
    if len(labeled):
        mask[np.asarray(list(labeled), dtype=int)] = False
    u = np.where(mask)[0]
    E, w = E_all[u], windows[u]
    if eps is None:
        eps = eps_for_noise(E, min_pts, noise_frac)
    lab = dbscan(E, eps, min_pts)
    keys, cos, grp = np.full(len(u), np.inf), np.zeros(len(u)), np.full(len(u), -2)
    for c in sorted(set(lab.tolist()) - {-1}):
        idx = np.where(lab == c)[0]
        mu = _l2(E[idx].mean(0))
        cs = E[idx] @ mu
        o = idx[np.argsort(-cs, kind='stable')]
        cum = np.cumsum(w[o])
        keys[o] = cum / cum[-1]
        cos[idx] = cs
        grp[idx] = c
    noise = np.where(lab == -1)[0]
    if len(noise):
        o = noise[_farthest_first(E[noise])]
        if noise_policy == 'group':
            cum = np.cumsum(w[o])
            keys[o] = cum / cum[-1]
        else:
            keys[o] = 2.0 + np.arange(len(o)) * 1e-6        # after every clustered scenario, in farthest-first order
        grp[o] = -1
    order_local = np.lexsort((-cos, keys))                  # primary: key, secondary: closeness to centroid
    order = u[order_local]
    if not return_info:
        return order
    Wu = int(w.sum())
    alpha = (B_windows / Wu) if B_windows else None
    sel = (keys <= alpha + 1e-12) if alpha else np.zeros(len(u), bool)
    if noise_policy == 'drop':
        sel &= grp != -1
    info = dict(eps=float(eps), min_pts=int(min_pts), n_clusters=int(len(set(lab.tolist()) - {-1})), n_noise=int(len(noise)),
                noise_frac=float(len(noise) / max(1, len(u))), alpha=alpha,
                cluster_sizes=np.bincount(lab[lab >= 0]).tolist() if (lab >= 0).any() else [],
                labels=dict(zip(u.tolist(), lab.tolist())), paper_S=u[sel].tolist())
    return order, info


def _farthest_first(E):
    """order of the rows of E by greedy farthest-point traversal (start = farthest from the mean)"""
    n = len(E)
    first = int(np.argmax(((E - E.mean(0)) ** 2).sum(1)))
    order, d = [first], ((E - E[first]) ** 2).sum(1)
    for _ in range(n - 1):
        j = int(np.argmax(d))
        order.append(j)
        d = np.minimum(d, ((E - E[j]) ** 2).sum(1))
    return np.asarray(order)


def take_budget(order, windows, B_windows):
    """nearest prefix of `order` to the window budget (cumulative windows closest to B; never empty)"""
    cum = np.cumsum(np.asarray(windows)[np.asarray(order)])
    j = int(np.argmin(np.abs(cum - B_windows)))
    return np.asarray(order)[:j + 1]


# ============================================================== CLI
def _scenarios(args):
    rows = [r for r in json.load(open(args.pool_json)) if r['split'] == 'train' and not r.get('skip')]
    if args.max_scenarios:
        random.Random(0).shuffle(rows)
        rows = sorted(rows[:args.max_scenarios], key=lambda r: r['name'])
    items = []
    for r in rows:
        fr = scenario_frames(r['name'], 'train', args.pool_root)
        items.append(window_paths(fr, r['windows']) if fr else [])
    keep = [i for i, it in enumerate(items) if it]
    return [rows[i] for i in keep], [items[i] for i in keep]


def _cli():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['finetune', 'embed', 'smoke'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--pool_json', default=POOL_JSON)
    ap.add_argument('--pool_root', default=POOL_ROOT)
    ap.add_argument('--lora', default=None, help='embed: LoRA weights from finetune (omitted = frozen pretrained encoder)')
    ap.add_argument('--unit', default='window', choices=['window', 'frame'])
    ap.add_argument('--img_hw', type=int, nargs=2, default=[256, 640])
    ap.add_argument('--max_scenarios', type=int, default=0)
    ap.add_argument('--device', default=None)
    ap.add_argument('--hflip', action='store_true', help='enable horizontal flip view (off by default for driving)')
    ap.add_argument('--no_finetune_embed', action='store_true', help='finetune: skip the embedding pass')
    for k in ('k', 'epochs', 'batch', 'lora_r', 'lora_alpha'):
        ap.add_argument('--' + k, type=int, default=DEFAULTS[k])
    for k in ('tau', 'lr', 'wd'):
        ap.add_argument('--' + k, type=float, default=DEFAULTS[k])
    ap.add_argument('--denominator', default=DEFAULTS['denominator'], choices=['paper', 'infonce'])
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    if a.cmd == 'smoke':
        return smoke()
    assert a.out, '--out required'
    os.makedirs(a.out, exist_ok=True)
    rows, items = _scenarios(a)
    print('scenarios', len(rows), 'windows', sum(len(i) for i in items), flush=True)
    cfg = dict(vars(a), n_scenarios=len(rows))
    if a.cmd == 'finetune':
        enc, _ = finetune(items, a.out, tuple(a.img_hw), a.unit, a.k, a.tau, a.lr, a.wd, DEFAULTS['warmup_frac'], a.epochs, a.batch, a.lora_r,
                          a.lora_alpha, a.denominator, a.hflip, a.device, seed=a.seed)
        if a.no_finetune_embed:
            json.dump(cfg, open(os.path.join(a.out, 'config.json'), 'w'), indent=1)
            return
    else:
        enc, _ = build_f(tuple(a.img_hw), lora=bool(a.lora), r=a.lora_r, alpha=a.lora_alpha, lora_path=a.lora)
    scen, per_win = extract_embeddings(enc, items, tuple(a.img_hw), a.unit, device=a.device)
    np.savez(os.path.join(a.out, 'embeddings.npz'), names=np.array([r['name'] for r in rows]), windows=np.array([len(i) for i in items]),
             scenario_emb=scen, window_emb=np.concatenate(per_win).astype(np.float16), win_offsets=np.cumsum([0] + [len(i) for i in items]))
    json.dump(cfg, open(os.path.join(a.out, 'config.json'), 'w'), indent=1)
    print('wrote', a.out)


# ============================================================== tiny CPU smoke tests
def smoke():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    torch.set_num_threads(8)
    # (a) loss unit test: identical views -> lower loss than random
    z = torch.randn(6, 2, 16)
    assert multiview_infonce(z.clone()[:, :1].repeat(1, 2, 1)) < multiview_infonce(z)
    # (b) synthetic DBSCAN + selection: 5 blobs of unequal size + noise
    rng = np.random.RandomState(0)
    cen = _l2(rng.randn(5, 32))
    sizes = [200, 120, 80, 40, 20]
    E = np.concatenate([_l2(cen[i] + .08 * rng.randn(s, 32)) for i, s in enumerate(sizes)] + [_l2(rng.randn(30, 32))])
    true = np.concatenate([[i] * s for i, s in enumerate(sizes)] + [[-1] * 30])
    W = rng.randint(3, 57, len(E))
    lab_idx = rng.choice(len(E), 40, replace=False)
    un = np.setdiff1d(np.arange(len(E)), lab_idx)
    B = int(0.2 * W[un].sum())
    order, info = rank(E, W, lab_idx, B, return_info=True)
    assert sorted(order.tolist()) == un.tolist() and not set(order) & set(lab_idx)
    sel = take_budget(order, W, B)
    print('synthetic: eps %.3f clusters %d noise %d | selected %d scenarios, %d windows (budget %d)' % (
        info['eps'], info['n_clusters'], info['n_noise'], len(sel), W[sel].sum(), B))
    for c in range(5):
        m = np.where((true == c) & np.isin(np.arange(len(E)), un))[0]
        print('  blob %d: share of unlabelled windows %.3f -> share of selected windows %.3f' % (
            c, W[m].sum() / W[un].sum(), W[m[np.isin(m, sel)]].sum() / max(1, W[sel].sum())))
    # unit-weight check of Eq. 7 exactness: paper_S == floor(alpha|C|) closest per cluster
    W1 = np.ones(len(E), dtype=int)
    o1, i1 = rank(E, W1, [], 100, eps=info['eps'], return_info=True)
    lab = np.array([i1['labels'][i] for i in range(len(E))])
    S = set()
    for c in set(lab.tolist()) - {-1}:
        idx = np.where(lab == c)[0]
        mu = _l2(E[idx].mean(0))
        S |= set(idx[np.argsort(-(E[idx] @ mu), kind='stable')][:int(np.floor(i1['alpha'] * len(idx)))].tolist())
    assert S == set(i1['paper_S']), (len(S), len(i1['paper_S']))
    print('Eq. 7 exactness check (unit weights): |S| = %d  OK' % len(S))
    # (c) tiny fine-tuning run on real frames, CPU
    rows = [r for r in json.load(open(POOL_JSON)) if r['split'] == 'train'][:8]
    items = []
    for r in rows:
        fr = scenario_frames(r['name'])
        items.append(window_paths(fr, r['windows'])[:1])
    hw = (64, 160)
    t = time.time()
    enc, losses = finetune(items, None, hw, 'window', k=2, tau=0.1, lr=2e-3, wd=0.0, warmup_frac=0.0, epochs=1, batch=8, device='cpu',
                           max_steps=3, fixed_views=True, grad_ckpt=False, bf16=False)
    print('CPU finetune smoke losses (same views, 8 windows 64x160, 3 steps):', ['%.4f' % l for l in losses], '%.0fs' % (time.time() - t))
    assert losses[-1] < losses[0], 'loss did not decrease'
    scen, pw = extract_embeddings(enc, items[:2], hw, 'window', device='cpu')
    print('embedding', scen.shape, 'norm', np.linalg.norm(scen, axis=1))
    print('SMOKE OK')


if __name__ == '__main__':
    _cli()
