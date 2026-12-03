"""VAAL (Sinha et al., ICCV 2019) with the OFFICIAL code (vendor/model.py VAE + Discriminator, vendor/sampler.py AdversarySampler,
training objective of vendor/solver.py) applied to frames. See README_vaal.md.  Evidence level: Faithful Adaptation.

Public API
  cache_frames(scenario_dirs, cache_dir=DEFAULT_CACHE, size=32, workers=8) -> list[np.ndarray (W_i,32,32,3) uint8]
  frame_scores(scenario_dirs, labeled_idx, seed=0, device='cpu', **hp)    -> list[np.ndarray (W_i,)]  D(mu) of every frame (labelled ones too)
  rank(scenario_dirs, labeled_idx, n, seed=0, device='cpu', **hp)         -> np.ndarray (n,) unlabeled scenario indices, lowest mean D(mu) first
Frame of a window = last frame of each 3-frame window: sorted(rgb_front)[2:] (a scenario with F frames has F-2 windows).
"""
import os, sys, glob, time
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from concurrent.futures import ThreadPoolExecutor

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, 'vendor', 'vaal'))  # private dir: generic names model/sampler must not leak
import model as _vmodel          # vendor/model.py  (unmodified copy)
import sampler as _vsampler      # vendor/sampler.py (unmodified copy)

DEFAULT_CACHE = os.path.join(_HERE, 'cache_vaal32')
SIZE = 32   # the official VAE: fc_mu is Linear(1024*2*2, z) after four stride-2 convs => 32x32 input (decoder emits 32x32)

# official defaults (arguments.py / solver.py / main.py)
HP = dict(z_dim=32, beta=1.0, adversary_param=1.0, num_vae_steps=2, num_adv_steps=1, lr_vae=5e-4, lr_disc=5e-4,
          epochs=100, batch_size=128, max_iters=None, score_bn='train')


# ------------------------------------------------------------------ frames
def _frame_files(d):
    fs = sorted(glob.glob(os.path.join(d, 'rgb_front', '*.jpg')))
    return fs[2:]    # last frame of each sliding 3-frame window


def _load_one(args):
    d, cache_dir, size = args
    key = os.path.join(cache_dir, '%s_%d.npy' % (os.path.basename(os.path.normpath(d)), size))
    if os.path.exists(key):
        return np.load(key)
    from PIL import Image
    out = []
    for f in _frame_files(d):
        im = Image.open(f); im.draft('RGB', (size * 4, size * 4))
        out.append(np.asarray(im.convert('RGB').resize((size, size), Image.BILINEAR)))   # squashed (no crop), antialiased
    a = np.stack(out).astype(np.uint8) if out else np.zeros((0, size, size, 3), np.uint8)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(key + '.tmp.npy', a); os.replace(key + '.tmp.npy', key)
    return a


def cache_frames(scenario_dirs, cache_dir=DEFAULT_CACHE, size=SIZE, workers=8):
    """Resize + cache (uint8 npy per scenario). Repeated calls only read the npy files."""
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(_load_one, [(d, cache_dir, size) for d in scenario_dirs]))


def _to_tensor(a):    # official cifar_transformer: ToTensor + Normalize(0.5,0.5) -> [-1,1]
    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous().float().div_(127.5).sub_(1.0)


# ------------------------------------------------------------------ official training loop (solver.Solver.train minus the task model)
def _cycle(X, bs, rng):
    """DataLoader(SubsetRandomSampler, drop_last=True) cycled forever (solver.read_data)."""
    n = len(X)
    while True:
        p = rng.permutation(n)
        for i in range(0, n - bs + 1, bs):
            yield X[p[i:i + bs]]
        if n < bs:      # fewer frames than a batch: sample with replacement (official would yield nothing)
            yield X[rng.randint(0, n, bs)]


def _vae_loss(x, recon, mu, logvar, beta):   # solver.vae_loss, verbatim
    MSE = nn.functional.mse_loss(recon, x)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return MSE + KLD * beta


def train_vaal(Xl, Xu, seed=0, device='cpu', verbose=False, **hp):
    """Xl, Xu: uint8 (N,32,32,3) labelled / unlabelled frames. Returns (vae, discriminator) trained as in solver.py."""
    h = dict(HP); h.update(hp)
    dev = torch.device(device)
    if dev.type == 'cuda':
        torch.cuda.set_device(dev)       # vendor VAE.reparameterize calls .cuda() (current device)
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    vae = _vmodel.VAE(h['z_dim']); disc = _vmodel.Discriminator(h['z_dim'])
    ov = optim.Adam(vae.parameters(), lr=h['lr_vae']); od = optim.Adam(disc.parameters(), lr=h['lr_disc'])
    vae.train(); disc.train(); vae.to(dev); disc.to(dev)
    bce = nn.BCELoss(); bs = h['batch_size']
    iters = (len(Xl) * h['epochs']) // bs              # args.train_iterations = num_images * epochs // batch_size (num_images = labelled-set size)
    if h['max_iters'] is not None:
        iters = min(iters, int(h['max_iters']))
    iters = max(iters, 1)
    gl, gu = _cycle(Xl, bs, rng), _cycle(Xu, bs, rng)
    nxt = lambda g: _to_tensor(next(g)).to(dev)
    t0 = time.time()
    for it in range(iters):
        li, ui = nxt(gl), nxt(gu)
        for c in range(h['num_vae_steps']):             # VAE step(s)
            recon, z, mu, logvar = vae(li)
            unsup = _vae_loss(li, recon, mu, logvar, h['beta'])
            ur, uz, umu, ulv = vae(ui)
            trans = _vae_loss(ui, ur, umu, ulv, h['beta'])
            lp, up = disc(mu), disc(umu)
            # NB official: BCELoss(preds (B,1), ones (B,)) broadcasts to (B,B); with all-equal targets this equals the mean over the batch
            dsc = bce(lp.view(-1), torch.ones(li.size(0), device=dev)) + bce(up.view(-1), torch.ones(ui.size(0), device=dev))
            tot = unsup + trans + h['adversary_param'] * dsc
            ov.zero_grad(); tot.backward(); ov.step()
            if c < h['num_vae_steps'] - 1:
                li, ui = nxt(gl), nxt(gu)
        for c in range(h['num_adv_steps']):             # discriminator step(s) (VAE frozen)
            with torch.no_grad():
                _, _, mu, _ = vae(li); _, _, umu, _ = vae(ui)
            lp, up = disc(mu), disc(umu)
            dsc = bce(lp.view(-1), torch.ones(li.size(0), device=dev)) + bce(up.view(-1), torch.zeros(ui.size(0), device=dev))
            od.zero_grad(); dsc.backward(); od.step()
            if c < h['num_adv_steps'] - 1:
                li, ui = nxt(gl), nxt(gu)
        if verbose and it % 100 == 0:
            print('iter %d/%d vae %.3f disc %.4f (%.0fs)' % (it, iters, tot.item(), dsc.item(), time.time() - t0), flush=True)
    return vae, disc


class _FrameDS(torch.utils.data.Dataset):
    """(image, dummy_label, index) triplets, the interface vendor/sampler.AdversarySampler expects."""
    def __init__(self, X): self.X = X
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return _to_tensor(self.X[i:i + 1])[0], 0, i


def score_frames(vae, disc, X, seed=0, device='cpu', batch_size=128, score_bn='train'):
    """D(mu(x)) for every frame, exactly the sampler.py forward (vae(images)[2] -> discriminator). Official calls it with the VAE still in
    train mode (BatchNorm batch statistics, shuffled batches); score_bn='eval' uses running statistics instead."""
    dev = torch.device(device)
    if dev.type == 'cuda':
        torch.cuda.set_device(dev)
    g = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(_FrameDS(X), batch_size=batch_size, sampler=torch.utils.data.SubsetRandomSampler(range(len(X)), generator=g))
    vae.train(score_bn == 'train')
    out = np.zeros(len(X), np.float64)
    for imgs, _, idx in dl:
        with torch.no_grad():
            _, _, mu, _ = vae(imgs.to(dev))
            out[idx.numpy()] = disc(mu).view(-1).cpu().numpy()
    return out


def official_sample(vae, disc, X, budget, seed=0, device='cpu', batch_size=128):
    """The unmodified vendor AdversarySampler on frames X -> indices of the `budget` frames with lowest D(mu) (train-mode BN like official)."""
    dev = torch.device(device)
    g = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(_FrameDS(X), batch_size=batch_size, sampler=torch.utils.data.SubsetRandomSampler(range(len(X)), generator=g))
    return _vsampler.AdversarySampler(budget).sample(vae, disc, dl, dev.type == 'cuda')


# ------------------------------------------------------------------ scenario-level API
def frame_scores(scenario_dirs, labeled_idx, seed=0, device='cpu', cache_dir=DEFAULT_CACHE, verbose=False, return_models=False, **hp):
    h = dict(HP); h.update(hp)
    frames = cache_frames(scenario_dirs, cache_dir)
    lab = np.asarray(sorted(set(int(i) for i in labeled_idx)), dtype=int)
    unl = np.setdiff1d(np.arange(len(scenario_dirs)), lab)
    Xl = np.concatenate([frames[i] for i in lab]) if len(lab) else np.concatenate([frames[i] for i in unl])
    Xu = np.concatenate([frames[i] for i in unl])
    vae, disc = train_vaal(Xl, Xu, seed=seed, device=device, verbose=verbose, **hp)
    # as official sampler.py: only UNLABELLED frames are scored (labelled scenarios get NaN)
    sc = score_frames(vae, disc, Xu, seed=seed, device=device, batch_size=h['batch_size'], score_bn=h['score_bn'])
    out, k = [None] * len(frames), 0
    for i in unl:
        out[i] = sc[k:k + len(frames[i])]; k += len(frames[i])
    for i in lab:
        out[i] = np.full(len(frames[i]), np.nan)
    return (out, vae, disc, Xu) if return_models else out


def rank_from_scores(per, labeled_idx, n):
    """Scenario score = mean D(mu) of its frames; n lowest among unlabelled scenarios, ascending (the sampler.py rule at scenario level)."""
    m = np.array([np.nanmean(p) if len(p) and not np.isnan(p).all() else np.inf for p in per])
    lab = set(int(i) for i in labeled_idx)
    unl = np.array([i for i in range(len(per)) if i not in lab])
    return unl[np.argsort(m[unl], kind='stable')][:n]


def rank(scenario_dirs, labeled_idx, n, seed=0, device='cpu', **hp):
    """Ordered indices of n distinct UNLABELLED scenarios, lowest mean D(mu) over their frames first."""
    return rank_from_scores(frame_scores(scenario_dirs, labeled_idx, seed=seed, device=device, **hp), labeled_idx, n)
