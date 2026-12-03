"""Thin adapter that runs the OFFICIAL KECOR selection (NTK_lib 'maxdet' + 'ntk' kernel, transforms rp + train)
on arbitrary embeddings. No pcdet / point clouds. Official files are imported by path, unmodified.
Import-machinery shims only: `dill` (imported by NTK_lib/utils.py, unused on this path) is stubbed if missing; np.Inf alias set for numpy>=2.
"""
import sys, types, importlib.util, os
import numpy as np
import torch
import torch.nn as nn

REPO = '/media/hcis-s25/data/wang/RiskBench/Brake/z_Reference/repos/KECOR-active-3Ddet'
LIB = os.path.join(REPO, 'pcdet/query_strategies/NTK_lib')
PKG = 'kecor_ntk_lib'


def _load():
    if PKG + '.NTK.algorithms' in sys.modules:
        return sys.modules[PKG + '.NTK.algorithms'], sys.modules[PKG + '.NTK.feature_data']
    try:
        import dill  # noqa
    except ImportError:
        sys.modules['dill'] = types.ModuleType('dill')   # only imported by utils.py, never called here
    if not hasattr(np, 'Inf'):
        np.Inf = np.inf                                   # official selection.py uses np.Inf (removed in numpy 2)
    pkg = types.ModuleType(PKG)
    pkg.__path__ = [LIB]                                  # makes the relative imports (.., .NTK.*) resolve without pcdet/__init__
    sys.modules[PKG] = pkg
    import importlib
    alg = importlib.import_module(PKG + '.NTK.algorithms')
    fd = importlib.import_module(PKG + '.NTK.feature_data')
    return alg, fd


# official config values: tools/cfgs/active-kitti_models/pv_rcnn_active_kecor.yaml + kecor_sampling.py
DEFAULTS = dict(latent_dim=512, ent_sigma=0.1, maxdet_sigma=0.1, proxy_epochs=10, proxy_lr=2e-2,
                second_dim=100, train_noise=0.1, sketch=True, proxy=None, return_info=False)

LAST = {}


def build_proxy(D, Y, latent_dim, second_dim):
    # official: Linear(D,latent)-SiLU-Linear(latent,100)-SiLU-Linear(100,y_dim)
    return nn.Sequential(nn.Linear(D, latent_dim), nn.SiLU(), nn.Linear(latent_dim, second_dim), nn.SiLU(),
                         nn.Linear(second_dim, Y))


def rank(feat, y, labeled, ent, n, seed=0, **hp):
    """feat: (N,D) all scenarios; y: (N,Yd) proxy targets (only labeled rows are used); labeled: indices of labelled rows;
    ent: (N,) per-scenario entropy; n: batch size. Returns np.ndarray of n distinct unlabelled indices, highest priority first.
    hp: latent_dim=512, ent_sigma=0.1, maxdet_sigma=0.1, proxy_epochs=10, proxy_lr=2e-2, second_dim=100, train_noise=0.1,
        sketch=True (False drops the 'rp' transform), proxy=None (inject an nn.Sequential of Linear/SiLU), return_info."""
    c = dict(DEFAULTS); c.update(hp)
    alg, fdm = _load()
    torch.manual_seed(seed); np.random.seed(seed)
    X = torch.as_tensor(np.asarray(feat), dtype=torch.float32)
    Y = torch.as_tensor(np.asarray(y), dtype=torch.float32)
    if Y.ndim == 1: Y = Y[:, None]
    lab = np.asarray(sorted(set(int(i) for i in labeled)), dtype=int)
    unl = np.setdiff1d(np.arange(len(X)), lab)
    Xl, Yl, Xu = X[lab], Y[lab], X[unl]
    net = c['proxy'] if c['proxy'] is not None else build_proxy(X.shape[1], Y.shape[1], c['latent_dim'], c['second_dim'])
    if c['proxy'] is None or c.get('train_injected', False):
        opt = torch.optim.Adam(net.parameters(), lr=c['proxy_lr'])
        for _ in range(c['proxy_epochs']):                # official: 10 full-batch Adam steps, MSE
            loss = ((net(Xl) - Yl) ** 2).mean()
            loss.backward(); opt.step(); opt.zero_grad()
    ent_list = [torch.tensor(float(e), dtype=torch.float64) for e in np.asarray(ent)[unl]]   # official passes list of 0-d tensors
    tfm = ([('rp', [c['latent_dim']])] if c['sketch'] else []) + [('train', [c['train_noise'], None])]

    captured = {}
    orig = alg.MaxDetSelectionMethod
    class Cap(orig):
        def __init__(s, *a, **k):
            super().__init__(*a, **k); captured['alg'] = s
    alg.MaxDetSelectionMethod = Cap
    try:
        idx, _ = alg.select_batch(batch_size=n, models=[net], data={'train': fdm.TensorFeatureData(Xl), 'pool': fdm.TensorFeatureData(Xu)},
                                  y_train=Yl, selection_method='maxdet', base_kernel='ntk', kernel_transforms=tfm,
                                  entropy_list=ent_list, maxdet_sigma=c['maxdet_sigma'], allow_float64=True, bait_sigma=0.1, lr=0.375,
                                  weight_gain=0.2, bias_gain=0.2, entropy_sigma=c['ent_sigma'])
    finally:
        alg.MaxDetSelectionMethod = orig
    out = unl[np.asarray(torch.as_tensor(idx).cpu().numpy(), dtype=int)]
    if c['return_info']:
        LAST.update(alg=captured['alg'], unl=unl, lab=lab, net=net)
    return out
