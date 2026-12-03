"""Validate official KECOR selection (kecor_official.rank) vs our re-implementation refm_selectors.kecor. CPU only."""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, torch, torch.nn as nn
import kecor_official as ko
from refm_selectors import Pool, kecor
from scipy.stats import spearmanr
alg, fdm = ko._load()

def data(Yd, N=600, D=64, seed=0):
    r = np.random.RandomState(seed)
    X = r.randn(N, D).astype('f')
    Z = np.tanh(X[:, :6] @ r.randn(6, Yd)) + 0.3 * np.sin(X[:, 6:9] @ r.randn(3, Yd))
    return X, Z.astype('f'), r.rand(N)

def same_net(D, Yd, hidden, seed, X, Y, lab):
    """Exactly kecor()'s init + training."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(D, hidden), nn.SiLU(), nn.Linear(hidden, Yd))
    opt = torch.optim.Adam(net.parameters(), lr=2e-2)
    Xt, Yt = torch.tensor(X), torch.tensor(Y)
    for _ in range(10):
        opt.zero_grad(); ((net(Xt[lab]) - Yt[lab]) ** 2).mean().backward(); opt.step()
    return net

def ours_prior(net, X):  # closed form from refm_selectors.kecor
    Xt = torch.tensor(X); Yd = net[2].weight.shape[0]
    with torch.no_grad():
        a = net[0](Xt); h = torch.nn.functional.silu(a); sg = torch.sigmoid(a); ds = sg * (1 + a * (1 - sg))
        w = (net[2].weight ** 2).sum(0).sqrt(); U = ds * w[None]
        return (Yd * (h @ h.T) + Yd + (Xt @ Xt.T) * (U @ U.T) + U @ U.T).double().numpy()

def official_prior(net, X):
    fm = alg.create_grad_feature_map(net, [alg.LinearGradientComputation(l) for l in net if isinstance(l, nn.Linear)], use_float64=True)
    F = alg.Features(fm, fdm.TensorFeatureData(torch.tensor(X))).precompute()
    return F.get_kernel_matrix(F).numpy()

def post(K, lab, sigma=0.1):
    KLL = K[np.ix_(lab, lab)] + sigma ** 2 * np.eye(len(lab)); KUL = K[:, lab]
    return K - KUL @ np.linalg.solve(KLL, KUL.T)

def relerr(a, b): return np.linalg.norm(a - b) / np.linalg.norm(b)
def ov(a, b): return len(set(a) & set(b)) / len(a)
def rho(a, b):
    ia = {v: i for i, v in enumerate(a)}; c = [v for v in b if v in ia]
    return spearmanr([ia[v] for v in c], [b.index(v) for v in c])[0] if len(c) > 2 else float('nan')

N, D, n = 600, 64, 30
lab = np.arange(0, 600, 75)  # 8 labelled rows
print('N=%d D=%d labelled=%d n=%d' % (N, D, len(lab), n))
for Yd in (1, 3):
    print('\n===== Yd=%d =====' % Yd)
    X, Y, ent = data(Yd)
    net = same_net(D, Yd, 256, 0, X, Y, lab)
    Ko = official_prior(net, X); Kr = ours_prior(net, X)
    print('[A] prior NTK, same weights (2-layer Lin-SiLU-Lin, hidden 256): rel Frobenius err ours vs official = %.3e  (max|diff|/max|K| = %.3e)' % (relerr(Kr, Ko), np.abs(Kr - Ko).max() / np.abs(Ko).max()))
    # official posterior kernel (no sketch) vs ours posterior with official's train-scale factor
    for sk in (False, True):
        ko.rank(X, Y, lab, ent, n, seed=0, proxy=net, sketch=sk, return_info=True)
        F = ko.LAST['alg'].features; unl = ko.LAST['unl']
        Kpo = F.get_kernel_matrix(F).numpy()
        scale = 1.0 / np.mean(np.diag(Ko)[lab])      # official scale_tfm(None): 1/sqrt(mean train diag) on features -> 1/mean on kernel
        Kpr = post(Kr * scale, lab)[np.ix_(unl, unl)]
        print('[B] posterior pool kernel, official(sketch=%s) vs ours(official train-scale): rel err = %.3e ; diag rel err = %.3e' % (sk, relerr(Kpr, Kpo), np.linalg.norm(np.diag(Kpr) - np.diag(Kpo)) / np.linalg.norm(np.diag(Kpo))))
    # ours as shipped scales by mean diag over ALL rows
    print('    scale factors: official 1/mean(train diag)=%.4g  vs ours 1/mean(all diag)=%.4g (ratio %.3f)' % (scale, 1 / np.mean(np.diag(Kr)), scale * np.mean(np.diag(Kr))))
    # selection, same weights
    pool = Pool(X, ent=ent, y=Y)
    s_ours = list(kecor(pool, list(lab), n, seed=0, hidden=256))
    for sk in (False, True):
        s_off = list(ko.rank(X, Y, lab, ent, n, seed=0, proxy=net, sketch=sk, train_injected=False))
        print('[C] selection same 2-layer weights, official sketch=%s vs ours: overlap=%.2f  first-5 identical=%s  Spearman(order)=%.2f' % (sk, ov(s_off, s_ours), s_off[:5] == s_ours[:5], rho(s_off, s_ours)))
# default official config (3-layer 512/100, seed-dependent) vs ours, across seeds
print('\n===== default official config (3-layer, latent 512) vs ours (2-layer, hidden 256), Yd=3 =====')
X, Y, ent = data(3); pool = Pool(X, ent=ent, y=Y)
offs = [list(ko.rank(X, Y, lab, ent, n, seed=s)) for s in range(5)]
ours = [list(kecor(pool, list(lab), n, seed=s)) for s in range(5)]
def mean_pair(A, B, same):
    v = [ov(A[i], B[j]) for i in range(5) for j in range(5) if (i != j or not same)]; return np.mean(v)
print('[D] mean pairwise overlap across seeds: official-official %.2f | ours-ours %.2f | official-ours %.2f' % (mean_pair(offs, offs, True), mean_pair(ours, ours, True), mean_pair(offs, ours, False)))
r = np.random.RandomState(1); unl = np.setdiff1d(np.arange(N), lab); rnd = n / len(unl)
print('    chance overlap n/|U| = %.3f ; labelled leaked into selection: official %d, ours %d ; distinct: %s' % (rnd, sum(len(set(o) & set(lab)) for o in offs), sum(len(set(o) & set(lab)) for o in ours), all(len(set(o)) == n for o in offs + ours)))
# entropy sensitivity
e0 = list(ko.rank(X, Y, lab, ent, n, seed=0, ent_sigma=0.0)); e1 = list(ko.rank(X, Y, lab, ent, n, seed=0, ent_sigma=0.1)); e5 = list(ko.rank(X, Y, lab, ent, n, seed=0, ent_sigma=5.0))
print('[E] official ent_sigma effect (seed0): overlap(0 vs 0.1)=%.2f overlap(0.1 vs 5)=%.2f ; mean entropy of selected: s=0 %.3f, s=0.1 %.3f, s=5 %.3f (pool mean %.3f)' % (ov(e0, e1), ov(e1, e5), ent[e0].mean(), ent[e1].mean(), ent[e5].mean(), ent.mean()))
