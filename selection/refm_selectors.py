"""Reference active-learning selectors (z_Reference baselines) behind one interface.

Unit = scenario variant. A selector gets a Pool (label-free summaries of every variant, produced by the *current* model),
the indices already labelled, and n; it returns n new indices. Stage 1 (random 10%) is done by the caller with `random_sel`.
No selector reads labels of unselected variants. Specs: refm/specs/*.md. Everything marked ADAPT is our adaptation, not the paper's.

Pool fields (numpy):
  feat   (N,D)  L2-normalised mean-pooled encoder feature per variant (shared by all methods)
  seq    list of (T_i,D)   per-window encoder features of each variant (SEAD only)
  ent    (N,)   mean binary entropy of the risk-tube probabilities (all objects, horizons, windows)
  maxr   (N,)   mean over windows of the max predicted risk probability
  tc     (N,)   temporal inconsistency: mean |p_t[k+1] - p_{t+1}[k]| between horizon-shifted tubes of consecutive windows
  bins   (N,B)  histogram of predicted object risk bins (CRB stage 1)
  obj    list of (M_i,) per-box scalar at selection time (CRB stage 3, e.g. box area)
  y      (N,Y)  model's own pooled risk outputs (KECOR proxy target; not ground truth)
  group  (N,)   optional metadata ids (town / family) for the optional spatial/temporal terms of div3d
"""
import numpy as np


class Pool(object):
    def __init__(self, feat, **kw):
        self.feat = np.asarray(feat, dtype=np.float32)
        self.N = len(self.feat)
        for k in ('seq', 'ent', 'ent_sum', 'fn', 'maxr', 'tc', 'bins', 'obj', 'y', 'group'):
            setattr(self, k, kw.get(k))


def _free(pool, labeled):
    m = np.ones(pool.N, bool)
    m[np.asarray(list(labeled), dtype=int)] = False
    return np.where(m)[0]


def _minmax(x):
    x = np.asarray(x, dtype=np.float64)
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 0 else np.zeros_like(x)


def _check(sel, pool, labeled, n):
    sel = np.asarray(sel, dtype=int)
    assert len(sel) == n and len(set(sel.tolist())) == n, 'selector returned %d/%d unique' % (len(set(sel.tolist())), n)
    assert not (set(sel.tolist()) & set(int(i) for i in labeled)), 'selector returned labelled ids'
    return sel


# ---------------------------------------------------------------- Random / Core-Set
def random_sel(pool, labeled, n, seed=0, **kw):
    rng = np.random.RandomState(seed)
    return rng.choice(_free(pool, labeled), n, replace=False)


def coreset(pool, labeled, n, seed=0, **kw):
    """Core-Set (Sener & Savarese 2018), greedy k-center = Google's kcenter_greedy: repeatedly add the point farthest (squared L2)
    from the current centres, centres initialised with the labelled set. The official repo's robust MIP (Gurobi) is not used."""
    f = pool.feat.astype(np.float64)
    sq = (f ** 2).sum(1)
    lab = np.asarray(list(labeled), dtype=int)
    d = np.full(pool.N, np.inf)
    for i in lab:
        d = np.minimum(d, sq + sq[i] - 2 * f @ f[i])
    if len(lab) == 0:
        d[:] = 1.0
    free = np.zeros(pool.N, bool)
    free[_free(pool, labeled)] = True
    out = []
    for _ in range(n):
        j = int(np.argmax(np.where(free, d, -np.inf)))
        out.append(j)
        free[j] = False
        d = np.minimum(d, sq + sq[j] - 2 * f @ f[j])
    return np.array(out)


# ---------------------------------------------------------------- VAAL
def vaal(pool, labeled, n, seed=0, dim=64, epochs=60, lam2=1.0, beta=1.0, bs=128, device='cpu', **kw):
    """VAAL (Sinha et al. 2019): VAE + latent discriminator (labelled=1 / unlabelled=0); pick the n unlabelled with the lowest D(mu).
    ADAPT: VAE on pooled 768-d variant features instead of images; VAE and D re-initialised every round (as the official code)."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    dev = torch.device(device)
    X = torch.tensor(pool.feat, device=dev)
    D = X.shape[1]
    enc = nn.Sequential(nn.Linear(D, 512), nn.ReLU(), nn.Linear(512, 2 * dim)).to(dev)
    dec = nn.Sequential(nn.Linear(dim, 512), nn.ReLU(), nn.Linear(512, D)).to(dev)
    disc = nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)).to(dev)
    ov = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=5e-4)
    od = torch.optim.Adam(disc.parameters(), lr=5e-4)
    lab = np.asarray(list(labeled), dtype=int)
    unl = _free(pool, labeled)
    bce = nn.BCEWithLogitsLoss()

    def vae(x):
        h = enc(x)
        mu, lv = h[:, :dim], h[:, dim:]
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        return dec(z), mu, lv, z

    rng = np.random.RandomState(seed)
    steps = max(1, len(unl) // bs)
    for _ in range(epochs):
        for _ in range(steps):
            il = rng.choice(lab, bs) if len(lab) else rng.choice(unl, bs)
            iu = rng.choice(unl, bs)
            xl, xu = X[il], X[iu]
            rl, ml, vl, _z = vae(xl)
            ru, mu_, vu, _z2 = vae(xu)
            rec = ((rl - xl) ** 2).sum(1).mean() + ((ru - xu) ** 2).sum(1).mean()
            kl = (-0.5 * (1 + vl - ml ** 2 - vl.exp()).sum(1).mean()) + (-0.5 * (1 + vu - mu_ ** 2 - vu.exp()).sum(1).mean())
            # VAE adversarial term (as the official code): make D call the unlabelled latents 'labelled' as well
            adv = bce(disc(ml), torch.ones(bs, 1, device=dev)) + bce(disc(mu_), torch.ones(bs, 1, device=dev))
            lv_ = rec + beta * kl + lam2 * adv
            ov.zero_grad()
            lv_.backward()
            ov.step()
            with torch.no_grad():
                _r, ml2, _v, _z = vae(xl)
                _r, mu2, _v2, _z2 = vae(xu)
            ld = bce(disc(ml2), torch.ones(bs, 1, device=dev)) + bce(disc(mu2), torch.zeros(bs, 1, device=dev))
            od.zero_grad()
            ld.backward()
            od.step()
    with torch.no_grad():
        s = torch.sigmoid(disc(enc(X[unl])[:, :dim])).squeeze(1).cpu().numpy()
    return unl[np.argsort(s)[:n]]


# ---------------------------------------------------------------- SIFT (the paper filed as 'ActiveFT ICLR 2025')
def sift(pool, labeled, n, seed=0, lam=0.01, **kw):
    """SIFT / activeft library (Huebotter et al., ICLR 2025): label-free greedy; target = whole pool (undirected VTL).
    x* = argmax_x  sum_t k(t,x)^2 / (k(x,x)+lam), then Schur-complement update. Linear kernel on unit-norm features.
    NOTE: the PDF in z_Reference/2410.08020 is this LLM paper, not the image ActiveFT (Xie et al. 2023)."""
    f = pool.feat.astype(np.float64)
    K = f @ f.T
    lab = np.asarray(list(labeled), dtype=int)
    for i in lab:  # condition on the labelled set one by one
        k = K[:, i].copy()
        K -= np.outer(k, k) / (K[i, i] + lam)
    free = np.zeros(pool.N, bool)
    free[_free(pool, labeled)] = True
    out = []
    for _ in range(n):
        score = (K[free] ** 2).sum(0) if False else (K ** 2).sum(0) / (np.diag(K) + lam)
        score = np.where(free, score, -np.inf)
        j = int(np.argmax(score))
        out.append(j)
        free[j] = False
        k = K[:, j].copy()
        K -= np.outer(k, k) / (K[j, j] + lam)
    return np.array(out)


# ---------------------------------------------------------------- ActiveAD
def activead(pool, labeled, n, seed=0, variant='v1', alpha=1.0, beta=1.0, **kw):
    """ActiveAD (Lu et al.) stage 2: L = L_DE + alpha L_SC + beta L_AU, each min-max normalised over the pool, take top n.
    ADAPT (planning terms do not exist for risk tubes):  L_AU := ent;  L_SC := maxr (soft-collision analogue);
      v1: L = alpha*maxr + beta*ent ;  v2: v1 + tc (label-free stand-in for the ego-displacement term).
    Per-variant values are means over windows (not sums) so long variants are not favoured. Ego-Diversity init is not used (stage 1 = random)."""
    u = _free(pool, labeled)
    L = alpha * _minmax(pool.maxr[u]) + beta * _minmax(pool.ent[u])
    if variant == 'v2':
        L = L + _minmax(pool.tc[u])
    return u[np.argsort(-L)[:n]]


# ---------------------------------------------------------------- SEAD
def _emd1d(a, b):
    return np.abs(np.cumsum(a, -1) - np.cumsum(b, -1)).sum(-1)


def sead(pool, labeled, n, seed=0, bins=48, normalise='sum', **kw):
    """SEAD (Jiang et al. 2025) rounds >= 1: feature shift FS = sum_t EMD(F_t, F_{t-1}); take the top n variants.
    ADAPT: F_t = per-window encoder feature; dimension reduction = mean over groups of channels (768 -> bins); turned into a distribution by
    softmax over the reduced vector; 1-D EMD = sum|CDF diff|. normalise='sum' (paper, favours long variants) or 'mean'."""
    u = _free(pool, labeled)
    fs = np.zeros(len(u))
    for r, i in enumerate(u):
        s = pool.seq[i]
        if len(s) < 2:
            continue
        D = s.shape[1]
        g = s[:, :D // bins * bins].reshape(len(s), bins, -1).mean(2)
        g = np.exp(g - g.max(1, keepdims=True))
        g = g / g.sum(1, keepdims=True)
        e = _emd1d(g[1:], g[:-1])
        fs[r] = e.sum() if normalise == 'sum' else e.mean()
    return u[np.argsort(-fs)[:n]]


# ---------------------------------------------------------------- CRB
def _kmeanspp(X, k, rng):
    idx = [int(rng.randint(len(X)))]
    d = ((X - X[idx[0]]) ** 2).sum(1)
    for _ in range(k - 1):
        p = d / d.sum() if d.sum() > 0 else None
        j = int(rng.choice(len(X), p=p))
        idx.append(j)
        d = np.minimum(d, ((X - X[j]) ** 2).sum(1))
    return np.array(idx)


def crb(pool, labeled, n, seed=0, k1=3, k2=2, bandwidth=5.0, alpha=0.95, grid=400, **kw):
    """CRB (Luo et al., ICLR 2023): (1) top K1=k1*n by entropy of the predicted-object histogram, (2) K2=k2*n prototypes by k-means++ seeding on
    an embedding, (3) greedy: add the candidate that makes the KDE of the per-box scalar closest (KL) to a uniform prior on the pool's alpha-interval.
    ADAPT: no classes -> histogram over predicted risk bins (pool.bins), entropy = normalised-count entropy (the code's version);
    embedding = pooled 768-d feature (cheap surrogate of the gradient embedding); stage-3 scalar = pool.obj (box area), single class;
    KDE bandwidth is in units of that scalar after rescaling it to [0,100]."""
    rng = np.random.RandomState(seed)
    u = _free(pool, labeled)
    H = pool.bins[u].astype(np.float64)
    p = (H + 1e-12) / (H + 1e-12).sum(1, keepdims=True)
    ent = -(p * np.log(p)).sum(1)
    ent[H.sum(1) == 0] = 0
    k1n = min(len(u), k1 * n)
    s1 = np.argsort(-ent)[:k1n]
    emb = pool.feat[u][s1].astype(np.float64)
    k2n = min(len(s1), k2 * n)
    s2 = s1[_kmeanspp(emb, k2n, rng)]
    cand = u[s2]
    allv = np.concatenate([pool.obj[i] for i in u if len(pool.obj[i])]) if any(len(pool.obj[i]) for i in u) else np.array([0.0, 1.0])
    lo, hi = np.percentile(allv, 1), np.percentile(allv, 99)
    sc = lambda a: np.clip((np.asarray(a, dtype=np.float64) - lo) / max(hi - lo, 1e-9), 0, 1) * 100
    xs = np.linspace(-50, 150, grid)
    vs = np.sort(sc(allv))
    a, b = vs[-int(alpha * len(vs))], vs[int(alpha * len(vs)) - 1]
    unif = np.where((xs >= min(a, b)) & (xs <= max(a, b)), 1.0, 0.0)
    unif = unif / max(unif.sum(), 1e-12)
    Kmat = np.exp(-0.5 * ((xs[:, None] - xs[None, :]) / bandwidth) ** 2)

    def binned(v):
        h = np.zeros(grid)
        if len(v):
            ix = np.clip(np.round((sc(v) + 50) / 200 * (grid - 1)).astype(int), 0, grid - 1)
            np.add.at(h, ix, 1)
        return h
    C = np.stack([binned(pool.obj[i]) for i in cand])
    cur = np.zeros(grid)
    left = np.ones(len(cand), bool)
    out = [0]
    cur += C[0]
    left[0] = False
    while len(out) < n:
        T = cur[None, :] + C
        dens = T @ Kmat
        dens = dens / np.maximum(dens.sum(1, keepdims=True), 1e-12)
        kl = (unif[None, :] * (np.log(unif[None, :] + 1e-12) - np.log(dens + 1e-12))).sum(1)
        kl = np.where(T.sum(1) > 0, kl, np.inf)
        score = np.where(left, -kl, -np.inf)
        j = int(np.argmax(score))
        if not np.isfinite(score[j]):
            j = int(np.where(left)[0][0])
        out.append(j)
        left[j] = False
        cur += C[j]
    return cand[np.array(out)]


# ---------------------------------------------------------------- KECOR
def kecor(pool, labeled, n, seed=0, hidden=256, epochs=10, lr=2e-2, sigma=0.1, sigma_ent=0.1, beta_=0.1, **kw):
    """KECOR (Mi et al., ICCV 2023), official-code logic: proxy MLP Linear-SiLU-Linear trained (MSE) on labelled features -> the model's own outputs
    (pool.y); exact NTK of that proxy (closed form for 2 layers); GP posterior conditioning on the labelled set (noise sigma);
    greedy max-det via pivoted Cholesky with diag_i = K_ii + sigma^2 + sigma_ent * entropy_i.
    ADAPT: unit = variant (pooled feature), entropy = pool.ent, K rescaled so mean(diag)=1 (the entropy weight is relative to that)."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    X = torch.tensor(pool.feat)
    Y = torch.tensor(np.asarray(pool.y, dtype=np.float32))
    Yd = Y.shape[1]
    lab = np.asarray(list(labeled), dtype=int)
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.SiLU(), nn.Linear(hidden, Yd))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((net(X[lab]) - Y[lab]) ** 2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        a = net[0](X)
        h = torch.nn.functional.silu(a)
        sg = torch.sigmoid(a)
        ds = sg * (1 + a * (1 - sg))  # silu'
        w = (net[2].weight ** 2).sum(0).sqrt()  # (hidden,)
        U = ds * w[None, :]
        Kn = Yd * (h @ h.T) + Yd + (X @ X.T) * (U @ U.T) + U @ U.T
        K = Kn.double().numpy()
    K = K / np.mean(np.diag(K))
    if len(lab):
        KLL = K[np.ix_(lab, lab)] + sigma ** 2 * np.eye(len(lab))
        KUL = K[:, lab]
        K = K - KUL @ np.linalg.solve(KLL, KUL.T)
    free = np.zeros(pool.N, bool)
    free[_free(pool, labeled)] = True
    ent = np.asarray(pool.ent, dtype=np.float64)
    diag = np.diag(K) + sigma ** 2 + sigma_ent * ent
    Lc = np.zeros((pool.N, n))
    out = []
    for t in range(n):
        dd = np.where(free, diag, -np.inf)
        j = int(np.argmax(dd))
        if not np.isfinite(dd[j]) or dd[j] <= 0:
            rest = np.where(free)[0]
            j = int(rest[0])
            dj = max(diag[j], 1e-12)
        else:
            dj = diag[j]
        l = (K[:, j] - Lc[:, :t] @ Lc[j, :t]) / np.sqrt(dj)
        Lc[:, t] = l
        diag = diag - l ** 2
        free[j] = False
        out.append(j)
    return np.array(out)


# ---------------------------------------------------------------- Diversity-based (Lin et al.)
def div3d(pool, labeled, n, seed=0, lam=(0.0, 0.0, 1.0), **kw):
    """Greedy k-center with d = lam_s d_s + lam_t d_t + lam_f d_f, each term mapped through 1-exp(-d) (Lin et al., T-ITS 2024).
    ADAPT: d_f = squared L2 of the pooled features after a median rescale (paper: squared L2; the public code uses L1);
    d_s / d_t need pool.group = (town id, generation index): d_s = 0 within a town else 1 (no GPS graph), d_t = |gap| of generation index within a town
    (else 1), both only if lam_s / lam_t > 0. Default (0,0,1) = feature-only."""
    f = pool.feat.astype(np.float64)
    sq = (f ** 2).sum(1)
    med = None

    def dist(j):
        nonlocal med
        d = sq + sq[j] - 2 * f @ f[j]
        if med is None:
            med = max(np.median(d[d > 0]), 1e-9)
        out = lam[2] * (1 - np.exp(-d / med))
        if pool.group is not None and (lam[0] or lam[1]):
            g = pool.group
            same = g[:, 0] == g[j, 0]
            out = out + lam[0] * (1 - np.exp(-(~same).astype(float))) \
                + lam[1] * (1 - np.exp(-np.where(same, np.abs(g[:, 1] - g[j, 1]) / max(g[:, 1].max(), 1), 1.0)))
        return out
    lab = np.asarray(list(labeled), dtype=int)
    d = np.full(pool.N, np.inf)
    for i in lab:
        d = np.minimum(d, dist(i))
    if len(lab) == 0:
        d[:] = 1.0
    free = np.zeros(pool.N, bool)
    free[_free(pool, labeled)] = True
    out = []
    for _ in range(n):
        j = int(np.argmax(np.where(free, d, -np.inf)))
        out.append(j)
        free[j] = False
        d = np.minimum(d, dist(j))
    return np.array(out)


# ---------------------------------------------------------------- VFM subset selection (Keser et al.)
def vfmsel(pool, labeled, n, seed=0, minpts=3, noise_frac=0.1, **kw):
    """CLIP-embedding + DBSCAN subset selection (IEEE IV 2025), one-shot, label-free. Per cluster keep floor(alpha |C|) (>=1) points closest to the
    centroid (cosine), alpha = n / |pool|; DBSCAN noise points are kept as their own singletons. eps is bisected so that noise ~ noise_frac * n
    (how eps was set is 'not stated' in the paper); the result is trimmed / topped up (farthest-first) to exactly n.
    ADAPT: no contrastive fine-tuning (stage A: tau, epochs, augmentations are 'not stated'); pooled V-JEPA feature instead of a CLIP embedding.
    Run on the unselected pool each round: a non-adaptive diversity baseline."""
    from sklearn.cluster import DBSCAN
    rng = np.random.RandomState(seed)
    u = _free(pool, labeled)
    E = pool.feat[u].astype(np.float64)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    alpha = n / len(u)
    lo, hi = 1e-3, 2.0
    for _ in range(14):
        eps = 0.5 * (lo + hi)
        lab = DBSCAN(eps=eps, min_samples=minpts).fit_predict(E)
        if (lab == -1).sum() > noise_frac * n:
            lo = eps
        else:
            hi = eps
    lab = DBSCAN(eps=hi, min_samples=minpts).fit_predict(E)
    chosen = []
    for c in sorted(set(lab.tolist()) - {-1}):
        idx = np.where(lab == c)[0]
        mu = E[idx].mean(0)
        mu = mu / np.linalg.norm(mu)
        order = idx[np.argsort(-(E[idx] @ mu))]
        chosen += order[:max(1, int(np.floor(alpha * len(idx))))].tolist()
    chosen += np.where(lab == -1)[0].tolist()
    chosen = list(dict.fromkeys(chosen))
    if len(chosen) > n:
        chosen = [chosen[i] for i in sorted(rng.choice(len(chosen), n, replace=False))]
    if len(chosen) < n:
        cs = set(chosen)
        left = [i for i in range(len(u)) if i not in cs]
        d = np.full(len(u), np.inf)
        for c in chosen:
            d = np.minimum(d, ((E - E[c]) ** 2).sum(1))
        while len(chosen) < n:
            j = max(left, key=lambda i: d[i])
            chosen.append(j)
            left.remove(j)
            d = np.minimum(d, ((E - E[j]) ** 2).sum(1))
    return u[np.array(chosen[:n])]


# ---------------------------------------------------------------- PPAL
def ppal(pool, labeled, n, seed=0, delta=4, iters=100, **kw):
    """PPAL (Yang et al., CVPR 2024): (1) uncertainty = sum over boxes of classification entropy x class weight; keep the top delta*n images;
    (2) diversity = k-center-greedy seeding then `iters` rounds of k-medoids on a pairwise image distance (category-conditioned matching similarity).
    ADAPT (no classes at selection time -> class weight w=1): uncertainty = pool.ent_sum (mean over windows of the summed per-object binary entropy);
    image distance = 1 - cosine of the pooled variant features (window-level matching is not used)."""
    u = _free(pool, labeled)
    unc = np.asarray(pool.ent_sum if getattr(pool, 'ent_sum', None) is not None else pool.ent, dtype=np.float64)[u]
    k = min(len(u), delta * n)
    cand = u[np.argsort(-unc)[:k]]
    F = pool.feat[cand].astype(np.float64)
    F = F / np.linalg.norm(F, axis=1, keepdims=True)
    Dm = 1.0 - F @ F.T
    rng = np.random.RandomState(seed)
    med = [int(rng.randint(k))]
    dmin = Dm[med[0]].copy()
    while len(med) < n:
        j = int(np.argmax(dmin))
        med.append(j)
        dmin = np.minimum(dmin, Dm[j])
    med = np.array(med)
    for _ in range(iters):
        a = np.argmin(Dm[:, med], axis=1)
        new = med.copy()
        for c in range(n):
            idx = np.where(a == c)[0]
            if len(idx):
                new[c] = idx[np.argmin(Dm[np.ix_(idx, idx)].sum(1))]
        if (new == med).all() or len(set(new.tolist())) < n:
            break
        med = new
    return cand[med]


# ---------------------------------------------------------------- UMD
def umd(pool, labeled, n, seed=0, delta=6, clusters=5, tau=0.2, **kw):
    """UMD (Wang et al., CVPR 2025): (1) top delta*n by uncertainty U = (1 + fn_pred) * entropy; (2) k-means (5 clusters) and a greedy pick that
    maximises prototype coverage. ADAPT: entropy = pool.ent; fn_pred (predicted count of missed risk objects) = pool.fn if given else 0 (the paper's
    regressor needs a detection stage; its definition for risk tubes is open); prototypes = the delta*n candidates' pooled features; a candidate covers
    a prototype when cosine >= tau; the greedy pick maximises newly covered prototypes, cycling over the k-means clusters so each is represented."""
    rng = np.random.RandomState(seed)
    u = _free(pool, labeled)
    fn = np.asarray(pool.fn, dtype=np.float64)[u] if getattr(pool, 'fn', None) is not None else np.zeros(len(u))
    U = (1.0 + fn) * np.asarray(pool.ent, dtype=np.float64)[u]
    k = min(len(u), delta * n)
    cand = u[np.argsort(-U)[:k]]
    F = pool.feat[cand].astype(np.float64)
    F = F / np.linalg.norm(F, axis=1, keepdims=True)
    from sklearn.cluster import KMeans
    lab = KMeans(clusters, n_init=3, random_state=seed).fit_predict(F)
    cover = (F @ F.T) >= tau
    covered = np.zeros(k, bool)
    chosen = []
    left = np.ones(k, bool)
    order = [c for c in range(clusters)]
    t = 0
    while len(chosen) < n:
        c = order[t % clusters]
        t += 1
        m = left & (lab == c)
        if not m.any():
            if not left.any():
                break
            m = left
        gain = (cover & ~covered[None, :]).sum(1)
        gain = np.where(m, gain, -1)
        j = int(np.argmax(gain))
        chosen.append(j)
        left[j] = False
        covered |= cover[j]
    return cand[np.array(chosen)]


METHODS = {'random': random_sel, 'coreset': coreset, 'vaal': vaal, 'sift': sift, 'activead': activead, 'sead': sead, 'crb': crb,
           'kecor': kecor, 'div3d': div3d, 'vfmsel': vfmsel, 'ppal': ppal, 'umd': umd}


def select(name, pool, labeled, n, seed=0, **kw):
    return _check(METHODS[name](pool, labeled, n, seed=seed, **kw), pool, labeled, n)


# User 12-03: a baseline whose selection mechanism conflicts with the shared experimental setting (whole-scenario unit, random stage 1,
# 10%->20%->30% with retraining, no labels of unselected scenarios, no side information that other methods lack) is excluded.
# Excluded: crb (needs object classes + LiDAR point density), ppal (needs object classes / class-conditioned matching), umd (needs a detection stage
# and a missed-object regressor), div3d (spatial/temporal terms need GPS + timestamps; feature-only it equals coreset).
RUN_SET = ['random', 'coreset', 'vaal', 'sift', 'sead', 'kecor', 'vfmsel']
EXCLUDED = {'crb': 'needs object classes and LiDAR point density', 'ppal': 'needs object classes (class-conditioned matching, class weights)',
            'umd': 'needs a detection stage and a missed-object regressor', 'activead': 'planning-specific criteria (ego trajectory, collision, agent trajectory) have no counterpart; only its 2-stage protocol is kept (user 12-03)', 'div3d': 'spatial/temporal terms need GPS+timestamps; feature-only == coreset'}
