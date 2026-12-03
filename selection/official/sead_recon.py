"""SEAD (Jiang et al. 2025, arXiv:2503.11062) -- Faithful Adaptation, reconstructed from the paper (no public code exists).

What the paper states (Sec. 3.3, Eq. 2-3, Alg. 1, Sec. 4.1, Fig. 3, Fig. 5):
  * per frame t of a clip there is an agent feature F_a,t and a map feature F_m,t (agent/map queries over BEV features);
  * F -> F' dimension reduction ("project F_a into a lower-dimensional space"; Sec. 4.1: "reduce EMD complexity by averaging the elements");
  * FS = EMD(F_cur, F_prev) between two CONSECUTIVE frames (Rubner 2000), for agent (FS_a) and map (FS_m);
  * FS_s = sum_t (FS_a,t + FS_m,t)                       (Eq. 3, plain sum over the clip);
  * clips sorted by FS_s descending, top n taken (n = phase budget).
  * Fig. 5 compares two FS forms only: "BEV" (FS directly on the BEV feature) and "A&M" (agent + map); A&M is the default.
Everything else (ground metric, weights, reduction operator, set size handling, scaling between streams, first frame, ...) is NOT STATED
and is marked 'NOT STATED - our choice' below.

Intentional deviations (only these two): no key-frame trimming (Eq. 4); no stratified initial round (stage 1 is a shared random set).
Our unit is the whole scenario.

INPUT SHAPES (extraction is done elsewhere)
  per scenario s with T_s windows (a window = SEAD's "frame"):
    agent item : ndarray [T, N, Da]  (N object slots, e.g. 40 decoder queries, Da=256)   -> all slots valid
                 or tuple (feat [T, N, Da], valid [T, N] bool)                             -> masked to valid objects
                 or None (agent stream skipped)
    scene item : ndarray [T, M, Dm]  (M map cells, e.g. encoder tokens avg-pooled spatially to a small grid, Dm=768)
                 or ndarray [T, Dm]  (M = 1, a single pooled vector)  or None (map stream skipped)
  per_scenario_agent / per_scenario_scene : sequences (list) of these items, same length P (= pool size, labeled + unlabeled).
  labeled : int indices or bool mask [P] of already-labelled scenarios (never returned).
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment, linprog
from scipy.sparse import coo_matrix

# ------------------------------------------------------------------ dimension reduction F -> F'
def reduce_dim(X, mode="group_mean", fdim=16, seed=0):
    """X [..., D] -> [..., F'].
    NOT STATED - our choice: paper says only 'dimension reduction' / 'averaging the elements'.
      group_mean (default): average contiguous channel groups, D -> fdim  (the most literal reading of 'averaging the elements';
                            fdim=16 is our choice; fdim=1 == 'mean' = full average to a scalar)
      mean      : average all channels -> 1 scalar
      randproj  : fixed Gaussian random projection to fdim (alternative reduction, for sensitivity)
      none      : no reduction (F' = F)"""
    X = np.asarray(X, dtype=np.float64)
    D = X.shape[-1]
    if mode == "none":
        return X
    if mode == "mean":
        return X.mean(-1, keepdims=True)
    if mode == "group_mean":
        f = min(fdim, D)
        parts = np.array_split(np.arange(D), f)
        return np.stack([X[..., p].mean(-1) for p in parts], -1)
    if mode == "randproj":
        R = np.random.RandomState(seed).randn(D, min(fdim, D)) / np.sqrt(min(fdim, D))
        return X @ R
    raise ValueError(mode)


# ------------------------------------------------------------------ EMD between two sets of vectors
def _cost(A, B, ground):
    d = A[:, None, :] - B[None, :, :]
    if ground == "l2":
        return np.sqrt((d ** 2).sum(-1))
    if ground == "l1":
        return np.abs(d).sum(-1)
    raise ValueError(ground)


def emd_set(A, B, wa=None, wb=None, ground="l2"):
    """Exact Earth Mover's Distance (Rubner 2000) between two weighted point sets A [n,F'], B [m,F'].
    Signature weights are normalised to total mass 1, so EMD = total cost / total flow (Rubner's definition) = min_{flow} sum f_ij c_ij.
    Equal size + uniform weights -> assignment problem (Hungarian, exact, = mean matched distance); otherwise transport LP (HiGHS).
    NOT STATED - our choice: ground distance = L2 on the reduced vectors (l1 option), uniform weights, empty-set handling below."""
    A = np.asarray(A, np.float64); B = np.asarray(B, np.float64)
    n, m = len(A), len(B)
    if n == 0 or m == 0:
        return 0.0          # NOT STATED - our choice: an empty set (no valid object) contributes no shift
    wa = np.full(n, 1.0 / n) if wa is None else np.asarray(wa, np.float64) / np.sum(wa)
    wb = np.full(m, 1.0 / m) if wb is None else np.asarray(wb, np.float64) / np.sum(wb)
    C = _cost(A, B, ground)
    if n == m and np.allclose(wa, 1.0 / n) and np.allclose(wb, 1.0 / m):
        r, c = linear_sum_assignment(C)
        return float(C[r, c].mean())
    # transport LP: min <C,F>, F 1 = wa, F^T 1 = wb, F >= 0
    rows = np.concatenate([np.repeat(np.arange(n), m), n + np.tile(np.arange(m), n)])
    cols = np.concatenate([np.arange(n * m), np.arange(n * m)])
    Aeq = coo_matrix((np.ones(2 * n * m), (rows, cols)), shape=(n + m, n * m)).tocsr()
    res = linprog(C.ravel(), A_eq=Aeq, b_eq=np.concatenate([wa, wb]), bounds=(0, None), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return float(res.fun)


def emd_hist1d(u, v):
    """ALTERNATIVE interpretation (our earlier simplified code, not the paper's primary): treat the reduced vector of one frame as a 1-D
    histogram over its F' bins (softmax -> distribution) and use 1-D EMD = sum |CDF diff|."""
    def sm(x):
        e = np.exp(x - x.max()); return e / e.sum()
    return float(np.abs(np.cumsum(sm(u)) - np.cumsum(sm(v))).sum())


# ------------------------------------------------------------------ per-stream consecutive-frame shift
def _stream_shift(seq, valid, reduce, fdim, ground, emd_mode, normalise, seed):
    """seq [T,N,D], valid [T,N] bool -> FS [T-1]  (FS_t = EMD(F_t, F_{t-1}) for t = 2..T)."""
    seq = np.asarray(seq, np.float64)
    if seq.ndim == 2:
        seq = seq[:, None, :]
    T = seq.shape[0]
    if valid is None:
        valid = np.ones(seq.shape[:2], bool)
    if normalise == "l2":                 # NOT STATED - our choice: default 'none' (raw features)
        seq = seq / (np.linalg.norm(seq, axis=-1, keepdims=True) + 1e-8)
    R = reduce_dim(seq, reduce, fdim, seed)
    out = np.zeros(max(T - 1, 0))
    for t in range(1, T):
        a, b = R[t][valid[t]], R[t - 1][valid[t - 1]]
        if emd_mode == "set":
            out[t - 1] = emd_set(a, b, ground=ground)
        elif emd_mode == "hist1d":
            out[t - 1] = emd_hist1d(a.mean(0), b.mean(0)) if len(a) and len(b) else 0.0
        else:
            raise ValueError(emd_mode)
    return out


def _unpack(a):
    if a is None:
        return None, None
    if isinstance(a, tuple):
        return a[0], a[1]
    return a, None


def feature_shift(agent_seq, scene_seq, form="am", reduce="group_mean", fdim=16, ground="l2", emd_mode="set",
                  normalise="none", scale=(1.0, 1.0), seed=0):
    """Feature shift of ONE scenario. Returns dict:
        fs_a [T-1], fs_m [T-1]   per-frame EMD of agent / map stream   (FS_a,t, FS_m,t)
        fs_t [T-1]               fs_a + fs_m (per frame, paper Eq. 3 summand)
        fs_sum  = sum_t fs_t     (PRIMARY, paper Eq. 3)        fs_mean = fs_sum / (T-1)   (length-normalised variant)
    form: 'am'    agent + map (paper default, 'A&M' in Fig. 5)
          'bev'   paper's other named form, 'BEV' (FS on the whole scene feature, no key-element split): our analogue = map/scene stream only,
                  with NO dimension reduction (full F), i.e. direct feature-map EMD (expensive; pass a coarse grid)
          'agent' / 'map'  single-stream ablations (not in the paper)
    scale=(sa, sm): NOT STATED - our choice (1,1): the paper sums FS_a + FS_m unscaled. Pool-level re-scaling is in rank(stream_scale='std')."""
    ag, av = _unpack(agent_seq)
    sc, sv = _unpack(scene_seq)
    kw = dict(ground=ground, emd_mode=emd_mode, normalise=normalise, seed=seed)
    T = len(ag) if ag is not None else len(sc)
    fa = np.zeros(max(T - 1, 0)); fm = np.zeros_like(fa)
    if form in ("am", "agent") and ag is not None:
        fa = _stream_shift(ag, av, reduce, fdim, **kw)
    if form in ("am", "map") and sc is not None:
        fm = _stream_shift(sc, sv, reduce, fdim, **kw)
    if form == "bev":
        fm = _stream_shift(sc, sv, "none", fdim, **kw)
    ft = scale[0] * fa + scale[1] * fm   # frame 1 has no predecessor: sum runs over t=2..T (NOT STATED - our choice; equivalent to FS_1 = 0)
    s = float(ft.sum())
    return dict(fs_a=fa, fs_m=fm, fs_t=ft, fs_sum=s, fs_mean=s / max(len(ft), 1))


# ------------------------------------------------------------------ pool-level ranking
def scores(per_scenario_agent, per_scenario_scene, stream_scale="none", **kw):
    """Per-scenario dict arrays: sum (Eq. 3), mean (length-normalised), a_sum, m_sum, T.
    stream_scale: 'none' (paper: plain sum, default) | 'std' (NOT STATED - sensitivity option: divide each stream's per-frame FS by its
    pool-wide mean so neither stream dominates)."""
    P = len(per_scenario_agent) if per_scenario_agent is not None else len(per_scenario_scene)
    ag = per_scenario_agent if per_scenario_agent is not None else [None] * P
    sc = per_scenario_scene if per_scenario_scene is not None else [None] * P
    res = [feature_shift(ag[i], sc[i], **kw) for i in range(P)]
    fa = np.array([r["fs_a"].sum() for r in res]); fm = np.array([r["fs_m"].sum() for r in res])
    Ts = np.array([max(len(r["fs_t"]), 1) for r in res], float)
    if stream_scale == "std":
        ma = np.concatenate([r["fs_a"] for r in res]).mean() or 1.0
        mm = np.concatenate([r["fs_m"] for r in res]).mean() or 1.0
        fa, fm = fa / ma, fm / mm
    tot = fa + fm
    return dict(sum=tot, mean=tot / Ts, a_sum=fa, m_sum=fm, T=Ts)


def _free(P, labeled):
    lab = np.zeros(P, bool)
    labeled = np.asarray(labeled)
    if labeled.dtype == bool:
        lab |= labeled
    elif labeled.size:
        lab[labeled.astype(int)] = True
    return np.where(~lab)[0]


def rank(per_scenario_agent, per_scenario_scene, labeled, n, length_norm=False, stream_scale="none", precomputed=None, **kw):
    """Ordered indices (length n) of distinct UNLABELLED scenarios by descending FS_s. length_norm=False -> paper Eq. 3 (sum, PRIMARY);
    True -> mean over frame pairs. `precomputed` = output of scores() to avoid recomputing. Ties broken by lower index (stable)."""
    sc = precomputed if precomputed is not None else scores(per_scenario_agent, per_scenario_scene, stream_scale, **kw)
    s = sc["mean"] if length_norm else sc["sum"]
    u = _free(len(s), labeled)
    if n > len(u):
        raise ValueError(f"n={n} > unlabeled pool {len(u)}")
    return u[np.argsort(-s[u], kind="stable")[:n]]


def rank_both(per_scenario_agent, per_scenario_scene, labeled, n, **kw):
    """Primary (sum) and length-normalised (mean) top-n side by side; reports how many of the top-n differ (we do not choose between them)."""
    sc = scores(per_scenario_agent, per_scenario_scene, kw.pop("stream_scale", "none"), **kw)
    a = rank(None, None, labeled, n, False, precomputed=sc)
    b = rank(None, None, labeled, n, True, precomputed=sc)
    return dict(sum=a, mean=b, n_differ=int(n - len(set(a) & set(b))), scores=sc)
