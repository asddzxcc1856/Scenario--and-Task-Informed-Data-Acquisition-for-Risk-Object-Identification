"""CPU-only tests + sensitivity check for sead_recon.py (synthetic data)."""
import os, sys, itertools
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
from scipy.stats import wasserstein_distance, spearmanr
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sead_recon as S

rng = np.random.RandomState(0)

def test_emd():
    # 1-D, equal and unequal sizes, vs scipy wasserstein_distance
    for _ in range(30):
        n, m = rng.randint(1, 9), rng.randint(1, 9)
        a, b = rng.randn(n), rng.randn(m) + rng.rand()
        np.testing.assert_allclose(S.emd_set(a[:, None], b[:, None]), wasserstein_distance(a, b), atol=1e-7)
    # weighted 1-D
    a, b = rng.randn(5), rng.randn(4); wa, wb = rng.rand(5), rng.rand(4)
    np.testing.assert_allclose(S.emd_set(a[:, None], b[:, None], wa, wb), wasserstein_distance(a, b, wa, wb), atol=1e-7)
    # multi-D equal size == Hungarian mean cost
    for _ in range(20):
        n = rng.randint(2, 10); A, B = rng.randn(n, 6), rng.randn(n, 6)
        C = np.linalg.norm(A[:, None] - B[None], axis=-1); r, c = linear_sum_assignment(C)
        np.testing.assert_allclose(S.emd_set(A, B), C[r, c].mean(), atol=1e-9)
        # LP path must agree with Hungarian path (force LP via tiny weight perturbation-free uneven split trick: duplicate points)
        np.testing.assert_allclose(S.emd_set(np.vstack([A, A]), np.vstack([B, B])), C[r, c].mean(), atol=1e-7)
    # unequal multi-D: replicate points to common size (n*m) -> Hungarian exact
    A, B = rng.randn(3, 4), rng.randn(2, 4)
    Ar, Br = np.repeat(A, 2, 0), np.repeat(B, 3, 0)
    C = np.linalg.norm(Ar[:, None] - Br[None], axis=-1); r, c = linear_sum_assignment(C)
    np.testing.assert_allclose(S.emd_set(A, B), C[r, c].mean(), atol=1e-7)
    # properties: identity 0, symmetry, L1 ground vs hungarian
    np.testing.assert_allclose(S.emd_set(A, A), 0, atol=1e-9)
    np.testing.assert_allclose(S.emd_set(A, B), S.emd_set(B, A), atol=1e-7)
    # 1-D hist EMD == scipy on bin positions
    u, v = rng.randn(8), rng.randn(8)
    sm = lambda x: np.exp(x) / np.exp(x).sum()
    np.testing.assert_allclose(S.emd_hist1d(u, v), wasserstein_distance(np.arange(8), np.arange(8), sm(u), sm(v)) * 1.0, atol=1e-9)
    print("EMD tests OK")

def test_shapes_and_api():
    T = 7
    ag = (rng.randn(T, 5, 12), rng.rand(T, 5) > .3); sc = rng.randn(T, 4, 20)
    r = S.feature_shift(ag, sc, fdim=4)
    assert r["fs_t"].shape == (T - 1,) and abs(r["fs_sum"] - r["fs_t"].sum()) < 1e-12
    np.testing.assert_allclose(r["fs_t"], r["fs_a"] + r["fs_m"])
    # manual single-frame check, agent stream with mask
    R = S.reduce_dim(ag[0], "group_mean", 4); v = ag[1]
    man = S.emd_set(R[3][v[3]], R[2][v[2]])
    np.testing.assert_allclose(r["fs_a"][2], man)
    # scene given as [T,D]
    S.feature_shift(None, rng.randn(T, 20)); S.feature_shift(rng.randn(T, 3, 8), None)
    # constant sequence -> zero shift
    z = S.feature_shift(np.ones((T, 3, 8)), np.ones((T, 2, 8)))
    assert z["fs_sum"] == 0
    # rank: distinct, unlabeled only, descending
    P = 20; A = [rng.randn(rng.randint(5, 15), 5, 12) * rng.rand() for _ in range(P)]; M = [rng.randn(len(a), 3, 16) * rng.rand() for a in A]
    lab = np.array([0, 3, 7]); o = S.rank(A, M, lab, 6)
    assert len(set(o)) == 6 and not set(o) & set(lab)
    sc_ = S.scores(A, M)["sum"]; assert np.all(np.diff(sc_[o]) <= 1e-12)
    o2 = S.rank(A, M, np.isin(np.arange(P), lab), 6); assert (o == o2).all()
    print("API tests OK; top-6:", o)

def synth(P=80, seed=1):
    """Pool where scenarios differ in dynamics (drift of objects, number of valid objects, scene change) and length (T in 20..120)."""
    g = np.random.RandomState(seed); A, M = [], []
    for _ in range(P):
        T = g.randint(20, 121); N = 12; amp_a, amp_m = g.rand() * 1.5, g.rand() * 1.5
        base = g.randn(1, N, 64) * 1.0
        a = base + np.cumsum(g.randn(T, N, 64) * 0.15 * amp_a, 0) + g.randn(T, N, 64) * 0.05
        nv = g.randint(2, N + 1, size=T) if g.rand() < .5 else np.full(T, g.randint(2, N + 1))
        v = np.arange(N)[None] < nv[:, None]
        m = np.cumsum(g.randn(T, 4, 96) * 0.1 * amp_m, 0) + g.randn(1, 4, 96)
        A.append((a, v)); M.append(m)
    return A, M

def sensitivity():
    A, M = synth(); lab = np.arange(0, 80, 8); n = 12
    base = S.scores(A, M)
    ref = S.rank(None, None, lab, n, precomputed=base)
    print(f"\nSensitivity (P=80, 10 labeled, top-{n}); overlap with default [group_mean F'=16, L2, set-EMD, sum, A&M]; spearman on all unlabeled scores")
    u = S._free(80, lab)
    def run(name, length_norm=False, **kw):
        sc = S.scores(A, M, **kw); o = S.rank(None, None, lab, n, length_norm, precomputed=sc)
        s = sc["mean"] if length_norm else sc["sum"]
        rho = spearmanr(s[u], base["sum"][u])[0]
        print(f"  {name:42s} overlap {len(set(o) & set(ref)):2d}/{n}  rho {rho:+.3f}")
    run("default")
    run("reduce=mean (F'=1)", reduce="mean")
    run("reduce=group_mean F'=4", fdim=4)
    run("reduce=group_mean F'=48", fdim=48)
    run("reduce=randproj F'=16", reduce="randproj")
    run("reduce=none (F'=F)", reduce="none")
    run("ground=l1", ground="l1")
    run("normalise=l2 (feature unit-norm)", normalise="l2")
    run("emd_mode=hist1d (our old interpretation)", emd_mode="hist1d")
    run("stream_scale=std (balance agent/map)", stream_scale="std")
    run("form=agent only", form="agent")
    run("form=map only", form="map")
    run("form=bev (map, no reduction)", form="bev")
    run("LENGTH-NORM mean", length_norm=True)
    d = S.rank_both(A, M, lab, n)
    print(f"  sum vs length-normalised: {d['n_differ']}/{n} of top-{n} differ; corr(T, score_sum) = {np.corrcoef(d['scores']['T'], d['scores']['sum'])[0,1]:+.2f}")
    # empty-set choice: scenarios where an object set empties
    print("  (empty-set contributes 0: only matters when a frame has 0 valid objects; synthetic pool has >=2)")

if __name__ == "__main__":
    test_emd(); test_shapes_and_api(); sensitivity()
