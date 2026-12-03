"""CPU-only checks of the baseline selectors on synthetic embeddings: valid output (n distinct, unlabelled), determinism, interface.
Does not use real data, checkpoints or the official repositories."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "selection"))
import refm_selectors as S  # noqa: E402


@pytest.fixture(scope="module")
def pool():
    rng = np.random.RandomState(0)
    n, d, c = 400, 64, 8
    cen = rng.randn(c, d)
    cen /= np.linalg.norm(cen, axis=1, keepdims=True)
    f = cen[rng.randint(0, c, n)] + 0.3 * rng.randn(n, d) / np.sqrt(d) * 4
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    seq = [f[i][None] + 0.05 * rng.randn(int(rng.randint(5, 30)), d) / np.sqrt(d) * 4 for i in range(n)]
    return S.Pool(
        f, seq=seq, ent=rng.rand(n), ent_sum=rng.rand(n) * 3, maxr=rng.rand(n), tc=rng.rand(n),
        bins=rng.poisson(3, (n, 6)), obj=[rng.gamma(2, 500, int(rng.randint(0, 10))) for _ in range(n)],
        y=rng.rand(n, 16).astype(np.float32), group=np.stack([rng.randint(0, 5, n), rng.randint(0, 30, n)], 1))


@pytest.mark.parametrize("name", ["random", "coreset", "sift", "activead", "sead", "crb", "div3d", "vfmsel", "ppal", "umd"])
def test_valid_and_deterministic(pool, name):
    labeled = S.random_sel(pool, [], 40, seed=1)
    a = S.select(name, pool, labeled, 40, seed=0)
    b = S.select(name, pool, labeled, 40, seed=0)
    assert len(set(a.tolist())) == 40 and not set(a.tolist()) & set(labeled.tolist())
    assert (a == b).all()


@pytest.mark.parametrize("name", ["vaal", "kecor"])
def test_torch_selectors(pool, name):
    pytest.importorskip("torch")
    labeled = S.random_sel(pool, [], 40, seed=1)
    kw = {"vaal": dict(epochs=3)}.get(name, {})
    a = S.select(name, pool, labeled, 20, seed=0, **kw)
    assert len(set(a.tolist())) == 20 and not set(a.tolist()) & set(labeled.tolist())


def test_activead_is_top_scores(pool):
    labeled = S.random_sel(pool, [], 40, seed=1)
    u = S._free(pool, labeled)
    score = S._minmax(pool.maxr[u]) + S._minmax(pool.ent[u])
    assert set(S.select("activead", pool, labeled, 25)) == set(u[np.argsort(-score)[:25]])


def test_excluded_methods_are_declared():
    assert set(S.EXCLUDED) >= {"crb", "ppal", "umd", "div3d", "activead"}
    assert set(S.RUN_SET).isdisjoint(S.EXCLUDED)
