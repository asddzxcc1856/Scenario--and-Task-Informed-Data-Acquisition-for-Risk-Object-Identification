import time, numpy as np, sys
sys.path.insert(0, '.')
import refm_selectors as S
rng = np.random.RandomState(0)
N, D, C = 1200, 768, 12
cen = rng.randn(C, D); cen /= np.linalg.norm(cen, axis=1, keepdims=True)
cl = rng.randint(0, C, N)
f = cen[cl] + 0.35 * rng.randn(N, D) / np.sqrt(D) * 4
f /= np.linalg.norm(f, axis=1, keepdims=True)
T = rng.randint(20, 80, N)
seq = [f[i][None] + 0.05 * rng.randn(T[i], D) / np.sqrt(D) * 4 for i in range(N)]
ent = rng.rand(N); maxr = rng.rand(N); tc = rng.rand(N)
bins = rng.poisson(3, (N, 6)); obj = [rng.gamma(2, 500, rng.randint(0, 12)) for _ in range(N)]
y = np.concatenate([maxr[:, None] * np.ones((1, 8)), ent[:, None] * np.ones((1, 8))], 1).astype(np.float32) + 0.05 * rng.randn(N, 16).astype(np.float32)
group = np.stack([rng.randint(0, 7, N), rng.randint(0, 50, N)], 1)
pool = S.Pool(f, seq=seq, ent=ent, maxr=maxr, tc=tc, bins=bins, obj=obj, y=y, group=group)
lab = S.random_sel(pool, [], 120, seed=1)
n = 120

def cover(sel):
    s = np.concatenate([lab, sel]); d = ((f[:, None] - f[s][None]) ** 2).sum(-1).min(1); return d.max(), d.mean()
res = {}
for name in S.METHODS:
    kw = {'vaal': dict(epochs=15)}.get(name, {})
    t = time.time(); sel = S.select(name, pool, lab, n, seed=0, **kw); dt = time.time() - t
    sel2 = S.select(name, pool, lab, n, seed=0, **kw)
    print('%-9s ok  %.1fs  deterministic=%s  coverage(max,mean sq dist)=%.3f %.3f  clusters hit=%d/%d' % (name, dt, bool((sel == sel2).all()), *cover(sel), len(set(cl[sel])), C))
for name, kw in [('activead', dict(variant='v2')), ('sead', dict(normalise='mean')), ('div3d', dict(lam=(1, 1, 1)))]:
    sel = S.select(name, pool, lab, n, seed=0, **kw); print(name, kw, 'ok')
# sanity: activead picks the highest scores
u = S._free(pool, lab); L = S._minmax(maxr[u]) + S._minmax(ent[u]); top = set(u[np.argsort(-L)[:n]]); print('activead top-n matches formula:', top == set(S.select('activead', pool, lab, n)))
