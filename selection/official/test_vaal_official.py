"""CPU validation: (a) official sampler rule == ours; (b) synthetic labelled-vs-unlabelled sanity; rank() timing."""
import os, sys, time, json
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vaal_official as V

def synth(kind, n, rng):
    g = np.linspace(0, 1, 32)[None, :, None] * np.ones((1, 32, 32))
    if kind == 'A':   # warm vertical gradient
        a = np.concatenate([0.8 * g, 0.3 * np.ones((1, 32, 32)), 0.1 * np.ones((1, 32, 32))], 0)[None].repeat(n, 0)
    else:             # cold high-frequency checker
        c = ((np.indices((32, 32)).sum(0) // 4) % 2).astype(float)[None]
        a = np.concatenate([0.1 * np.ones((1, 32, 32)), 0.3 * np.ones((1, 32, 32)), 0.9 * c], 0)[None].repeat(n, 0)
    a = a + 0.03 * rng.randn(*a.shape)
    return (np.clip(a, 0, 1).transpose(0, 2, 3, 1) * 255).astype(np.uint8)

res = {}
rng = np.random.RandomState(0)
Xl = synth('A', 96, rng); Xu = np.concatenate([synth('A', 48, rng), synth('B', 48, rng)])
t = time.time()
vae, disc = V.train_vaal(Xl, Xu, seed=0, batch_size=32, epochs=100, max_iters=60)
res['train_s_60iters_bs32'] = time.time() - t
sc = V.score_frames(vae, disc, Xu, seed=0, batch_size=32)
res['mean_D_unl_like_labelled'] = float(sc[:48].mean()); res['mean_D_unl_other'] = float(sc[48:].mean())
sel = V.official_sample(vae, disc, Xu, 48, seed=0, batch_size=32)
res['(b) frac of 48 official-selected frames from the visibly-different half'] = float((np.asarray(sel) >= 48).mean())
from sklearn.metrics import roc_auc_score
res['(b) AUC (other lower than labelled-like)'] = float(roc_auc_score(np.r_[np.zeros(48), np.ones(48)], -sc))

# (a) identical D outputs (eval BN, fixed order): official sampler vs our argsort rule
vae.eval()
dl = torch.utils.data.DataLoader(V._FrameDS(Xu), batch_size=32, shuffle=False)
off = V._vsampler.AdversarySampler(30).sample(vae, disc, dl, False)
with torch.no_grad():
    d = np.concatenate([disc(vae(V._to_tensor(Xu[i:i + 32]))[2]).view(-1).numpy() for i in range(0, len(Xu), 32)])
ours = np.argsort(d, kind='stable')[:30]
res['(a) official topk set == our argsort set'] = bool(set(np.asarray(off).tolist()) == set(ours.tolist()))
res['(a) same order'] = bool(list(np.asarray(off)) == list(ours))

import tempfile
from PIL import Image
root = tempfile.mkdtemp(prefix='vaaltest_', dir=os.environ.get('VT_TMP', '/tmp'))
dirs = []
for i in range(24):
    d_ = os.path.join(root, 'sc%02d' % i); os.makedirs(d_ + '/rgb_front'); dirs.append(d_)
    big = synth('B' if i >= 18 else 'A', 10, rng)
    for j in range(10):
        Image.fromarray(big[j]).resize((160, 90)).save('%s/rgb_front/%04d.jpg' % (d_, 1 + 5 * j))
lab = list(range(12))
t = time.time(); r = V.rank(dirs, lab, 6, seed=0, cache_dir=root + '/cache', batch_size=32, max_iters=60); res['rank_first_s'] = time.time() - t
t = time.time(); r2 = V.rank(dirs, lab, 6, seed=0, cache_dir=root + '/cache', batch_size=32, max_iters=60); res['rank_cached_s'] = time.time() - t
res['(b) rank(): selected'] = r.tolist(); res['(b) rank(): all 6 are the visibly-different scenarios 18-23'] = bool(set(r.tolist()) == set(range(18, 24)))
res['rank distinct+unlabelled'] = bool(len(set(r.tolist())) == 6 and not set(r.tolist()) & set(lab))
res['rank deterministic same seed'] = bool((r == r2).all())
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'validation_vaal.json'), 'w'), indent=1)
