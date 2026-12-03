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
HP = dict(beta=0.01, adversary_param=25.0, batch_size=16, epochs=100, max_iters=300)   # test-only deviation, see README (official defaults do not separate at this tiny scale)
import tempfile
from PIL import Image
from sklearn.metrics import roc_auc_score
rng = np.random.RandomState(0)
root = tempfile.mkdtemp(prefix='vaaltest_', dir=os.environ.get('VT_TMP', '/tmp'))
dirs = []
for i in range(24):
    d_ = os.path.join(root, 'sc%02d' % i); os.makedirs(d_ + '/rgb_front'); dirs.append(d_)
    big = synth('B' if i >= 18 else 'A', 10, rng)       # 10 jpgs -> 8 windows (last frame of each 3-frame window = files[2:])
    for j in range(10):
        Image.fromarray(big[j]).resize((160, 90)).save('%s/rgb_front/%04d.jpg' % (d_, 1 + 5 * j))
t = time.time(); fr = V.cache_frames(dirs, root + '/cache'); res['cache_first_s'] = time.time() - t
t = time.time(); V.cache_frames(dirs, root + '/cache'); res['cache_reload_s'] = time.time() - t
res['frames_per_scenario'] = [len(f) for f in fr][:3]
lab = list(range(12))
t = time.time()
per, vae, disc, Xu = V.frame_scores(dirs, lab, seed=0, cache_dir=root + '/cache', return_models=True, **HP)
res['train+score_s'] = time.time() - t
r = V.rank_from_scores(per, lab, 6)
res['(b) rank selected'] = r.tolist()
res['(b) all 6 selected are the visibly-different scenarios 18-23'] = bool(set(r.tolist()) == set(range(18, 24)))
res['(b) rank distinct+unlabelled'] = bool(len(set(r.tolist())) == 6 and not set(r.tolist()) & set(lab))
unl_sc = np.concatenate([per[i] for i in range(12, 24)])
res['mean_D_unl_like_labelled'] = float(unl_sc[:48].mean()); res['mean_D_unl_other'] = float(unl_sc[48:].mean())
res['(b) frame AUC (other lower than labelled-like)'] = float(roc_auc_score(np.r_[np.zeros(48), np.ones(48)], -unl_sc))
sel = V.official_sample(vae, disc, Xu, 48, seed=0, batch_size=16)
res['(b) frac of 48 official-sampler frames from the different half'] = float((np.asarray(sel) >= 48).mean())

# (a) identical D outputs (eval BN, fixed order): unmodified official sampler vs our argsort rule
vae.eval()
dl = torch.utils.data.DataLoader(V._FrameDS(Xu), batch_size=16, shuffle=False)
off = V._vsampler.AdversarySampler(30).sample(vae, disc, dl, False)
with torch.no_grad():
    d = np.concatenate([disc(vae(V._to_tensor(Xu[i:i + 16]))[2]).view(-1).numpy() for i in range(0, len(Xu), 16)])
ours = np.argsort(d, kind='stable')[:30]
res['(a) official topk set == our argsort set'] = bool(set(np.asarray(off).tolist()) == set(ours.tolist()))
res['(a) same order'] = bool(list(np.asarray(off)) == list(ours))
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'validation_vaal.json'), 'w'), indent=1)
