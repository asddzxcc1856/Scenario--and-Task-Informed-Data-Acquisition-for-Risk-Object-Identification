"""Evaluation dump for V-JEPA risk-tube runs with the UNCHANGED shared pipeline (phase1/p1_dump.py + p1_common.py: same windows,
same GT box order arm 'A', same score_frame / Risk-IoU code, same parquet rows as every DET run).  Runs in the vjepa env; only
three p1_common functions are wrapped at runtime for models named vj_<run> (vjepa_risk/runs/<run>/step*.pt):
  load_model    -> VJEPARiskTube from the run's checkpoint, threshold 0.5 (as DET)
  frame_features-> keeps the normalised frames (V-JEPA encodes the 3-frame clip jointly, no per-frame CNN cache)
  head          -> full forward on the windows (bf16), risk_type = 0 (unused, as DET)
    python dump_vj.py <same args as p1_dump.py> --models vj_<run>"""
import glob
import os
import re
import sys

import torchvision.models.resnet as _r

if not hasattr(_r, 'model_urls'):          # torchvision >= 0.13 removed it; the shared pdresnet50.py only reads it for downloads
    _r.model_urls = {'resnet50': ''}

HERE = os.path.dirname(os.path.abspath(__file__))
PH1 = '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/six_layer/riskbench/phase1'
sys.path.insert(0, HERE)
sys.path.insert(1, PH1)
import torch                                # noqa: E402
import p1_common as P                       # noqa: E402

_load, _ff, _head = P.load_model, P.frame_features, P.head


def last_step(run):
    fs = glob.glob(os.path.join(HERE, 'runs', run, 'step*.pt'))
    return max(fs, key=lambda f: int(re.search(r'step(\d+)\.pt', f).group(1)))


def load_model(name, device):
    if not name.startswith('vj_'):
        return _load(name, device)
    from train import build_model, load_ckpt
    path = last_step(name[3:])
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = build_model(ck['cfg'])
    load_ckpt(path, m)
    m.to(device).eval()
    m.is_vjepa = True
    print('model', name, '<-', path, flush=True)
    return m, {c: torch.full((8,), 0.5, device=device) for c in P.IDX_TO_CLS.values()}


def frame_features(m, imgs):
    if getattr(m, 'is_vjepa', False):
        return imgs, imgs[:, :0]
    return _ff(m, imgs)


@torch.no_grad()
def head(m, ego, obj, win, boxes, device, zs=False):
    if not getattr(m, 'is_vjepa', False):
        return _head(m, ego, obj, win, boxes, device, zs)
    assert not zs
    idx = torch.tensor([f for w in win for f in w], device=ego.device)
    x = ego.index_select(0, idx).reshape(len(win), len(win[0]), *ego.shape[1:])
    bx = [[b[..., :4] for b in w] for w in boxes]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        s = m(x, bx)['score_H8'].float()
    return {'score_H8': s, 'risk_type': torch.zeros(*s.shape[:2], 4, device=s.device)}


P.load_model, P.frame_features, P.head = load_model, frame_features, head

if __name__ == '__main__':
    sys.argv[0] = os.path.join(PH1, 'p1_dump.py')
    import p1_dump
    p1_dump.P.load_model, p1_dump.P.frame_features, p1_dump.P.head = load_model, frame_features, head
    p1_dump.main()
