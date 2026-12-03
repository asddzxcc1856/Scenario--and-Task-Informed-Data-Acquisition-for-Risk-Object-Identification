"""Same data as every DET / RSI run: Deterministic_Base_Model/data.py MultipleRisksDataset (3-frame windows, 640 x 256 frames,
ImageNet normalisation = V-JEPA's normalisation, all-object boxes per frame, risk_interval_H8_new labels), imported unchanged.
Only the unused PIL 'target_img' is dropped so DataLoader workers do not pickle full images."""
import os
import sys

import torch

DET = os.environ.get('NS_DET', '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/baselines_um/Deterministic_Base_Model')   # path of Deterministic_Base_Model (host specific default; same data.py on every host)
if DET not in sys.path:
    sys.path.insert(0, DET)
from data import MultipleRisksDataset   # noqa: E402


class RiskWindows(MultipleRisksDataset):
    def __init__(self, root):
        # os.listdir order is filesystem dependent (s25 / s15 / HPC differ): list the scenarios in sorted order so that every host builds the same window list
        # (the shuffling seed then gives the same batches everywhere).  Runs made before 2026-12-04 used the host's own listing order.
        _ls = os.listdir
        os.listdir = lambda p: sorted(_ls(p))
        try:
            super().__init__(root if root.endswith('/') else root + '/')
        finally:
            os.listdir = _ls

    def __getitem__(self, i):
        d = super().__getitem__(i)
        d.pop('target_img', None)
        return d


def collate(batch):
    out = {'front_imgs': torch.stack([b['front_imgs'] for b in batch])}
    for k in ('all_objs_bbs', 'all_objs_id', 'risk_interval_H8', 'risk_id', 'scenario_id', 'label_risk_type', 'label_risk_bbs'):
        out[k] = [b[k] for b in batch]
    return out
