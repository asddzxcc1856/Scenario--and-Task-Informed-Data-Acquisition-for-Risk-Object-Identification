"""SIFT (the paper in z_Reference/2410.08020 = 'Efficiently Learning at Test-Time: Active Fine-Tuning of LLMs'; repo jonhue/activeft).
Runs the official `ActiveDataLoader` with the official `UndirectedVTL` acquisition (target = the whole data set, embedding kernel, model=None) on our scenario embeddings.
Evidence level: OFFICIAL.  Interface changes only: (1) `faiss` is stubbed because activeft/sift.py imports it at module load; the acquisition functions do not use it;
(2) the official data loader has no 'already labelled' conditioning, so the selection runs over the UNLABELLED rows only and does not condition on the labelled ones.
  rank(feat, labeled, n, device) -> ordered indices (into the full pool) of n distinct UNLABELLED rows (selection order)."""
import sys, types
import numpy as np
import torch

REPO = '/media/hcis-s25/data/wang/RiskBench/Brake/z_Reference/repos/activeft'


def _load():
    if 'faiss' not in sys.modules:
        fk = types.ModuleType('faiss'); fk.Index = object; sys.modules['faiss'] = fk
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from activeft.active_data_loader import ActiveDataLoader
    from activeft.data import Dataset
    return ActiveDataLoader, Dataset


def rank(feat, labeled, n, seed=0, device='cpu', mini_batch_size=None, **kw):
    ActiveDataLoader, Dataset = _load()
    feat = np.asarray(feat, dtype=np.float32)
    free = np.setdiff1d(np.arange(len(feat)), np.asarray(list(labeled), dtype=int))

    class DS(Dataset):
        def __init__(s, x):
            s.x = torch.tensor(x)

        def __len__(s):
            return len(s.x)

        def __getitem__(s, i):
            return s.x[i]
    torch.manual_seed(seed)
    mb = mini_batch_size or len(free)
    dl = ActiveDataLoader.initialize(DS(feat[free]), target=None, batch_size=n, mini_batch_size=mb, device=torch.device(device))
    idx, _ = dl.next(None)
    return free[idx.cpu().numpy().reshape(-1)]
