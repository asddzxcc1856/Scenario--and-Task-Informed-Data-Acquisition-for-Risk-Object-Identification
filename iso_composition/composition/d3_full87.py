"""11-16 user ok: Full-87 CEILING for the three-dimension pilots -- every training-split risk variant (all 87 scope compositions INCLUDING
the 23 fixed held-out ones, so the held-out set is partly ID for this model) + the same 541 non-interactive variants.
-> subset_probe_mcr/D3_FULL_N87/train.  Shows how much the held-out score rises when the held-out compositions are trained on.
    python d3_full87.py"""
import os

import pandas as pd

from bpt_space import where_map
from div_subsets import R
from diversity import OUT


def main():
    d = pd.read_parquet(os.path.join(OUT, 'bpt', 'records.parquet'))
    risk = set(d.variant)
    tv = sorted(set(d[d.cs_split == 'train'].variant))
    a = os.path.join(R, 'BPT_A_full', 'train')
    ni = sorted(k for k in os.listdir(a) if k not in risk)
    w = where_map()
    dst = os.path.join(R, 'D3_FULL_N87', 'train')
    os.makedirs(dst, exist_ok=True)
    for k in tv:
        if not os.path.lexists(os.path.join(dst, k)):
            os.symlink(w[k], os.path.join(dst, k))
    for k in ni:
        if not os.path.lexists(os.path.join(dst, k)):
            os.symlink(os.path.realpath(os.path.join(a, k)), os.path.join(dst, k))
    win = sum(len(os.listdir(os.path.join(w[k], 'rgb_front'))) - 2 for k in tv)
    print('D3_FULL_N87: %d risk variants (%d windows, %d events) + %d non-interactive -> %s'
          % (len(tv), win, d[d.variant.isin(tv)].event.nunique(), len(ni), dst))


if __name__ == '__main__':
    main()
