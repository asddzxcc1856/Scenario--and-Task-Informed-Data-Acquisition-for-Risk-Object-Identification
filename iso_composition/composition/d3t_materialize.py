"""Transfer experiment (user 11-17, after reviewing the pair list): training dirs subset_probe_mcr/D3T_rNN/train = the run's risk variants
(out/d3h/transfer/design.json, d3_transfer.py) + the SAME 541 non-interactive training variants as Full-64 / every pilot
(BPT_A_full/train minus its risk variants; user: keep the common background pool identical, not a transfer feature).
    python d3t_materialize.py"""
import json
import os

import pandas as pd

from bpt_space import where_map
from div_subsets import R
from diversity import OUT


def main():
    D = json.load(open(os.path.join(OUT, 'd3h', 'transfer', 'design.json')))
    d = pd.read_parquet(os.path.join(OUT, 'bpt', 'records.parquet'))
    risk = set(d.variant)
    a = os.path.join(R, 'BPT_A_full', 'train')
    ni = sorted(k for k in os.listdir(a) if k not in risk)
    w = where_map()
    for r in D['runs']:
        dst = os.path.join(R, r['name'], 'train')
        os.makedirs(dst, exist_ok=True)
        for k in r['variants']:
            if not os.path.lexists(os.path.join(dst, k)):
                os.symlink(w[k], os.path.join(dst, k))
        for k in ni:
            if not os.path.lexists(os.path.join(dst, k)):
                os.symlink(os.path.realpath(os.path.join(a, k)), os.path.join(dst, k))
        print('%s: %d risk + %d non-interactive variants' % (r['name'], len(r['variants']), len(ni)))


if __name__ == '__main__':
    main()
