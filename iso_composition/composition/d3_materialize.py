"""Phase 2 Stage A (user 11-16 "start"): build the training sets of the 12 pilots of out/d3h/pilot.json as symlink dirs
subset_probe_mcr/D3_<name>/train = the run's training variants (every variant whose risk objects all belong to selected compositions,
all windows) + the same non-interactive training variants as every B x P x T run (BPT_A_full/train minus its risk variants).
Test = the existing fixed test dirs BPT_test (550 risk variants of the 113 test events) and BPT_testni (false alarm).
    python d3_materialize.py"""
import json
import os

import pandas as pd

from bpt_space import where_map
from div_subsets import R
from diversity import OUT


def main():
    pl = json.load(open(os.path.join(OUT, 'd3h', 'pilot.json')))
    d = pd.read_parquet(os.path.join(OUT, 'bpt', 'records.parquet'))
    risk = set(d.variant)
    a = os.path.join(R, 'BPT_A_full', 'train')
    ni = sorted(k for k in os.listdir(a) if k not in risk)
    w = where_map()
    for r in pl['runs']:
        dst = os.path.join(R, 'D3_' + r['name'][3:], 'train') if r['name'].startswith('D3_') else os.path.join(R, 'D3_' + r['name'], 'train')
        os.makedirs(dst, exist_ok=True)
        for k in r['train_variants']:
            if not os.path.lexists(os.path.join(dst, k)):
                os.symlink(w[k], os.path.join(dst, k))
        for k in ni:
            if not os.path.lexists(os.path.join(dst, k)):
                os.symlink(os.path.realpath(os.path.join(a, k)), os.path.join(dst, k))
        print('%s: %d risk + %d non-interactive variants -> %s' % (r['name'], len(r['train_variants']), len(ni), dst))


if __name__ == '__main__':
    main()
