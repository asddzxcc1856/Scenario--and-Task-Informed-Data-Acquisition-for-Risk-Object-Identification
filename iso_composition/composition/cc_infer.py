"""Per-composition and per-clip inference results for /iso/cc section 8 (user 11-26 "i need inference result for JEPA").
For one V-JEPA run (rows_cc_vj_<arm>_test) and the DET Full-64 reference (rows_detd3_D3_FULL_N64_test), on the fixed D3 test root:
per test composition: macro Risk-IoU (object -> event -> composition, the D3 rule), clips; per clip: mean Risk-IoU of its GT risk
objects, share of its non-risk objects flagged risky (any predicted step), risk object count.
    python cc_infer.py <arm> -> out/cc/infer_<arm>.json"""
import glob
import json
import os
import sys

import pandas as pd

from capability import P1

HERE = os.path.dirname(os.path.abspath(__file__))
DET = 'D3_FULL_N64'


def rows(d):
    fs = sorted(glob.glob(os.path.join(P1, d, 'chunk_*.parquet')))
    return pd.concat([pd.read_parquet(f, columns=['variant', 'obj_id', 'risk', 'risk_iou', 'pred_vol']) for f in fs]) if fs else None


def main(arm):
    sp = json.load(open(os.path.join(HERE, 'out', 'cc', 'split.json')))
    HO = set(sp['held_out'])
    rec = pd.read_parquet(os.path.join(HERE, 'out', 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].copy()
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    T = rec[['variant', 'obj', 'event', 'c']]
    out = dict(arm=arm, det=DET, comps={}, clips={})
    for tag, d in (('vj', 'rows_cc_vj_%s_test' % arm), ('det', 'rows_detd3_%s_test' % DET)):
        x = rows(d)
        s = x[x.risk == 1].groupby(['variant', 'obj_id']).risk_iou.mean().reset_index().rename(columns={'obj_id': 'obj', 'risk_iou': 'riou'})
        t = T.merge(s, on=['variant', 'obj'], how='left').dropna(subset=['riou'])
        pc = t.groupby(['c', 'event']).riou.mean().groupby('c').mean()
        for c, v in pc.items():
            out['comps'].setdefault(c, dict(held_out=c in HO, clips=sorted(T[T.c == c].variant.unique().tolist())))[tag] = float(v)
        clip = t.groupby('variant').riou.mean()
        nr = x[x.risk == 0]
        fa = (nr.pred_vol > 0).groupby(nr.variant).mean()
        for v in T.variant.unique():
            o = out['clips'].setdefault(v, dict(comps=sorted(T[T.variant == v].c.unique().tolist()), n_risk=int(T[T.variant == v].obj.nunique())))
            o[tag] = float(clip[v]) if v in clip.index else None
            o[tag + '_fa'] = float(fa[v]) if v in fa.index else None
    json.dump(out, open(os.path.join(HERE, 'out', 'cc', 'infer_%s.json' % arm), 'w'), ensure_ascii=False)
    h = [c for c, v in out['comps'].items() if v['held_out']]
    print(arm, 'held-out comps', len(h), 'vj %.3f det %.3f' % (pd.Series([out['comps'][c].get('vj') for c in h]).mean(), pd.Series([out['comps'][c].get('det') for c in h]).mean()))


if __name__ == '__main__':
    main(sys.argv[1])
