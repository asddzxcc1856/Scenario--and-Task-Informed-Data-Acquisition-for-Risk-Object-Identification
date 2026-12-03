"""Per-record metrics of every evaluated run, for the 3-dimension cube view of /iso/cs (user 2026-11-14: "see the training data and
held-out data in a cubic way, e.g. D2 x D3 x D4, select 3 conditions, and see all metrics: False Alarm, TC, BA, TV, Coverage, Risk-IoU").

For each run with a test dump (phase1/out/rows_det<space>[ckpt]_<run>_test/done) -> out/<space>/cube/<run>[_last].parquet, one row per
test risk record (variant, obj):
  riou, cov, tv, tc, ba     capability.per_record (the /iso/capability definitions: Risk-IoU, Coverage, Tube Volume, Time Consistency,
                            Boundary Alignment, each averaged over the record's frames)
  fa                        False Alarm of the record's clip: share of NON-risk object-frames with a predicted tube (pred_vol > 0)
Non-interactive held-out clips (rows_det<space>ni[ckpt]_<run>_test, BPT_testni) -> <run>_ni[_last].parquet (variant, fa).
Rebuilt only when the dump is newer than the cube file.   CS_SPACE=bpt [CS_CKPT=last] python cs_cube.py   (also called by cs_analyze.py)"""
import glob
import os

import pandas as pd

from capability import P1, per_record
from diversity import OUT


def build(space, ckpt='', runs=None, verbose=True):
    cdir = os.path.join(OUT, space, 'cube')
    os.makedirs(cdir, exist_ok=True)
    tag = 'det%s%s' % (space, ckpt)
    done = []
    for d in sorted(glob.glob(os.path.join(P1, 'rows_%s_*_test' % tag))):
        name = os.path.basename(d)[len('rows_%s_' % tag):-len('_test')]
        if runs is not None and name not in runs or not os.path.exists(os.path.join(d, 'done')):
            continue
        out = os.path.join(cdir, name + ('_' + ckpt if ckpt else '') + '.parquet')
        if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(os.path.join(d, 'done')):
            continue
        cols = ['variant', 'frame', 'obj_id', 'risk', 'risk_iou', 'covered', 'tc', 'ba', 'pred_vol', 'gt_vol'] + \
               ['p%d' % k for k in range(8)] + ['s%d' % k for k in range(8)] + ['g%d' % k for k in range(8)]
        r = pd.concat(pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(os.path.join(d, 'chunk_*.parquet'))))
        m, _, _ = per_record(r, lambda f: f / 20.0)          # RiskBench: 20 FPS
        nr = r[r.risk != 1]
        fa = (nr.pred_vol > 0).groupby(nr.variant).mean()
        m = m.reset_index().rename(columns={'obj_id': 'obj'})[['variant', 'obj', 'riou', 'cov', 'tv', 'tc', 'ba', 'frames']]
        m['fa'] = m.variant.map(fa)
        m.to_parquet(out)
        done.append(name)
        if verbose:
            print('cube %s%s: %d records' % (name, ' (' + ckpt + ')' if ckpt else '', len(m)))
    # 11-14: non-interactive held-out clips (BPT_testni, no risk object): per clip False Alarm only -> <run>_ni[_last].parquet
    tag = 'det%sni%s' % (space, ckpt)
    for d in sorted(glob.glob(os.path.join(P1, 'rows_%s_*_test' % tag))):
        name = os.path.basename(d)[len('rows_%s_' % tag):-len('_test')]
        if runs is not None and name not in runs or not os.path.exists(os.path.join(d, 'done')):
            continue
        out = os.path.join(cdir, name + '_ni' + ('_' + ckpt if ckpt else '') + '.parquet')
        if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(os.path.join(d, 'done')):
            continue
        r = pd.concat(pd.read_parquet(f, columns=['variant', 'pred_vol']) for f in sorted(glob.glob(os.path.join(d, 'chunk_*.parquet'))))
        (r.pred_vol > 0).groupby(r.variant).mean().rename('fa').reset_index().to_parquet(out)
        done.append(name + '_ni')
    return done


if __name__ == '__main__':
    build(os.environ.get('CS_SPACE', 'bpt'), os.environ.get('CS_CKPT', ''))
