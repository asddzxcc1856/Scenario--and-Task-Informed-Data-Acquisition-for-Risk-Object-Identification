"""Object size vs prediction ability for /iso/sel (user 11-27: "does object size correlate positively with prediction ability?").
Size       per risk object on the test root: 2-D GT box in the 640 x 256 front image (2d_bbs_front/<frame>.npy, the same boxes the
           model receives), side = sqrt(width x height) in px; object size = median side over the frames where it is labelled risky
           (risk_interval_H8_new, the frames that enter Risk-IoU).
Ability    object Risk-IoU = mean per-frame Risk-IoU over those frames (same rule as cc_status.metrics), per finished SEL run.
Tests      (1) object level: Spearman(size, Risk-IoU) per run over all test risk objects and over held-out ones only;
           (2) size quintiles: mean Risk-IoU per bin, averaged over runs;
           (3) confounders: actor type, RiskBench category and composition differ in size, so the same Spearman within each actor type,
               within each category, and within each composition (mean over compositions with >= 8 objects);
           (4) frame level within one object: Spearman over its risky frames of box side vs per-frame Risk-IoU (objects with >= 4
               frames), mean over objects; caution: the box grows as the object approaches, so this also tracks time in the interval.
    python sel_size.py   -> out/sel/size.json"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import cc_run as C
import cc_status
import sel_split as SS

TEST = '/media/hcis-s25/data/wang/RiskBench/subset_probe_mcr/BPT_test/test'
OUT = os.path.join(SS.O, 'size.json')
BOXF = os.path.join(SS.O, 'size_boxes.parquet')


def boxes(need):
    """(variant, frame) pairs -> side px of every box in that frame"""
    if os.path.exists(BOXF):
        b = pd.read_parquet(BOXF)
        have = set(zip(b.variant, b.frame))
        need = [x for x in need if x not in have]
    else:
        b = None
    rows = []
    for v, fr in need:
        f = os.path.join(TEST, v, '2d_bbs_front', fr + '.npy')
        if not os.path.exists(f):
            continue
        d = np.load(f, allow_pickle=True).item()
        for k in ('vehicles', 'pedestrians', 'obstacles'):
            for oid, ((x1, y1), (x2, y2)) in d.get(k, []):
                rows.append((v, fr, str(oid), float(np.sqrt(max(x2 - x1, 0) * max(y2 - y1, 0))), float(y2 - y1)))
    n = pd.DataFrame(rows, columns=['variant', 'frame', 'obj', 'side', 'h'])
    b = n if b is None else pd.concat([b, n])
    b.to_parquet(BOXF)
    return b


def sp(a, b):
    if len(a) < 5 or np.std(a) == 0 or np.std(b) == 0:
        return None
    r = spearmanr(a, b).correlation
    return None if np.isnan(r) else float(r)


def main():
    SP = SS.SP
    HO = set(SP['held_out'])
    met = json.load(open(os.path.join(SS.O, 'metrics.json')))
    keys = sorted(k[4:] for k in met)
    rec = pd.read_parquet(os.path.join(C.R.A.OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].copy()
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    rec['obj'] = rec.obj.astype(str)
    T = rec[['variant', 'obj', 'event', 'c', 'type']]
    F, O = [], []
    for k in keys:
        x = cc_status.rows('rows_cc_vj_SEL_%s_test' % k, ['variant', 'frame', 'obj_id', 'gt_cat', 'risk', 'risk_iou'])
        if x is None:
            continue
        x = x[x.risk == 1].rename(columns={'obj_id': 'obj'})
        x['obj'] = x.obj.astype(str)
        x['run'] = k
        F.append(x[['run', 'variant', 'frame', 'obj', 'gt_cat', 'risk_iou']])
    F = pd.concat(F)
    B = boxes(sorted(set(zip(F.variant, F.frame))))
    F = F.merge(B, on=['variant', 'frame', 'obj'], how='left')
    n_frames = len(F[F.run == keys[0]])
    n_nobox = int(F[F.run == keys[0]].side.isna().sum())
    F = F.dropna(subset=['side'])
    S = F[F.run == keys[0]].groupby(['variant', 'obj']).agg(side=('side', 'median'), h=('h', 'median'), cat=('gt_cat', 'first'),
                                                              nf=('frame', 'size')).reset_index()
    S = S.merge(T, on=['variant', 'obj'], how='inner')
    S['ho'] = S.c.isin(HO)
    O = F.groupby(['run', 'variant', 'obj']).risk_iou.mean().rename('riou').reset_index().merge(S, on=['variant', 'obj'])
    qs = np.quantile(S.side, [0, .2, .4, .6, .8, 1])
    O['bin'] = np.clip(np.searchsorted(qs, O.side, side='right') - 1, 0, 4)
    runs = []
    for k, g in O.groupby('run'):
        ws = lambda col: {str(v): sp(h.side.values, h.riou.values) for v, h in g.groupby(col)}
        comp = [sp(h.side.values, h.riou.values) for _, h in g.groupby('c') if len(h) >= 8]
        comp = [r for r in comp if r is not None]
        fr = F[F.run == k]
        wo = [sp(h.side.values, h.risk_iou.values) for _, h in fr.groupby(['variant', 'obj']) if len(h) >= 4]
        wo = [r for r in wo if r is not None]
        runs.append(dict(run=k, all=sp(g.side.values, g.riou.values), ho=sp(g[g.ho].side.values, g[g.ho].riou.values),
                         scope=sp(g[~g.ho].side.values, g[~g.ho].riou.values),
                         bins=[float(g[g.bin == b].riou.mean()) for b in range(5)],
                         bins_ho=[float(g[(g.bin == b) & g.ho].riou.mean()) if ((g.bin == b) & g.ho).any() else None for b in range(5)],
                         type=ws('type'), cat=ws('cat'),
                         comp_mean=float(np.mean(comp)) if comp else None, comp_n=len(comp), comp_pos=int(sum(r > 0 for r in comp)),
                         frame_mean=float(np.mean(wo)) if wo else None, frame_n=len(wo), frame_pos=int(sum(r > 0 for r in wo))))
    mo = O.groupby(['variant', 'obj']).riou.mean().rename('riou').reset_index().merge(S, on=['variant', 'obj'])
    pts = [[round(r.side, 1), round(r.riou, 3), r.type, r.cat, bool(r.ho)] for r in mo.itertuples()]
    grp = lambda col: {str(v): dict(n=int(len(h)), side_med=float(h.side.median()), side_q=[float(q) for q in h.side.quantile([.25, .75])],
                                    riou=float(h.riou.mean())) for v, h in mo.groupby(col)}
    json.dump(dict(runs=runs, n_obj=int(len(S)), n_ho=int(S.ho.sum()), n_frames=n_frames, n_nobox=n_nobox,
                   bins=[[float(qs[b]), float(qs[b + 1]), int((S.side >= qs[b]).sum() - (S.side >= qs[b + 1]).sum() + (b == 4))]
                         for b in range(5)],
                   points=pts, by_type=grp('type'), by_cat=grp('cat')), open(OUT, 'w'))
    print('runs', len(runs), 'objects', len(S), 'held-out', int(S.ho.sum()), 'frames without box', n_nobox, '/', n_frames)
    for r in runs:
        print(r['run'], *['%s=%s' % (a, None if r[a] is None else round(r[a], 3)) for a in ('all', 'ho', 'comp_mean', 'frame_mean')])


if __name__ == '__main__':
    main()
