"""Stage 1 temporal analysis + per-scenario GIFs (user 11-20: "把每一個 scenario 製作成 gif，觀察它們隨時間的關注區域和物件框的重疊面積的
差異以及與表現的相關性；指標 Coverage / Boundary Alignment / Time Consistency / Tube Volume / Risk-IoU").

Input: sfd_attr.py outputs of the first pass (out/d3h/sfd, <= 4 frames per record) + the all-frame pass (out/d3h/sfd_all) = every risk
object frame of DET Full-64 seed 0 on BPT_test (GT boxes).  Unit = record (scenario v, risk object o) over its frames.
Per frame (from the saved 32 x 80 IG map of the target frame):
  R50      attention region = the fewest cells holding 50 % of the attribution mass
  ov_box   |R50 & box| / |box|  (share of the risk object's box inside the attention region)
  iou50    IoU(R50, box);  RFR / OFR as in sfd_attr.py (full resolution)
Per record (frames in time order; t = frame / 20 s):
  mean_RFR, mean_OFR, mean_ov, mean_iou50   averages over frames
  vol_RFR  mean |RFR_t - RFR_t-1| over consecutive frames (attention instability)
  slope_RFR  least-squares slope of RFR on time (per s)
  lead     GT risk start (first frame whose 8-step GT has a risky step) - first frame where RFR > OFR (attention on the risk object
           exceeds all other objects together), s; > 0 = the model attended before the GT risk started; NaN = never (never_attended = 1)
  mean_area  mean box area (control)
Performance per record (capability.per_record on the dump rows, the official riou_core definitions): riou, cov, ba, tc, tv.
Statistics: Spearman rho (record level) with event-bootstrap 95 % CI; partial rho controlling log mean box area (rank residuals);
within-record frame-level Spearman between RFR and frame Risk-IoU (median over records with >= 5 frames).
GIF per record: frame + IG overlay + boxes, and a strip chart (RFR, OFR, frame Risk-IoU, GT-risky frames) with a cursor.
    python sfd_temporal.py [--no-gif]  -> out/d3h/sfd_all/{temporal.json, records.csv, gif/*.gif}"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

from capability import P1, per_record
from diversity import OUT

D1, D2 = os.path.join(OUT, 'd3h', 'sfd'), os.path.join(OUT, 'd3h', 'sfd_all')
ROOT = '/media/hcis-s25/data/wang/RiskBench/subset_probe_mcr/BPT_test/test'
H, W = 256, 640
FEAT = ['mean_RFR', 'mean_OFR', 'mean_ov', 'mean_iou50', 'vol_RFR', 'slope_RFR', 'lead', 'never_attended', 'mean_area']
PERF = ['riou', 'cov', 'ba', 'tc', 'tv']
rng = np.random.default_rng(0)


def load_all():
    parts, maps = [], {}
    for dd in (D1, D2):
        for f in sorted(glob.glob(os.path.join(dd, 'attr_*.parquet'))):
            key = os.path.basename(dd) + '/' + os.path.basename(f)[:9]
            parts.append(pd.read_parquet(f).assign(mkey=key, mrow=lambda z: np.arange(len(z))))
            maps[key] = np.load(f[:-8] + '.maps.npz')['ig']
    d = pd.concat(parts, ignore_index=True)
    d['frame'] = d.frame.astype(str)
    d = d.drop_duplicates(['variant', 'frame', 'obj_id']).reset_index(drop=True)
    return d, maps


def region(A, box):
    """A (32, 80) map, box in image pixels -> (ov_box, iou50)"""
    a = A.astype(np.float64).ravel()
    if a.sum() <= 0:
        return np.nan, np.nan
    o = np.argsort(-a)
    k = int(np.searchsorted(np.cumsum(a[o]) / a.sum(), 0.5)) + 1
    R = np.zeros(a.size, bool); R[o[:k]] = True
    R = R.reshape(A.shape)
    sy, sx = A.shape[0] / H, A.shape[1] / W
    x1, y1 = int(np.floor(max(box[0], 0) * sx)), int(np.floor(max(box[1], 0) * sy))
    x2, y2 = int(np.ceil(min(box[2], W) * sx)), int(np.ceil(min(box[3], H) * sy))
    B = np.zeros(A.shape, bool); B[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)] = True
    return float((R & B).sum() / B.sum()), float((R & B).sum() / (R | B).sum())


def spearman_ci(z, a, b, n=500):
    ev = z.event.unique(); g = {e: x for e, x in z.groupby('event')}
    out = []
    for _ in range(n):
        s = pd.concat([g[e] for e in rng.choice(ev, len(ev))])
        out.append(stats.spearmanr(s[a], s[b]).correlation)
    return [float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))]


def partial(z, a, b, c):
    r = lambda u: stats.rankdata(u)
    ra, rb, rc = r(z[a]), r(z[b]), r(z[c])
    res = lambda y: y - np.polyval(np.polyfit(rc, y, 1), rc)
    return float(stats.pearsonr(res(ra), res(rb))[0])


def main(gif=True):
    d, maps = load_all()
    # boxes per sample (target frame) for the region overlap
    sys.path.insert(0, '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/six_layer/riskbench/phase1')
    import p1_common as P
    fs = sorted(glob.glob(os.path.join(P1, 'rows_detd3_D3_FULL_N64_test', 'chunk_*.parquet')))
    x = pd.concat([pd.read_parquet(f) for f in fs])
    x['frame'] = x.frame.astype(str)
    gt = x[(x.risk == 1) & (x.matched == 1)].drop_duplicates(['variant', 'frame', 'obj_id']).set_index(['variant', 'frame', 'obj_id'])[['g%d' % k for k in range(8)]]
    d = d.join(gt, on=['variant', 'frame', 'obj_id'])
    bb = []                                                  # risk rows of the dump carry no box: GT box by actor id
    for r_ in d.itertuples():
        b = next((q[2] for q in P.gt_objects(os.path.join(ROOT, r_.variant, '2d_bbs_front', r_.frame + '.npy')) if q[1] == int(r_.obj_id)), [np.nan] * 4)
        bb.append(b)
    d[['bx1', 'by1', 'bx2', 'by2']] = np.array(bb, float)
    ov = [region(maps[r.mkey][r.mrow], (r.bx1, r.by1, r.bx2, r.by2)) if np.isfinite(r.bx1) else (np.nan, np.nan) for r in d.itertuples()]
    d['ov_box'], d['iou50'] = [o[0] for o in ov], [o[1] for o in ov]
    d['gt_now'] = d[['g%d' % k for k in range(8)]].max(1)
    d['t'] = d.frame.astype(int) / 20.0
    m, _, _ = per_record(x, lambda f: int(f) / 20.0)
    m = m.reset_index()
    rec = pd.read_parquet(os.path.join(OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].rename(columns={'obj': 'obj_id'})
    rec['obj_id'] = rec.obj_id.astype(int)
    HO = set(json.load(open(os.path.join(OUT, 'd3h', 'summary.json')))['holdout']['fixed'])
    rows = []
    for (v, o), g in d.groupby(['variant', 'obj_id']):
        g = g.sort_values('t')
        R, O, t = g.ig_RFR.values, g.ig_OFR.values, g.t.values
        att = g[g.ig_RFR > g.ig_OFR]
        gs = g.loc[g.gt_now > 0, 't'].min() if (g.gt_now > 0).any() else np.nan
        rows.append(dict(variant=v, obj_id=int(o), n_frames=len(g), mean_RFR=R.mean(), mean_OFR=O.mean(), mean_ov=g.ov_box.mean(), mean_iou50=g.iou50.mean(),
                         vol_RFR=float(np.abs(np.diff(R)).mean()) if len(R) > 1 else np.nan,
                         slope_RFR=float(np.polyfit(t, R, 1)[0]) if len(R) > 2 and np.ptp(t) > 0 else np.nan,
                         lead=float(gs - att.t.min()) if len(att) and np.isfinite(gs) else np.nan, never_attended=int(len(att) == 0),
                         mean_area=g.ig_area.mean(),
                         within_rho=float(stats.spearmanr(R, g.risk_iou).correlation) if len(g) >= 5 and np.ptp(g.risk_iou) > 0 and np.ptp(R) > 0 else np.nan))
    r = pd.DataFrame(rows)
    r = r.merge(m[['variant', 'obj_id'] + PERF], on=['variant', 'obj_id'], how='left').merge(
        rec[['variant', 'obj_id', 'event', 'type', 'behaviour', 'junction']], on=['variant', 'obj_id'], how='left')
    dropped = int(r.event.isna().sum())
    r = r[r.event.notna()].reset_index(drop=True)
    r['held'] = (r.type + '|' + r.behaviour + '|' + r.junction).isin(HO)
    r['log_area'] = np.log(r.mean_area)
    C = {}
    for grp, z0 in (('all', r), ('ID', r[~r.held]), ('held-out', r[r.held])):
        C[grp] = {}
        for f in FEAT:
            for p in PERF:
                z = z0[[f, p, 'event', 'log_area']].dropna()
                if len(z) < 10 or z[f].nunique() < 2:
                    continue
                C[grp][f + '|' + p] = dict(rho=float(stats.spearmanr(z[f], z[p]).correlation), ci=spearman_ci(z, f, p),
                                          partial=partial(z, f, p, 'log_area') if f != 'mean_area' else None, n=len(z))
    out = dict(records=len(r), dropped_no_record=dropped, frames=int(d.shape[0]), frames_per_record_median=float(r.n_frames.median()),
               coverage_of_frames=float(d.shape[0]) / 7994, within_record_rho_median=float(r.within_rho.median()),
               within_record_n=int(r.within_rho.notna().sum()), never_attended=float(r.never_attended.mean()),
               corr=C, feat=FEAT, perf=PERF)
    os.makedirs(D2, exist_ok=True)
    r['gif'] = r.variant + '__' + r.obj_id.astype(str) + '.gif'
    r.to_csv(os.path.join(D2, 'records.csv'), index=False)
    json.dump(out, open(os.path.join(D2, 'temporal.json'), 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k not in ('corr',)}, default=float))
    for grp in ('all',):
        T = pd.DataFrame({f: {p: C[grp].get(f + '|' + p, {}).get('rho') for p in PERF} for f in FEAT}).T
        print(grp, 'rho\n', T.round(3).to_string())
        T = pd.DataFrame({f: {p: C[grp].get(f + '|' + p, {}).get('partial') for p in PERF} for f in FEAT}).T
        print(grp, 'partial (log area)\n', T.round(3).to_string())
    if gif:
        make_gifs(d, r, maps, P)


def make_gifs(d, r, maps, P):
    from PIL import Image, ImageDraw
    import matplotlib.cm as cm
    GD = os.path.join(D2, 'gif'); os.makedirs(GD, exist_ok=True)
    keep = set(zip(r.variant, r.obj_id))
    lim = int(os.environ.get('SFD_GIF_LIMIT', 0))
    if lim:
        keep = set(list(sorted(keep))[:lim])
    WO, HO_, SH = 480, 192, 70
    for (v, o), g in d.groupby(['variant', 'obj_id']):
        if (v, int(o)) not in keep:
            continue
        fo = os.path.join(GD, '%s__%d.gif' % (v, int(o)))
        if os.path.exists(fo):
            continue
        g = g.sort_values('t').reset_index(drop=True)
        n = len(g)
        X = lambda i: 30 + (i + 0.5) / n * (WO - 40)
        Y = lambda val: HO_ + 8 + (1 - val) * (SH - 18)
        frames = []
        for i, s in g.iterrows():
            im = Image.open(os.path.join(ROOT, v, 'rgb_front', s.frame + '.jpg')).convert('RGB')
            A = maps[s.mkey][s.mrow].astype(np.float32)
            a = np.array(Image.fromarray(A / max(A.max(), 1e-9)).resize(im.size, Image.BILINEAR))
            a = np.clip(a / max(np.percentile(a, 99.5), 1e-9), 0, 1)
            al = (0.75 * a)[..., None]
            img = Image.fromarray((np.array(im) * (1 - al) + (cm.inferno(a)[..., :3] * 255) * al).astype(np.uint8))
            gdraw = ImageDraw.Draw(img)
            for c, oid, bb in P.gt_objects(os.path.join(ROOT, v, '2d_bbs_front', s.frame + '.npy')):
                if oid != int(o):
                    gdraw.rectangle(bb, outline=(255, 255, 255), width=1)
            gdraw.rectangle([s.bx1, s.by1, s.bx2, s.by2], outline=(0, 230, 90), width=3)
            img = img.resize((WO, HO_))
            cv = Image.new('RGB', (WO, HO_ + SH), (24, 24, 28)); cv.paste(img, (0, 0))
            gd = ImageDraw.Draw(cv)
            for j in range(n):                                  # GT-risky frames shaded
                if g.gt_now[j] > 0:
                    gd.rectangle([X(j) - (WO - 40) / n / 2, HO_ + 6, X(j) + (WO - 40) / n / 2, HO_ + SH - 10], fill=(60, 50, 40))
            for col, rgb in (('risk_iou', (170, 170, 170)), ('ig_OFR', (240, 140, 60)), ('ig_RFR', (90, 160, 255))):
                pts = [(X(j), Y(min(max(g[col][j], 0), 1))) for j in range(i + 1)]
                if len(pts) > 1:
                    gd.line(pts, fill=rgb, width=2)
                gd.ellipse([pts[-1][0] - 3, pts[-1][1] - 3, pts[-1][0] + 3, pts[-1][1] + 3], fill=rgb)
            gd.line([X(i), HO_ + 4, X(i), HO_ + SH - 8], fill=(230, 230, 230), width=1)
            gd.text((4, HO_ + SH - 12), 'f%s  RFR %.2f  OFR %.2f  RiskIoU %.2f' % (s.frame, s.ig_RFR, s.ig_OFR, s.risk_iou), fill=(220, 220, 220))
            gd.text((4, HO_ + 6), '1', fill=(150, 150, 150)); gd.text((4, HO_ + SH - 26), '0', fill=(150, 150, 150))
            gd.text((WO - 190, HO_ + SH - 12), 'RFR', fill=(90, 160, 255)); gd.text((WO - 160, HO_ + SH - 12), 'OFR', fill=(240, 140, 60))
            gd.text((WO - 128, HO_ + SH - 12), 'Risk-IoU', fill=(170, 170, 170)); gd.text((WO - 72, HO_ + SH - 12), 'GT risk', fill=(150, 120, 90))
            frames.append(cv.quantize(colors=255, method=Image.FASTOCTREE))
        frames[0].save(fo, save_all=True, append_images=frames[1:], duration=250, loop=0, optimize=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-gif', action='store_true')
    main(not ap.parse_args().no_gif)
