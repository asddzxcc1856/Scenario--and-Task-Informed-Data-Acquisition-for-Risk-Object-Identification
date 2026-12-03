"""Per (clip, frame, risk object) image / motion features for /iso/feat (user 11-27 "Image Feature x Scenario Composition x
Generalization Performance" framework, 12 features).  Frames = the frames whose Risk-IoU is scored (rows risk == 1); clip frames are the
raw RiskBench frames with the same number (checked: identical pixels), so the raw clip supplies depth, instance segmentation (actor id =
G + 256 B = low 16 bits of the CARLA id), ego_data and 20 FPS actors_data.
Features (object box = the 2d_bbs_front box the model receives; object mask = its instance-segmentation pixels inside the box)
  size        sqrt(box area) px (Spearman is the same as for the area)
  contrast    |mean luminance of the object mask - mean luminance of the 6 px ring around the box (other pixels)| / 255
  visible     occlusion as visible ratio: object pixels / (object pixels + pixels in its box of other instances nearer than the object's
              median depth - 0.5 m); 1 = nothing in front of it.  v2 (11-28): occluders exclude ground / sky / unlabeled semantic classes
              (R channel = CARLA 0.9.14 semantic tag), v1 wrongly counted the road in front of the object
  pos_x       horizontal eccentricity |box centre x / 640 - 0.5| x 2 (0 = image centre, 1 = image edge)
  pos_y       box bottom y / 256 (larger = lower in the image = nearer the ego on flat ground)
  dist        median GT depth (m) of the object mask (box median when the mask is empty)
  flow        ego-motion compensated optical flow (v2, 11-28): Farneback raw frame f-1 -> f at 20 FPS (px / frame); the ego-induced flow
              at the object = median flow of static scene pixels (not road users, not sky, road included) in a ring around the box (width
              max(box side, 16 px)) whose depth is within 0.5x-2x of the object's; flow = mean |object flow - that| over the object mask
              (whole-image static pixels at similar depth if the ring has < 30); flow_raw = the v1 uncompensated magnitude
  flow_lat    direction of the compensated flow as lateral share |mean x| / |mean| (1 = moves across the image, 0 = up / down / looming)
  traj        trajectory: absolute heading change of the actor (deg) over its scored frames (20 FPS actors_data yaw; props 0)  [object]
  accel       |v(f) - v(f-5)| / 0.25 s, actor world velocity (m/s^2; props 0)
  bright      mean luminance of the whole frame (0-255)
  visib       visibility proxy: RMS contrast of the whole frame = std of luminance / 255 (rain / fog / dusk lower it)
  relvel      |v_actor - v_ego| world relative speed (m/s; props: ego speed)
    python feat_img.py   (called by feat_analysis.py; caches out/feat/img.parquet, adds only missing rows)"""
import glob
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

RAW = '/media/hcis-s25/data/wang/RiskBench/RiskBench_Dataset'
CRTP = '/media/hcis-s25/data/wang/RiskBench/crtp_rb_mcr/test'
CRTP_TR = '/media/hcis-s25/data/wang/RiskBench/crtp_rb_full_mcr/train'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'feat')
CACHE = os.path.join(OUT, 'img.parquet')
FVER = 2
DYN = {12, 13, 14, 15, 16, 17, 18, 19}                        # road users (pedestrian, rider, car, truck, bus, train, motorcycle, bicycle)
NOOCC = {0, 1, 2, 10, 11, 23, 24, 25, 27}                      # unlabeled, road, sidewalk, terrain, sky, water, road line, ground, rail
FEATS = ['size', 'contrast', 'visible', 'pos_x', 'pos_y', 'dist', 'flow', 'flow_lat', 'traj', 'accel', 'bright', 'visib', 'relvel']


def raw_index():
    return {p.split('/')[-3] + '_' + p.split('/')[-1]: p for p in glob.glob(os.path.join(RAW, '*', '*', 'variant_scenario', '*'))}


def lum(p):
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY).astype(np.float32)


def jl(p):
    try:
        return json.load(open(p))
    except Exception:
        return {}


def vel(d):
    v = d.get('velocity') if isinstance(d, dict) else None
    return np.array([v['x'], v['y']]) if v else np.zeros(2)


def clip(args):
    """one clip: args = (variant, raw dir, crtp dir, [(frame str, obj str)]) -> list of feature dicts"""
    v, raw, crd, items = args
    out = []
    A, E = {}, {}

    def act(n):
        if n not in A:
            A[n] = jl(os.path.join(raw, 'actors_data', '%08d.json' % n))
        return A[n]

    def ego(n):
        if n not in E:
            E[n] = jl(os.path.join(raw, 'ego_data', '%08d.json' % n))
        return E[n]

    by = {}
    for fr, o in items:
        by.setdefault(fr, []).append(o)
    objf = {}
    for fr, objs in by.items():
        n = int(fr)
        try:
            bb = np.load(os.path.join(crd, '2d_bbs_front', fr + '.npy'), allow_pickle=True).item()
            L = lum(os.path.join(raw, 'rgb', 'front', '%08d.jpg' % n))
            L0 = lum(os.path.join(raw, 'rgb', 'front', '%08d.jpg' % max(n - 1, 1)))
            seg = cv2.imread(os.path.join(raw, 'instance_segmentation', 'front', '%08d.png' % n), cv2.IMREAD_UNCHANGED)
            dp = cv2.imread(os.path.join(raw, 'depth', 'front', '%08d.png' % n), cv2.IMREAD_UNCHANGED).astype(np.float64)
        except Exception:
            continue
        ids = seg[..., 1].astype(np.int64) + 256 * seg[..., 0].astype(np.int64)      # cv2 is BGRA: G = 1, B = 0
        sem = seg[..., 2]
        static = ~np.isin(sem, list(DYN | {0, 11}))
        D = (dp[..., 2] + dp[..., 1] * 256 + dp[..., 0] * 65536) / (256 ** 3 - 1) * 1000
        flow = cv2.calcOpticalFlowFarneback(L0, L, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        boxes = {str(i): b for k in ('vehicles', 'pedestrians', 'obstacles') for i, b in bb.get(k, [])}
        Hh, Ww = L.shape
        bright, visib = float(L.mean()), float(L.std() / 255)
        for o in objs:
            if o not in boxes:
                continue
            (x1, y1), (x2, y2) = boxes[o]
            x1, x2, y1, y2 = max(int(x1), 0), min(int(x2), Ww - 1), max(int(y1), 0), min(int(y2), Hh - 1)
            if x2 < x1 or y2 < y1:
                continue
            sid = ids[y1:y2 + 1, x1:x2 + 1]
            m = sid == (int(o) & 0xFFFF)
            Db = D[y1:y2 + 1, x1:x2 + 1]
            dmed = float(np.median(Db[m])) if m.any() else float(np.median(Db))
            near = (~m) & ~np.isin(sem[y1:y2 + 1, x1:x2 + 1], list(NOOCC)) & (Db < dmed - 0.5)
            vis = float(m.sum() / (m.sum() + near.sum())) if m.sum() + near.sum() > 0 else np.nan
            Lb = L[y1:y2 + 1, x1:x2 + 1]
            r0, r1, c0, c1 = max(y1 - 6, 0), min(y2 + 7, Hh), max(x1 - 6, 0), min(x2 + 7, Ww)
            ring = np.ones((r1 - r0, c1 - c0), bool)
            ring[y1 - r0:y2 + 1 - r0, x1 - c0:x2 + 1 - c0] = False
            fg = Lb[m] if m.any() else Lb.ravel()
            bg = L[r0:r1, c0:c1][ring]
            con = float(abs(fg.mean() - bg.mean()) / 255) if bg.size else np.nan
            F = flow[y1:y2 + 1, x1:x2 + 1][m] if m.any() else flow[y1:y2 + 1, x1:x2 + 1].reshape(-1, 2)
            w = max(int(np.sqrt((x2 - x1 + 1) * (y2 - y1 + 1))), 16)
            q0, q1, p0, p1 = max(y1 - w, 0), min(y2 + w + 1, Hh), max(x1 - w, 0), min(x2 + w + 1, Ww)
            rg = np.ones((q1 - q0, p1 - p0), bool)
            rg[y1 - q0:y2 + 1 - q0, x1 - p0:x2 + 1 - p0] = False
            dz = (D[q0:q1, p0:p1] > 0.5 * dmed) & (D[q0:q1, p0:p1] < 2 * dmed)
            bgm = rg & static[q0:q1, p0:p1] & dz
            if bgm.sum() >= 30:
                ego_f = np.median(flow[q0:q1, p0:p1][bgm], 0)
            else:
                gm = static & (D > 0.5 * dmed) & (D < 2 * dmed)
                ego_f = np.median(flow[gm], 0) if gm.sum() >= 30 else np.median(flow[static], 0) if static.any() else np.zeros(2)
            Fc = F - ego_f
            fm = Fc.mean(0)
            a, e = act(n).get(o), ego(n)
            ve = vel(e)
            va = vel(a)
            vp = vel(act(max(n - 5, 1)).get(o))
            out.append(dict(variant=v, frame=fr, obj=o, size=float(np.sqrt((x2 - x1) * (y2 - y1))), contrast=con, visible=vis,
                            pos_x=float(abs((x1 + x2) / 2 / Ww - 0.5) * 2), pos_y=float(y2 / Hh), dist=dmed,
                            flow=float(np.linalg.norm(Fc, axis=1).mean()), flow_lat=float(abs(fm[0]) / (np.linalg.norm(fm) + 1e-6)),
                            flow_raw=float(np.linalg.norm(F, axis=1).mean()), fver=FVER,
                            accel=float(np.linalg.norm(va - vp) / 0.25), bright=bright, visib=visib, relvel=float(np.linalg.norm(va - ve))))
            objf.setdefault(o, []).append(n)
    tr = {}
    for o, ns in objf.items():                                    # trajectory: heading change over the scored frames at 20 FPS
        ys = []
        for n in range(min(ns), max(ns) + 1):
            r = act(n).get(o)
            if isinstance(r, dict) and 'rotation' in r:
                ys.append(r['rotation']['yaw'])
        tr[o] = float(np.abs(np.diff(np.unwrap(np.radians(ys)))).sum() * 180 / np.pi) if len(ys) > 1 else 0.0
    for r in out:
        r['traj'] = tr.get(r['obj'], 0.0)
    return out


def compute(need):
    """need: DataFrame variant (clip name as in the crtp roots, piece suffix stripped), frame, obj -> cached features for those rows"""
    os.makedirs(OUT, exist_ok=True)
    have = pd.read_parquet(CACHE) if os.path.exists(CACHE) else None
    if have is not None and ('fver' not in have or (have.fver != FVER).any()):
        have = have[have.get('fver', pd.Series(0, index=have.index)) == FVER] if 'fver' in have else None
    if have is not None and len(have):
        k = set(zip(have.variant, have.frame, have.obj))
        need = need[[x not in k for x in zip(need.variant, need.frame, need.obj)]]
    need = need.drop_duplicates()
    if len(need):
        RI = raw_index()
        jobs = []
        for v, g in need.groupby('variant'):
            crd = os.path.join(CRTP, v) if os.path.isdir(os.path.join(CRTP, v)) else os.path.join(CRTP_TR, v)
            if v in RI and os.path.isdir(crd):
                jobs.append((v, RI[v], crd, list(zip(g.frame, g.obj))))
        with Pool(8) as p:
            rows = [r for rs in p.imap_unordered(clip, jobs, chunksize=4) for r in rs]
        new = pd.DataFrame(rows)
        have = new if have is None else pd.concat([have, new], ignore_index=True)
        have.to_parquet(CACHE)
        print('features: +%d rows (%d clips), cache %d' % (len(new), len(jobs), len(have)))
    return have
