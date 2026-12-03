"""Composition-sampling experiment: scenario features per risk record, for the composition-coherence check (user 2026-11-13: the
ISO tags of a composition being the same is not enough; the scenarios of one composition must also be similar as FEATURES, i.e. form
one cluster, for the ID / OOD test to be reasonable).

View P (physical, model-independent), one row per (variant, risk object) of records.parquet in K, from the raw variant files:
  bbox  (2d_bbs_front, 640 x 256 image)  visible fraction of frames; box centre x / y and log area at first visibility, at the first
        GT-risk frame and at the last visible frame; per-frame rate of centre-x and of log area (approach); spread of centre x
  world (actors_data loc, frames 5 sim steps apart)  speed mean / max / sd, total heading change, path straightness
  risk  (risk_interval_H8_new)  fraction of frames the object is risky at horizon 1, first risky frame / number of frames
  scene  mean number of vehicles / pedestrians / obstacles in view; density low / mid / high
  event (rb_variants.parquet, only when the object is the event's interactor; else missing + indicator)  min distance, first
        distance, mean closing speed over the distance curve, critical frame / number of frames
View Z (learned) is read in cs_coherence.py from the DET A_full dumps (phase1/out/rows_zsdet_A_{train,test}).
    python cs_features.py  ->  out/cs/feat_phys.parquet"""
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from cs_space import CS

R = '/media/hcis-s25/data/wang/RiskBench/subset_probe_mcr'
RBV = ('/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis/'
       'six_layer/riskbench/rb_variants.parquet')
W, H = 640.0, 256.0
CATS = ('vehicles', 'pedestrians', 'obstacles')


def vdir(variant, split):
    return os.path.realpath(os.path.join(R, 'CS_test/test' if split == 'test' else 'CS_A_full/train', variant))


def one(job):
    variant, split, objs = job
    d = vdir(variant, split)
    stems = sorted(f[:4] for f in os.listdir(os.path.join(d, '2d_bbs_front')))
    F = len(stems)
    boxes = {o: [None] * F for o in objs}
    locs = {o: [None] * F for o in objs}
    risk = {o: np.zeros(F) for o in objs}
    nv, npd, nob = [], [], []
    for t, s in enumerate(stems):
        b = np.load(os.path.join(d, '2d_bbs_front', s + '.npy'), allow_pickle=True).item()
        nv.append(len(b.get('vehicles', []))); npd.append(len(b.get('pedestrians', []))); nob.append(len(b.get('obstacles', [])))
        for c in CATS + ('phantom_objects',):
            for i, bb in b.get(c, []):
                if int(i) in boxes:
                    boxes[int(i)][t] = (bb[0][0], bb[0][1], bb[1][0], bb[1][1])
        a = os.path.join(d, 'actors_data', s + '.json')
        if os.path.exists(a):
            js = json.load(open(a))
            for o in objs:
                if str(o) in js:
                    locs[o][t] = js[str(o)]['loc'][:2]
        h = os.path.join(d, 'risk_interval_H8_new', s + '.npy')
        if os.path.exists(h):
            for k, v in np.load(h, allow_pickle=True).item().items():
                if int(k) in risk:
                    risk[int(k)][t] = float(np.asarray(v)[0])
    out = []
    for o in objs:
        r = dict(variant=variant, obj=o, n_frames=F, nveh=np.mean(nv), nped=np.mean(npd), nobs=np.mean(nob))
        vis = [t for t in range(F) if boxes[o][t] is not None and boxes[o][t][2] > boxes[o][t][0] and boxes[o][t][3] > boxes[o][t][1]]
        r['vis_frac'] = len(vis) / F
        cx = {t: 0.5 * (boxes[o][t][0] + boxes[o][t][2]) / W for t in vis}
        cy = {t: 0.5 * (boxes[o][t][1] + boxes[o][t][3]) / H for t in vis}
        la = {t: np.log((boxes[o][t][2] - boxes[o][t][0]) * (boxes[o][t][3] - boxes[o][t][1]) / (W * H)) for t in vis}
        rk = [t for t in range(F) if risk[o][t] > 0]
        r['risk_frac'] = len(rk) / F
        r['risk_first'] = rk[0] / F if rk else np.nan
        if vis:
            tr = min(vis, key=lambda t: abs(t - rk[0])) if rk else vis[0]
            for tag, t in (('first', vis[0]), ('risk', tr), ('last', vis[-1])):
                r['cx_' + tag], r['cy_' + tag], r['la_' + tag] = cx[t], cy[t], la[t]
            if len(vis) > 1:
                ts = np.array(vis, float)
                r['cx_rate'] = np.polyfit(ts, [cx[t] for t in vis], 1)[0]
                r['la_rate'] = np.polyfit(ts, [la[t] for t in vis], 1)[0]
                r['cx_sd'] = float(np.std([cx[t] for t in vis]))
        P = np.array([p for p in locs[o] if p is not None], float)
        if len(P) > 2:
            v = np.diff(P, axis=0)
            sp = np.linalg.norm(v, axis=1)
            r['spd_mean'], r['spd_max'], r['spd_sd'] = sp.mean(), sp.max(), sp.std()
            mv = v[sp > 0.05]
            if len(mv) > 1:
                hd = np.unwrap(np.arctan2(mv[:, 1], mv[:, 0]))
                r['head_change'] = float(abs(hd[-1] - hd[0]))
            path = sp.sum()
            r['straight'] = float(np.linalg.norm(P[-1] - P[0]) / path) if path > 0.5 else 1.0
        out.append(r)
    return out


def main():
    d = pd.read_parquet(os.path.join(CS, 'records.parquet'))
    d = d[d.in_K]
    jobs = [(v, g.cs_split.iloc[0], sorted(set(int(o) for o in g.obj))) for v, g in d.groupby('variant')]
    with Pool(16) as p:
        rows = [r for rs in p.imap_unordered(one, jobs, chunksize=4) for r in rs]
    f = pd.DataFrame(rows)
    # event-level interactor features (raw distance curve), only for the interactor object
    x = pd.read_parquet(RBV)
    x['key'] = x.basic_id + '_' + x.variant
    x = x.set_index('key')
    ev = []
    for v, o in zip(f.variant, f.obj):
        q = x.loc[v] if v in x.index else None
        if q is None or q.interactor_id != q.interactor_id or int(q.interactor_id) != o:
            ev.append(dict(ev_min=np.nan, ev_first=np.nan, ev_close=np.nan, ev_crit=np.nan))
            continue
        c = np.array(json.loads(q.dist_curve), float) if isinstance(q.dist_curve, str) else np.array([])
        ev.append(dict(ev_min=q.risk_min_dist, ev_first=q.risk_dist_first,
                       ev_close=float((c[0] - c.min()) / max(1, int(np.argmin(c)))) if len(c) > 1 else np.nan,
                       ev_crit=q.critical_frame / q.n_frames if q.critical_frame == q.critical_frame and q.n_frames else np.nan))
    f = pd.concat([f.reset_index(drop=True), pd.DataFrame(ev)], axis=1)
    f['ev_has'] = f.ev_min.notna().astype(float)
    dens = x.reindex(f.variant).density.values
    for k in ('low', 'mid', 'high'):
        f['dens_' + k] = (dens == k).astype(float)
    f = f.merge(d[['variant', 'obj', 'event', 'comp', 'cs_split']], on=['variant', 'obj'])
    f.to_parquet(os.path.join(CS, 'feat_phys.parquet'), index=False)
    print('records %d (train %d test %d) | features %d | missing share per column:' % (len(f), (f.cs_split == 'train').sum(),
          (f.cs_split == 'test').sum(), f.shape[1] - 4))
    print(f.isna().mean().round(2)[f.isna().mean() > 0].to_string())


if __name__ == '__main__':
    main()
