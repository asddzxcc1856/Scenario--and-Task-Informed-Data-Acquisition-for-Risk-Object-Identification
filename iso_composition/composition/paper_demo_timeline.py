"""TIMELINE-ONLY variant (user 11-24: show the tube only on a timeline, no future boxes on the image, one GIF per clip).
Image shows the current frame with the annotated risk object's current box (green dashed) for identification only.
Timeline per model: row 1 ground-truth risky frames of the risk object over the clip, row 2 the tube the model predicts now, tick = now.
    python paper_demo_timeline.py [n_clips]   -> out/d3h/paper/rq3/tube_<k>_<composition>_source.gif (source-data card) and _timeline.gif / .mp4

Original description: Demonstration GIF of risk tubes (user 11-24: predicted risk tube vs ground-truth risk tube, shown visually, no Risk-IoU numbers).
Same models as paper_demo.py (fixed before choosing clips): Full-64 median seed, Random32 median run, the weaker Transfer-32 run.
A risk tube = the 8 future steps (one per prediction window, 5 camera frames apart) in which an object is risky: g0..g7 ground truth,
p0..p7 prediction (score >= 0.5), per object and window in the rows_detd3 dumps.  Drawn on the current camera frame as the object's future boxes
(GT tracker, 2d_bbs_front): green outlines = ground-truth tube of the annotated risk object, red fill = predicted tube of any object
(red on another object = false alarm).  The bar under each panel shows the same in time: green = ground-truth risky frames of the risk
object over the clip, red = the tube the model predicts at this moment, black tick = now.
    python paper_demo_tube.py [n_clips]   -> out/d3h/paper/rq3/demo_tube.gif / .mp4"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import paper_demo as PD
from bpt_space import where_map

OD = PD.OD
MODELS = PD.MODELS
W, PH, HEAD, BAR, TL = 480, 192, 54, 26, 62
f = PD.f
GREEN, RED = (40, 200, 90), (228, 40, 40)
NOW = (30, 110, 200)
RAMP = [(240, 238, 248), (196, 186, 236), (150, 130, 222), (98, 80, 200), (52, 30, 140)]   # one hue, light -> dark (Risk-IoU 0 -> 1)


def ramp(t):
    t = min(1.0, max(0.0, t)) * (len(RAMP) - 1)
    i = min(int(t), len(RAMP) - 2)
    u = t - i
    return tuple(int(a * (1 - u) + b * u) for a, b in zip(RAMP[i], RAMP[i + 1]))


PAT = [('D1+D3', 'Type + junction', (178, 60, 20)), ('D1+D2', 'Type + behaviour', (230, 120, 50)), ('D1', 'Type only', (245, 180, 90)),
       ('D2+D3', 'Behaviour + junction', (40, 120, 140)), ('D2', 'Behaviour only', (110, 175, 185)), ('D3', 'Junction only', (185, 210, 214))]


def sources():
    """training windows per composition for each demo model: Random32 / Transfer-32 from their designs; Full-64 = every scope composition
    with its single-composition windows (pairs.csv source_windows; Full-64 used all of them)"""
    import json
    TD = PD.A.TD
    D = json.load(open(os.path.join(TD, 'design.json')))
    out = {'Random32': next(r for r in D['runs'] if r['name'] == MODELS[1][1])['used_compositions']}
    for fn in ['h2_design.json'] + [x for x in os.listdir(TD) if x.startswith('h2_design_')]:
        h = json.load(open(os.path.join(TD, fn)))
        if h['run']['name'] == MODELS[2][1]:
            out['Transfer-32'] = h['run']['used_compositions']
    P = pd.read_csv(os.path.join(TD, 'pairs.csv'))
    out['Full-64'] = P.drop_duplicates('source').set_index('source').source_windows.astype(int).to_dict()
    return out


def share(uc, target):
    """pattern -> (windows, [(composition, windows)]) of training compositions sharing exactly that pattern with the target"""
    t = tuple(target.split('|'))
    res = {k: [0, []] for k, _, _ in PAT}
    for c, w_ in uc.items():
        if w_ <= 0:
            continue
        m = PD.A.shared(tuple(c.split('|')), t)
        if m in res:
            res[m][0] += w_
            res[m][1].append((c, w_))
    for k in res:
        res[k][1].sort(key=lambda z: -z[1])
    return res


def source_card(size, target, SH):
    c = Image.new('RGB', size, (250, 250, 248))
    d = ImageDraw.Draw(c)
    d.text((16, 14), 'Target (held-out, never trained)', font=f(12), fill=(90, 90, 90))
    d.text((16, 32), target.replace('|', ' \u00b7 '), font=f(18, True), fill=(15, 15, 15))
    d.text((16, 62), 'Source data: training windows that share part of the target', font=f(13, True), fill=(30, 30, 30))
    tv = target.split('|')
    ex = {'D1+D3': '%s \u00b7 * \u00b7 %s' % (tv[0], tv[2]), 'D1+D2': '%s \u00b7 %s \u00b7 *' % (tv[0], tv[1]), 'D1': '%s \u00b7 * \u00b7 *' % tv[0],
          'D2+D3': '* \u00b7 %s \u00b7 %s' % (tv[1], tv[2]), 'D2': '* \u00b7 %s \u00b7 *' % tv[1], 'D3': '* \u00b7 * \u00b7 %s' % tv[2]}
    y = 92
    cx = [200, 290, 380]
    for j, (nm, _, _, col) in enumerate(MODELS):
        d.rectangle([cx[j] - 4, y, cx[j] + 80, y + 20], fill=col)
        d.text((cx[j], y + 3), nm, font=f(11, True), fill=(255, 255, 255))
    y += 28
    for k, lab, pc in PAT:
        d.rectangle([16, y + 2, 28, y + 14], fill=pc)
        d.text((34, y), lab, font=f(12, True), fill=(30, 30, 30))
        d.text((34, y + 15), ex[k], font=f(9), fill=(110, 110, 110))
        for j, (nm, _, _, _) in enumerate(MODELS):
            w_, cs = SH[nm][k]
            d.text((cx[j], y), '{:,}'.format(w_), font=f(13, True), fill=(20, 20, 20) if w_ else (170, 170, 170))
            d.text((cx[j], y + 16), '%d comps' % len(cs), font=f(9), fill=(110, 110, 110))
        y += 36
    y += 6
    d.text((16, y), 'risk windows (number of source compositions); * = a different value', font=f(10), fill=(110, 110, 110))
    y += 26
    d.text((16, y), 'Transfer-32 sources sharing the type:', font=f(12, True), fill=(235, 104, 52))
    y += 20
    lst = SH['Transfer-32']['D1+D3'][1] + SH['Transfer-32']['D1+D2'][1] + SH['Transfer-32']['D1'][1]
    for c_, w_ in lst[:9]:
        d.text((26, y), '\u2022 ' + c_.replace('|', ' \u00b7 '), font=f(11), fill=(50, 50, 50))
        d.text((W - 70, y), '{:,}'.format(w_), font=f(11), fill=(90, 90, 90))
        y += 17
    if len(lst) > 9:
        d.text((26, y), '+ %d more' % (len(lst) - 9), font=f(11), fill=(120, 120, 120))
    y += 26
    d.text((16, y), 'Random32 sources sharing the type:', font=f(12, True), fill=(42, 120, 214))
    y += 20
    lst = SH['Random32']['D1+D3'][1] + SH['Random32']['D1+D2'][1] + SH['Random32']['D1'][1]
    for c_, w_ in lst[:6]:
        d.text((26, y), '\u2022 ' + c_.replace('|', ' \u00b7 '), font=f(11), fill=(50, 50, 50))
        d.text((W - 70, y), '{:,}'.format(w_), font=f(11), fill=(90, 90, 90))
        y += 17
    if not lst:
        d.text((26, y), 'none', font=f(11), fill=(120, 120, 120))
    elif len(lst) > 6:
        d.text((26, y), '+ %d more' % (len(lst) - 6), font=f(11), fill=(120, 120, 120))
    return c


def tube_rows(run):
    import glob
    cols = ['variant', 'frame', 'obj_id', 'risk', 'risk_iou'] + ['g%d' % i for i in range(8)] + ['p%d' % i for i in range(8)]
    return pd.concat([pd.read_parquet(p, columns=cols) for p in sorted(glob.glob(os.path.join(PD.P1, 'rows_detd3_%s_test' % run, 'chunk_*.parquet')))])


def dashed(d, bb, col, w=2, dash=5):
    x1, y1, x2, y2 = bb
    for xx in np.arange(x1, x2, dash * 2):
        d.line([xx, y1, min(xx + dash, x2), y1], fill=col, width=w)
        d.line([xx, y2, min(xx + dash, x2), y2], fill=col, width=w)
    for yy in np.arange(y1, y2, dash * 2):
        d.line([x1, yy, x1, min(yy + dash, y2)], fill=col, width=w)
        d.line([x2, yy, x2, min(yy + dash, y2)], fill=col, width=w)


def intro(size):
    c = Image.new('RGB', size, (250, 250, 248))
    d = ImageDraw.Draw(c)
    d.text((24, 30), 'Risk tube: prediction vs ground truth', font=f(20, True), fill=(15, 15, 15))
    d.text((24, 60), 'Held-out scenarios no model was trained on', font=f(13), fill=(90, 90, 90))
    y = 110
    for nm, _, sub, col in MODELS:
        d.rectangle([24, y, 40, y + 16], fill=col)
        d.text((50, y - 1), nm, font=f(15, True), fill=(20, 20, 20))
        d.text((50 + d.textlength(nm, font=f(15, True)) + 10, y + 2), sub, font=f(12), fill=(100, 100, 100))
        y += 30
    y += 20
    d.text((24, y), 'How to read', font=f(15, True), fill=(20, 20, 20))
    y += 30
    # sample tube drawing
    for k in range(5):
        x = 40 + k * 22
        a = 255 - k * 35
        d.rectangle([x, y + 10 - k * 2, x + 40, y + 50 - k * 2], fill=tuple(int(250 - (250 - c_) * (0.5 - k * .08)) for c_ in RED))
    for k in range(5):
        x = 40 + k * 22
        dashed(d, [x, y + 10 - k * 2, x + 40, y + 50 - k * 2], GREEN, 2)
    d.text((190, y + 4), 'Boxes = where the object will be over', font=f(12), fill=(60, 60, 60))
    d.text((190, y + 20), 'the next 8 steps (about 3 seconds).', font=f(12), fill=(60, 60, 60))
    d.text((190, y + 40), 'green dashed = ground-truth risk tube', font=f(12, True), fill=(30, 150, 70))
    d.text((190, y + 56), 'red fill = predicted risk tube', font=f(12, True), fill=RED)
    y += 100
    d.rectangle([40, y, 440, y + 8], fill=(225, 225, 222))
    d.rectangle([120, y, 360, y + 8], fill=(40, 170, 80))
    d.rectangle([150, y + 11, 300, y + 19], fill=RED)
    d.line([150, y - 4, 150, y + 23], fill=(20, 20, 20), width=2)
    d.text((40, y + 28), 'Time bar under each model: green = when the object is truly', font=f(12), fill=(60, 60, 60))
    d.text((40, y + 44), 'risky, red = the tube predicted now, black tick = now.', font=f(12), fill=(60, 60, 60))
    d.text((40, y + 70), 'A good model fills the green with red, early, and puts', font=f(12, True), fill=(20, 20, 20))
    d.text((40, y + 86), 'no red on other objects.', font=f(12, True), fill=(20, 20, 20))
    return c


def main():
    n_clips = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    HO = set(pd.read_csv(os.path.join(PD.A.TD, 'targets.csv')).target)
    rec = pd.read_parquet(os.path.join(PD.A.OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].copy()
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    rec = rec[rec.c.isin(HO)][['variant', 'obj', 'event', 'c']]
    X = {nm: tube_rows(run) for nm, run, _, _ in MODELS}
    S = {nm: x[x.risk == 1].groupby(['variant', 'obj_id']).risk_iou.mean().rename(nm) for nm, x in X.items()}
    T = pd.concat(S.values(), axis=1).reset_index().rename(columns={'obj_id': 'obj'}).merge(rec, on=['variant', 'obj'])
    T['margin'] = T['Transfer-32'] - T[['Full-64', 'Random32']].max(1)
    pick = T[(T['Transfer-32'] >= .4) & (T.margin > .15)].sort_values('margin', ascending=False).drop_duplicates('c').drop_duplicates('event').head(n_clips)
    print(pick[['c', 'variant', 'obj']].to_string())
    wm = where_map()
    H = HEAD + 3 * (BAR + PH + TL) + 48
    SRC = sources()
    for ci_, (_, pk) in enumerate(pick.iterrows()):
        SH = {nm: share(SRC[nm], pk.c) for nm, _, _, _ in MODELS}
        smax = max(sum(SH[nm][k][0] for k, _, _ in PAT) for nm in SH)
        slug = pk.c.replace('|', '_').replace(' ', '').replace(',', '')
        card = source_card((W, 660), pk.c, SH)
        save([card], [6000], 'tube_%d_%s_source' % (ci_ + 1, slug))
        frames, durs = [], []
        v, o = pk.variant, pk.obj
        bdir = os.path.join(wm[v], '2d_bbs_front')
        gtb = {}
        for fnp in sorted(os.listdir(bdir)):
            a_ = np.load(os.path.join(bdir, fnp), allow_pickle=True).item()
            gtb[fnp[:4]] = {i: bb for k in a_ if isinstance(a_[k], list) for i, bb in a_[k]}
        allf = sorted(gtb)
        xr = X['Transfer-32']
        wins = sorted(xr[(xr.variant == v) & (xr.obj_id == o)].frame.unique())
        # ground-truth risky frames of the risk object (union of g over windows)
        gt_frames = set()
        for _, r in xr[(xr.variant == v) & (xr.obj_id == o)].iterrows():
            i0 = allf.index(r.frame) if r.frame in allf else None
            for k in range(8):
                if r['g%d' % k] and i0 is not None:
                    gt_frames.add(i0 + k)
        t0, t1 = allf.index(wins[0]), allf.index(wins[-1]) + 8
        tx = lambda i: 12 + (W - 24) * (i - t0) / max(1, t1 - t0)
        for fn in wins:
            ci = allf.index(fn)
            canvas = Image.new('RGB', (W, H), (250, 250, 248))
            d = ImageDraw.Draw(canvas)
            d.text((12, 8), 'Held-out scenario (no model trained on this composition)', font=f(12), fill=(90, 90, 90))
            d.text((12, 26), pk.c.replace('|', ' · '), font=f(17, True), fill=(15, 15, 15))
            base = Image.open(os.path.join(wm[v], 'rgb_front', fn + '.jpg')).convert('RGBA')
            for i, (nm, run, sub, col) in enumerate(MODELS):
                y0 = HEAD + i * (BAR + PH + TL)
                d.rectangle([0, y0, W, y0 + BAR], fill=col)
                d.text((10, y0 + 5), nm, font=f(14, True), fill=(255, 255, 255))
                d.text((W - 10 - d.textlength(sub, font=f(11)), y0 + 7), sub, font=f(11), fill=(240, 240, 240))
                x = X[nm]
                q = x[(x.variant == v) & (x.frame == fn)]
                ov = Image.new('RGBA', base.size, (0, 0, 0, 0))
                od = ImageDraw.Draw(ov)
                rr = q[q.obj_id == o]
                # objects the model calls risky NOW (current step p0: score >= 0.5): solid red box (on another object = false alarm)
                now_risky = set(q[q.p0 > 0].obj_id)
                for oid, ((x1, y1), (x2, y2)) in gtb.get(fn, {}).items():
                    if oid in now_risky:
                        od.rectangle([x1 - 4, y1 - 4, x2 + 4, y2 + 4], outline=RED + (255,), width=4)
                bb = gtb.get(fn, {}).get(o)
                if bb:
                    (x1, y1), (x2, y2) = bb
                    dashed(od, [x1, y1, x2, y2], GREEN + (255,), 3)
                im = Image.alpha_composite(base, ov).convert('RGB').resize((W, PH), Image.BILINEAR)
                canvas.paste(im, (0, y0 + BAR))
                # three timelines (history up to now): label | risk score >= threshold | Risk-IoU (0-1 colour)
                yb = y0 + BAR + PH + 8
                xl = 92
                txl = lambda i_: xl + (W - 12 - xl) * (i_ - t0) / max(1, t1 - t0)
                rows3 = [('Label', yb), ('Risk ≥ 0.5', yb + 17), ('Risk-IoU', yb + 34)]
                for lab_, yy in rows3:
                    d.text((10, yy - 1), lab_, font=f(11, True), fill=(30, 30, 30))
                    d.rectangle([xl, yy, W - 12, yy + 11], fill=(232, 232, 229))
                for gi in sorted(gt_frames):
                    if t0 <= gi < t1:
                        d.rectangle([txl(gi), yb, txl(gi + 1), yb + 11], fill=(20, 20, 20))
                hist = x[(x.variant == v) & (x.obj_id == o) & (x.frame <= fn)]
                for wf, wp0, wv in zip(hist.frame, hist.p0, hist.risk_iou):
                    if wf not in allf:
                        continue
                    wi = allf.index(wf)
                    if wp0 > 0:
                        d.rectangle([txl(wi), yb + 17, txl(wi + 1), yb + 28], fill=RED)
                    if np.isfinite(wv):
                        d.rectangle([txl(wi), yb + 34, txl(wi + 1), yb + 45], fill=ramp(float(wv)))
                d.polygon([(txl(ci) - 5, yb - 8), (txl(ci) + 5, yb - 8), (txl(ci), yb - 2)], fill=NOW)
                d.line([txl(ci), yb - 2, txl(ci), yb + 48], fill=NOW, width=2)
            yl = H - 40
            dashed(d, [12, yl + 2, 28, yl + 14], GREEN, 2, 3)
            d.text((34, yl), 'annotated risk object', font=f(11), fill=(60, 60, 60))
            d.rectangle([186, yl + 1, 202, yl + 15], outline=RED, width=3)
            d.text((208, yl), 'model: risky now (score ≥ 0.5)', font=f(11), fill=(60, 60, 60))
            yl += 18
            d.rectangle([12, yl + 3, 30, yl + 13], fill=(20, 20, 20))
            d.text((35, yl), 'label', font=f(11), fill=(60, 60, 60))
            d.rectangle([74, yl + 3, 92, yl + 13], fill=RED)
            d.text((97, yl), 'risk ≥ 0.5', font=f(11), fill=(60, 60, 60))
            d.text((170, yl), 'Risk-IoU 0', font=f(11), fill=(60, 60, 60))
            for j_ in range(60):
                d.line([235 + j_, yl + 3, 235 + j_, yl + 13], fill=ramp(j_ / 59))
            d.text((300, yl), '1', font=f(11), fill=(60, 60, 60))
            d.line([330, yl + 1, 330, yl + 15], fill=NOW, width=2)
            d.text((336, yl), 'now', font=f(11), fill=(60, 60, 60))
            frames.append(canvas)
            durs.append(900 if fn != wins[-1] else 2500)
        save(frames, durs, 'tube_%d_%s_timeline' % (ci_ + 1, slug))


def save(frames, durs, name):
    out = os.path.join(OD, name + '.gif')
    # per-frame palette: adaptive colours for the photo + the exact legend / timeline colours pinned
    keyc = [RED, (20, 20, 20), NOW, (232, 232, 229), GREEN, (250, 250, 248), (235, 104, 52), (42, 120, 214), (30, 30, 30), (255, 255, 255), (60, 60, 60)] + [ramp(j / 15) for j in range(16)] + [pc for _, _, pc in PAT]
    pal = []
    for fr in frames:
        q0 = fr.quantize(colors=256 - len(keyc), method=Image.MEDIANCUT)
        pref = Image.new('P', (1, 1))
        pref.putpalette(q0.getpalette()[:(256 - len(keyc)) * 3] + [v for c_ in keyc for v in c_])
        pal.append(fr.quantize(palette=pref, dither=Image.NONE))
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=True)
    tmp = os.path.join(OD, '_tube_frames', name)
    os.makedirs(tmp, exist_ok=True)
    lst = []
    for i, (fr, du) in enumerate(zip(frames, durs)):
        pth = os.path.join(tmp, '%04d.png' % i)
        fr.save(pth)
        lst.append("file '%s'\nduration %.3f" % (pth, du / 1000))
    lst.append("file '%s'" % os.path.join(tmp, '%04d.png' % (len(frames) - 1)))
    open(os.path.join(tmp, 'list.txt'), 'w').write('\n'.join(lst))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', os.path.join(tmp, 'list.txt'), '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=25',
                    '-pix_fmt', 'yuv420p', '-movflags', 'faststart', os.path.join(OD, name + '.mp4')])
    frames[len(frames) // 2].save(os.path.join(OD, name + '_frame.png'))
    print(out, len(frames), '%.1f MB' % (os.path.getsize(out) / 1e6), 'duration %.1f s' % (sum(durs) / 1000))


if __name__ == '__main__':
    main()
