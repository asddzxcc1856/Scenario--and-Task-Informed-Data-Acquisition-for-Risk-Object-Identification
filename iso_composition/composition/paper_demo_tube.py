"""Demonstration GIF of risk tubes (user 11-24: predicted risk tube vs ground-truth risk tube, shown visually, no Risk-IoU numbers).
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
W, PH, HEAD, BAR, TL = 480, 192, 54, 26, 30
f = PD.f
GREEN, RED = (40, 200, 90), (228, 40, 40)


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
    H = HEAD + 3 * (BAR + PH + TL) + 30
    frames, durs = [intro((W, H))], [7000]
    for _, pk in pick.iterrows():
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
                # predicted tubes (any object), farthest step first so the current step is on top
                for _, r in q.iterrows():
                    for k in range(7, -1, -1):
                        if r['p%d' % k] and ci + k < len(allf):
                            bb = gtb[allf[ci + k]].get(r.obj_id)
                            if bb:
                                (x1, y1), (x2, y2) = bb
                                od.rectangle([x1, y1, x2, y2], fill=RED + (int(110 - 10 * k),), outline=RED + (200,), width=1)
                # ground-truth tube of the risk object
                rr = q[q.obj_id == o]
                if len(rr):
                    r = rr.iloc[0]
                    for k in range(8):
                        if r['g%d' % k] and ci + k < len(allf):
                            bb = gtb[allf[ci + k]].get(o)
                            if bb:
                                (x1, y1), (x2, y2) = bb
                                dashed(od, [x1 - 2, y1 - 2, x2 + 2, y2 + 2], GREEN + (int(255 - 20 * k),), 4 if k == 0 else 3)
                im = Image.alpha_composite(base, ov).convert('RGB').resize((W, PH), Image.BILINEAR)
                canvas.paste(im, (0, y0 + BAR))
                # time bar
                yb = y0 + BAR + PH + 6
                d.rectangle([12, yb, W - 12, yb + 7], fill=(225, 225, 222))
                for gi in sorted(gt_frames):
                    if t0 <= gi < t1:
                        d.rectangle([tx(gi), yb, tx(gi + 1), yb + 7], fill=(40, 170, 80))
                if len(rr):
                    r = rr.iloc[0]
                    for k in range(8):
                        if r['p%d' % k]:
                            d.rectangle([tx(ci + k), yb + 10, tx(ci + k + 1), yb + 17], fill=RED)
                d.line([tx(ci), yb - 3, tx(ci), yb + 20], fill=(20, 20, 20), width=2)
            yl = H - 22
            d.rectangle([12, yl + 2, 26, yl + 14], fill=RED)
            d.text((32, yl), 'predicted risk tube', font=f(11), fill=(60, 60, 60))
            dashed(d, [160, yl + 2, 176, yl + 14], GREEN, 2, 3)
            d.text((182, yl), 'ground-truth risk tube', font=f(11), fill=(60, 60, 60))
            d.line([330, yl + 1, 330, yl + 15], fill=(20, 20, 20), width=2)
            d.text((336, yl), 'now', font=f(11), fill=(60, 60, 60))
            frames.append(canvas)
            durs.append(600 if fn != wins[-1] else 1600)
    out = os.path.join(OD, 'demo_tube.gif')
    pal = [fr.convert('P', palette=Image.ADAPTIVE, colors=128) for fr in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=True)
    # mp4 with the same timing (concat demuxer)
    tmp = os.path.join(OD, '_tube_frames')
    os.makedirs(tmp, exist_ok=True)
    lst = []
    for i, (fr, du) in enumerate(zip(frames, durs)):
        pth = os.path.join(tmp, '%04d.png' % i)
        fr.save(pth)
        lst.append("file '%s'\nduration %.3f" % (pth, du / 1000))
    lst.append("file '%s'" % os.path.join(tmp, '%04d.png' % (len(frames) - 1)))
    open(os.path.join(tmp, 'list.txt'), 'w').write('\n'.join(lst))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', os.path.join(tmp, 'list.txt'), '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=25',
                    '-pix_fmt', 'yuv420p', '-movflags', 'faststart', os.path.join(OD, 'demo_tube.mp4')])
    frames[1 + len(frames) // 3].save(os.path.join(OD, 'demo_tube_frame.png'))
    print(out, len(frames), '%.1f MB' % (os.path.getsize(out) / 1e6), 'duration %.1f s' % (sum(durs) / 1000))


if __name__ == '__main__':
    main()
