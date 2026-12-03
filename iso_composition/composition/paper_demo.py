"""Demonstration GIF (user 11-24): Transfer-32 vs Random32 vs Full-64 on held-out scenarios no model trained on.
Representative models, chosen by held-out macro Risk-IoU before looking at any clip: Random32 = the median run, Full-64 = the median seed,
Transfer-32 = the WEAKER of its two runs.  Clips = held-out risk records where Transfer-32 beats both, one per composition, largest margin first.
Each frame (one prediction window, every 5 camera frames): object boxes from the GT tracker; red fill = the model predicts a risk tube for the
object (pred_vol > 0), opacity = its peak risk score; green dashed = the annotated risk object.  Ends with the aggregate held-out result.
    python paper_demo.py [n_clips]   -> out/d3h/paper/rq3/demo.gif (+ demo_first.png)"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import d3t_analyze as A
from bpt_space import where_map
from capability import P1

OD = os.path.join(A.OUT, 'd3h', 'paper', 'rq3')
MODELS = [('Full-64', 'D3_FULL_N64_t2', '19,387 windows · 64 comps', (30, 30, 30)),
          ('Random32', 'D3T_r17', '6,000 windows · 32 random', (42, 120, 214)),
          ('Transfer-32', 'D3H2_S02', '6,000 windows · 32 transfer-guided', (235, 104, 52))]
W, PH = 480, 192                        # panel size (source 640 x 256)
HEAD, BAR, STRIP = 54, 30, 12
FONT = '/home/hcis-s25/miniconda3/envs/CRTP/lib/python3.7/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf'
FONTB = FONT.replace('DejaVuSans.ttf', 'DejaVuSans-Bold.ttf')
f = lambda s, b=False: ImageFont.truetype(FONTB if b else FONT, s)


def rows(run):
    return pd.concat([pd.read_parquet(p, columns=['variant', 'frame', 'obj_id', 'risk', 'risk_iou', 'pred_vol', 'bx1', 'by1', 'bx2', 'by2'] + ['s%d' % i for i in range(8)])
                      for p in sorted(glob.glob(os.path.join(P1, 'rows_detd3_%s_test' % run, 'chunk_*.parquet')))])


def main():
    n_clips = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    HO = set(pd.read_csv(os.path.join(A.TD, 'targets.csv')).target)
    rec = pd.read_parquet(os.path.join(A.OUT, 'bpt', 'records.parquet'))
    rec = rec[rec.cs_split == 'test'].copy()
    rec['c'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    rec = rec[rec.c.isin(HO)][['variant', 'obj', 'event', 'c']]
    X = {nm: rows(run) for nm, run, _, _ in MODELS}
    S = {}
    for nm, x in X.items():
        S[nm] = x[x.risk == 1].groupby(['variant', 'obj_id']).risk_iou.mean().rename(nm)
    T = pd.concat(S.values(), axis=1).reset_index().rename(columns={'obj_id': 'obj'}).merge(rec, on=['variant', 'obj'])
    T['margin'] = T['Transfer-32'] - T[['Full-64', 'Random32']].max(1)
    T = T[(T['Transfer-32'] >= .4) & (T.margin > .15)].sort_values('margin', ascending=False)
    pick = T.drop_duplicates('c').drop_duplicates('event').head(n_clips)
    print(pick[['c', 'variant', 'obj', 'Full-64', 'Random32', 'Transfer-32']].to_string())
    wm = where_map()
    frames, durs = [], []
    for _, p in pick.iterrows():
        v, o = p.variant, p.obj
        bdir = os.path.join(wm[v], '2d_bbs_front')
        gtb = {}
        for fnp in sorted(os.listdir(bdir)):
            a_ = np.load(os.path.join(bdir, fnp), allow_pickle=True).item()
            gtb[fnp[:4]] = {i: bb for k in a_ if isinstance(a_[k], list) for i, bb in a_[k]}
        vis = [k_ for k_ in sorted(gtb) if o in gtb[k_]]
        allf = sorted(gtb)
        j = allf.index(vis[0])
        while j + 1 < len(allf) and o in gtb[allf[j + 1]]:
            j += 1
        fr = allf[max(0, allf.index(vis[0]) - 1): j + 2][-16:]
        img_dir = os.path.join(wm[v], 'rgb_front')
        for k, fn in enumerate(fr):
            canvas = Image.new('RGB', (W, HEAD + 3 * (BAR + PH + STRIP) + 26), (250, 250, 248))
            d = ImageDraw.Draw(canvas)
            d.text((12, 8), 'Held-out scenario (no model trained on this composition)', font=f(13), fill=(90, 90, 90))
            d.text((12, 27), p.c.replace('|', ' · '), font=f(17, True), fill=(15, 15, 15))
            base = Image.open(os.path.join(img_dir, fn + '.jpg')).convert('RGB')
            for i, (nm, run, sub, col) in enumerate(MODELS):
                y0 = HEAD + i * (BAR + PH + STRIP)
                x = X[nm]
                q = x[(x.variant == v) & (x.frame <= fn)]
                q = q[q.frame == q.frame.max()] if len(q) else q          # latest prediction window up to this camera frame
                pv = dict(zip(q.obj_id, q.pred_vol))
                sm = dict(zip(q.obj_id, q[['s%d' % j for j in range(8)]].max(1)))
                rr = q[q.obj_id == o]
                d.rectangle([0, y0, W, y0 + BAR], fill=col)
                d.text((10, y0 + 6), nm, font=f(15, True), fill=(255, 255, 255))
                d.text((10 + d.textlength(nm, font=f(15, True)) + 10, y0 + 9), sub, font=f(10), fill=(240, 240, 240))
                txt = 'clip Risk-IoU %.2f' % p[nm]
                d.text((W - 10 - d.textlength(txt, font=f(13, True)), y0 + 7), txt, font=f(13, True), fill=(255, 255, 255))
                im = base.copy().convert('RGBA')
                ov = Image.new('RGBA', im.size, (0, 0, 0, 0))
                od = ImageDraw.Draw(ov)
                for oid, ((x1, y1), (x2, y2)) in gtb.get(fn, {}).items():
                    bb = [x1, y1, x2, y2]
                    if pv.get(oid, 0) > 0:
                        od.rectangle(bb, fill=(228, 40, 40, int(70 + 110 * min(1, sm.get(oid, 0)))), outline=(228, 40, 40, 255), width=3)
                    else:
                        od.rectangle(bb, outline=(255, 255, 255, 140), width=1)
                    if oid == o:
                        dash = 6
                        for xx in np.arange(x1, x2, dash * 2):
                            od.line([xx, y1 - 3, min(xx + dash, x2), y1 - 3], fill=(40, 200, 90, 255), width=3)
                            od.line([xx, y2 + 3, min(xx + dash, x2), y2 + 3], fill=(40, 200, 90, 255), width=3)
                        for yy in np.arange(y1, y2, dash * 2):
                            od.line([x1 - 3, yy, x1 - 3, min(yy + dash, y2)], fill=(40, 200, 90, 255), width=3)
                            od.line([x2 + 3, yy, x2 + 3, min(yy + dash, y2)], fill=(40, 200, 90, 255), width=3)
                im = Image.alpha_composite(im, ov).convert('RGB').resize((W, PH), Image.BILINEAR)
                canvas.paste(im, (0, y0 + BAR))
                # badge: the risk object's Risk-IoU in the current prediction window
                if len(rr) and o in gtb.get(fn, {}):
                    ri = float(np.nan_to_num(rr.risk_iou.iloc[0]))
                    hit = rr.pred_vol.iloc[0] > 0
                    lab = 'risk object Risk-IoU %.2f' % ri if hit else 'risk object missed'
                    bc = (40, 160, 80) if hit and ri >= .5 else (200, 140, 20) if hit and ri >= .2 else (90, 90, 90)
                    tw = d.textlength(lab, font=f(12, True))
                    d.rectangle([W - tw - 18, y0 + BAR + PH - 24, W - 6, y0 + BAR + PH - 6], fill=bc)
                    d.text((W - tw - 12, y0 + BAR + PH - 23), lab, font=f(12, True), fill=(255, 255, 255))
                # strip: the risk object's Risk-IoU in every prediction window of the clip, current one outlined
                wr = x[(x.variant == v) & (x.obj_id == o)].sort_values('frame')
                ys = y0 + BAR + PH + 2
                if len(wr):
                    cw = W / len(wr)
                    for j, (wf, wv, wp) in enumerate(zip(wr.frame, wr.risk_iou, wr.pred_vol)):
                        t = float(wv) if wp > 0 and np.isfinite(wv) else 0.0
                        cc = tuple(int(a * (1 - t) + b * t) for a, b in zip((225, 225, 222), (40, 160, 80)))
                        d.rectangle([j * cw + 1, ys, (j + 1) * cw - 1, ys + STRIP - 4], fill=cc)
                        if len(q) and wf == q.frame.iloc[0]:
                            d.rectangle([j * cw, ys - 1, (j + 1) * cw, ys + STRIP - 3], outline=(20, 20, 20), width=2)
            yl = HEAD + 3 * (BAR + PH + STRIP) + 6
            d.rectangle([12, yl + 2, 26, yl + 14], fill=(228, 40, 40))
            d.text((32, yl), 'predicted risk tube', font=f(11), fill=(60, 60, 60))
            d.line([150, yl + 8, 172, yl + 8], fill=(40, 200, 90), width=3)
            d.text((178, yl), 'annotated risk object', font=f(11), fill=(60, 60, 60))
            d.rectangle([318, yl + 2, 332, yl + 14], fill=(40, 160, 80))
            d.text((338, yl), 'Risk-IoU per window', font=f(11), fill=(60, 60, 60))
            frames.append(canvas)
            durs.append(500 if k < len(fr) - 1 else 1500)
    # summary card
    c = json.load(open(os.path.join(OD, 'compare.json')))['summary']
    card = Image.new('RGB', frames[0].size, (250, 250, 248))
    d = ImageDraw.Draw(card)
    d.text((24, 30), 'All 28 held-out compositions', font=f(22, True), fill=(15, 15, 15))
    d.text((24, 62), 'compositions no model was trained on · mean over trained models', font=f(13), fill=(90, 90, 90))
    vals = [('Full-64', c['Full-64']['held_out']['mean'], '19,387 windows', MODELS[0][3]), ('Random32', c['Random32']['held_out']['mean'], '6,000 windows', MODELS[1][3]),
            ('Transfer-32', c['Transfer-32']['held_out']['mean'], '6,000 windows', MODELS[2][3])]
    top, bh, gap, x0, xmax = 120, 64, 40, 140, W - 80
    for i, (nm, val, wtxt, col) in enumerate(vals):
        y = top + i * (bh + gap)
        d.text((24, y + 12), nm, font=f(17, True), fill=(20, 20, 20))
        d.text((24, y + 38), wtxt, font=f(12), fill=(100, 100, 100))
        L = (xmax - x0) * val / .3
        d.rectangle([x0, y, x0 + L, y + bh], fill=col)
        d.text((x0 + L + 8, y + 22), '%.3f' % val, font=f(20, True), fill=(20, 20, 20))
    d.text((24, top + 3 * (bh + gap) + 4), 'Held-out macro Risk-IoU (higher is better)', font=f(13), fill=(90, 90, 90))
    up_r = (c['Transfer-32']['held_out']['mean'] / c['Random32']['held_out']['mean'] - 1) * 100
    up_f = (c['Transfer-32']['held_out']['mean'] / c['Full-64']['held_out']['mean'] - 1) * 100
    d.text((24, top + 3 * (bh + gap) + 40), 'Transfer-32: +%.0f%% vs Random32' % up_r, font=f(16, True), fill=(235, 104, 52))
    d.text((24, top + 3 * (bh + gap) + 62), 'with the same data budget,', font=f(14), fill=(235, 104, 52))
    d.text((24, top + 3 * (bh + gap) + 86), '+%.0f%% vs Full-64 with 31%% of its risk windows.' % up_f, font=f(14), fill=(235, 104, 52))
    for li, ln in enumerate(['Clips: median Random32 run, median Full-64 seed,', 'and the weaker of the two Transfer-32 runs.',
                             'All 28 held-out compositions have a moving risk object.', 'On static-object scenarios Transfer-32 is weaker,', 'because it trains on no static data.']):
        d.text((24, top + 3 * (bh + gap) + 124 + li * 17), ln, font=f(11), fill=(110, 110, 110))
    frames.append(card)
    durs.append(4500)
    out = os.path.join(OD, 'demo.gif')
    pal = [fr.convert('P', palette=Image.ADAPTIVE, colors=128) for fr in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=durs, loop=0, optimize=True)
    frames[len(frames) // 3].save(os.path.join(OD, 'demo_first.png'))
    card.save(os.path.join(OD, 'demo_card.png'))
    print(out, len(frames), '%.1f MB' % (os.path.getsize(out) / 1e6), 'duration %.1f s' % (sum(durs) / 1000))


if __name__ == '__main__':
    main()
