"""Ground-truth annotation demos (animated GIF, plays in every browser; no ffmpeg on this machine).
Draws, per frame of a TEST-map scenario: all object boxes (grey), the ground-truth risk objects (red) and their 8-step ground-truth risk tube (bar, 2.0 s).
NOT model output.  When a trained model is available, add its predicted tube next to the ground truth (see TODO in build_page.py)."""
import os, sys, json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT = '/media/hcis-s25/data/wang/RiskBench/newsplit/TEST/test'
POOL = {r['name']: r for r in json.load(open('/media/hcis-s25/data/wang/RiskBench/Brake/iso34504_tags/composition/out/newsplit/pool.json'))}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets')


def frames(name):
    d = os.path.join(ROOT, name)
    imgs = sorted(os.listdir(d + '/rgb_front'))
    out = []
    for f in imgs:
        k = f[:-4]
        im = Image.open(os.path.join(d, 'rgb_front', f)).convert('RGB')
        try:
            lab = np.load(os.path.join(d, 'risk_interval_H8_new', k + '.npy'), allow_pickle=True).item()
        except Exception:
            lab = {}
        bbs = np.load(os.path.join(d, '2d_bbs_front', k + '.npy'), allow_pickle=True)
        bbs = bbs.item() if bbs.shape == () else {}
        dr = ImageDraw.Draw(im)
        for cat in ('vehicles', 'pedestrians', 'obstacles'):
            for oid, ((x1, y1), (x2, y2)) in bbs.get(cat, []):
                risk = oid in lab or str(oid) in lab
                dr.rectangle([x1, y1, x2, y2], outline=(230, 30, 30) if risk else (200, 200, 200), width=3 if risk else 1)
                if risk:
                    v = lab.get(oid, lab.get(str(oid)))
                    for j, b in enumerate(np.asarray(v).reshape(-1)[:8]):
                        dr.rectangle([x1 + j * 6, max(0, y1 - 10), x1 + j * 6 + 5, max(0, y1 - 4)], fill=(230, 30, 30) if b else (90, 90, 90))
        out.append(im)
    return out


def main(names):
    for n in names:
        fr = frames(n)
        fr[0].save(os.path.join(OUT, 'demo_%s.gif' % n), save_all=True, append_images=fr[1:], duration=350, loop=0, optimize=True)
        print(n, len(fr), 'frames', os.path.getsize(os.path.join(OUT, 'demo_%s.gif' % n)) // 1024, 'KB')


if __name__ == '__main__':
    if len(sys.argv) > 1:
        main(sys.argv[1:])
    else:
        pick = {}
        for r in POOL.values():
            if r['split'] == 'test' and r['type'] != 'non-interactive' and 20 <= r['windows'] <= 40 and os.path.isdir(os.path.join(ROOT, r['name'])):
                pick.setdefault(r['type'], []).append(r['name'])
        main([sorted(v)[len(v) // 2] for k, v in sorted(pick.items())])
