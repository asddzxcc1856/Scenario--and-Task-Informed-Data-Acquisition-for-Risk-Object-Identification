"""New-setting data roots (user 12-03): BP/BCP map split (out/split_bp/split.json), all 4 interaction types, whole variants as the unit.
Labels = existing mcr7 relabel (crtp_rb_mcr7 / crtp_rb_full_mcr7; identical where both exist).
  NS/POOL/train      4,314 train variants with labels (184 train variants have no derived data and are dropped)
  NS/TEST/test       test variants of collision+interactive+obstacle (risk);  NS/TESTNI/test  test non-interactive (false alarms)
  out/newsplit/pool.json   [{name,type,basic,variant,split,src,windows,skip}]"""
import json, os, collections
B = '/media/hcis-s25/data/wang/RiskBench'
O = B + '/Brake/iso34504_tags/composition/out/newsplit'
NS = B + '/newsplit'
man = json.load(open(B + '/Brake/iso34504_tags/composition/out/split_bp/split.json'))
src = {}
for root, spl in [('crtp_rb_mcr7', 'test'), ('crtp_rb_full_mcr7', 'train'), ('crtp_rb_full_mcr7', 'val')]:
    for d in os.listdir('%s/%s/%s' % (B, root, spl)):
        src.setdefault(d, '%s/%s/%s/%s' % (B, root, spl, d))
rows = []
for k, v in man.items():
    t, b, var = k.split('/'); d = b + '_' + var
    if d not in src:
        continue
    rows.append(dict(name=d, type=t, basic=b, variant=var, split=v['split'], src=src[d], windows=len(os.listdir(src[d] + '/rgb_front')) - 2, skip=v['skip'], map=v['map']))
json.dump(rows, open(O + '/pool.json', 'w'))
def link(root, rs):
    os.makedirs(root, exist_ok=True)
    for r in rs:
        p = os.path.join(root, r['name'])
        if not os.path.lexists(p):
            os.symlink(r['src'], p)
tr = [r for r in rows if r['split'] == 'train']
link(NS + '/POOL/train', tr)
link(NS + '/TEST/test', [r for r in rows if r['split'] == 'test' and r['type'] != 'non-interactive'])
link(NS + '/TESTNI/test', [r for r in rows if r['split'] == 'test' and r['type'] == 'non-interactive'])
c = collections.Counter((r['split'], r['type']) for r in rows)
print(len(rows), 'variants with data'); print(dict(c)); print('train windows', sum(r['windows'] for r in tr))

# development split (user 12-03: tune/iterate on val, keep test frozen for the final table)
link(NS + '/VAL/val', [r for r in rows if r['split'] == 'val' and r['type'] != 'non-interactive'])
link(NS + '/VALNI/val', [r for r in rows if r['split'] == 'val' and r['type'] == 'non-interactive'])
print('val risk', len(os.listdir(NS + '/VAL/val')), 'val non-interactive', len(os.listdir(NS + '/VALNI/val')))
