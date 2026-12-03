"""Precompute the 32x32 uint8 frame cache for all 4,314 pool-train scenarios (cache_vaal32/<scenario>_32.npy)."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vaal_official as V
P = '/media/hcis-s25/data/wang/RiskBench/Brake/iso34504_tags/composition/out/newsplit/pool.json'
rows = [r for r in json.load(open(P)) if r['split'] == 'train']
dirs = ['/media/hcis-s25/data/wang/RiskBench/newsplit/POOL/train/' + r['name'] for r in rows]
t = time.time(); fr = V.cache_frames(dirs, workers=8)
print(len(dirs), 'scenarios', sum(len(f) for f in fr), 'frames', '%.0fs' % (time.time() - t))
