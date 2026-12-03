"""Official RiskBench BP/BCP split by map id (config.py read_data):
test = maps 10, A6, B3 ; val = map 5 ; train = every other map.
BP/BCP also drop variants in datasets/skip_scenario.json (no usable tracking box) and use only
interactive / non-interactive / obstacle (data_types[:3]); we keep collision with a flag.
Writes out/split_bp/split.json: {type/basic/variant: {split, map, skip}} + counts.csv-like summary."""
import os, json, collections
R='/media/hcis-s25/data/wang/RiskBench/RiskBench_Dataset'
SK='/media/hcis-s25/data/wang/RiskBench/risk_identification/Baselines/behavior-based/BP/datasets/skip_scenario.json'
O=os.path.join(os.path.dirname(__file__),'out/split_bp'); os.makedirs(O,exist_ok=True)
skip={tuple(x) for x in json.load(open(SK))}
man={}; cnt=collections.Counter()
for t in ['collision','interactive','non-interactive','obstacle']:
    for b in sorted(os.listdir(f'{R}/{t}')):
        m=b.split('_')[0]
        s='test' if m in ('10','A6','B3') else 'val' if m=='5' else 'train'
        for v in sorted(os.listdir(f'{R}/{t}/{b}/variant_scenario')):
            sk=(t,b,v) in skip
            man[f'{t}/{b}/{v}']=dict(split=s,map=m,skip=sk)
            cnt[(t,s,'all')]+=1; cnt[(t,s,'kept')]+=0 if sk else 1
json.dump(man,open(O+'/split.json','w'))
rows={f'{t}|{s}':dict(all=cnt[(t,s,'all')],kept=cnt[(t,s,'kept')]) for t in ['collision','interactive','non-interactive','obstacle'] for s in ['train','val','test']}
json.dump(rows,open(O+'/counts.json','w'),indent=1)
for t in ['interactive','non-interactive','obstacle','collision']:
    print(t,{s:(rows[f'{t}|{s}']['all'],rows[f'{t}|{s}']['kept']) for s in ['train','val','test']})
tot={s:[sum(rows[f'{t}|{s}'][k] for t in ['interactive','non-interactive','obstacle']) for k in ['all','kept']] for s in ['train','val','test']}
print('BP types only (all,kept):',tot)
