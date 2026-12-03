"""Visual-feature ablation of round 2 (user 11-29): SEL2NVA<tag>_<M>_iso_s0, tag in dGeo (drop geometry) | dMot (drop motion) | dApp (drop appearance+visibility) | noInt (no interactions).
chain per (tag, method): selv2_weights_abl.py (refit ridge without the dropped features) -> sel2a_split.py 2 <arm> nol0 -> manifest -> s15 upload + launch (k = 2)."""
import json, os, subprocess, sys, time
sys.argv = sys.argv[:1]
H = '/media/hcis-s25/data/wang/RiskBench/Brake/iso34504_tags/composition'
CPY = '/home/hcis-s25/miniconda3/envs/CRTP/bin/python'
S15, W = 'hcis-s15@140.113.240.54', '/media/hcis-s15/ssd24/wang_carla10/fulltrain'
TAGS = ['dGeo', 'dMot', 'dApp', 'noInt']; ARMS = ['%s_iso_s0' % m for m in ('RAND', 'UNC', 'LOSS', 'GRAD', 'KCG')]
for t in TAGS:
    for a in ARMS:
        f = H + '/out/sel2/split_R2NVA%s_%s.json' % (t, a)
        if os.path.exists(f): continue
        env = dict(os.environ, ABL=t)
        for cmd, lg in (([CPY, 'selv2_weights_abl.py', a], 'weights_abl_%s_%s.log'), ([CPY, 'sel2a_split.py', '2', a, 'nol0'], 'split_R2NVA_%s_%s.log')):
            with open(H + '/out/selv/logs/' + lg % (t, a), 'w') as fh:
                subprocess.check_call(cmd, cwd=H, stdout=fh, stderr=subprocess.STDOUT, env=env)
        print('prepared', t, a, flush=True)
import cc_run as C
runs = []
for t in TAGS:
    for a in ARMS:
        d = json.load(open(H + '/out/sel2/split_R2NVA%s_%s.json' % (t, a))); assert d['risk_windows'] == 1600 and d['nol0']
        runs.append(dict(name='SEL2NVA%s_%s' % (t, a), clips=d['clips'], init=W + '/init/SEL_%s.pt' % a))
man = H + '/out/selv/manifest_r2a.json'
json.dump(dict(runs=runs, ni_order=C.SP['ni_order'], ni_windows=C.SP['ni_windows']), open(man, 'w'))
subprocess.check_call(['ssh', S15, 'mkdir -p %s/sel2a && cd %s/sel2e && sed -e "s#sel2e/manifest.json#sel2a/manifest.json#" s15_sel2e.py > ../sel2a/s15_sel2a.py' % (W, W)], timeout=60)
subprocess.check_call(['scp', '-q', man, '%s:%s/sel2a/manifest.json' % (S15, W)])
subprocess.check_call(['ssh', S15, 'cd %s/sel2a && setsid nohup python3 s15_sel2a.py 2 > ../logs/sel2a_sched.log 2>&1 < /dev/null & echo $! > %s/logs/sel2a_sched.pid' % (W, W)], timeout=60)
print('launched on s15', len(runs), flush=True)
