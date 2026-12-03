"""Round 2 + visual weights (user 11-29), starting from the plain iso round-1 models, seed 0, no L0 (SEL2NV_<M>_iso_s0).
waits for out/selv/dump_r1_iso.DONE -> selv2_weights.py -> sel2v_split.py 2 <arm> nol0 -> manifest -> s15 (upload + launch k=2)."""
import json, os, subprocess, sys, time
sys.argv = sys.argv[:1]
H = '/media/hcis-s25/data/wang/RiskBench/Brake/iso34504_tags/composition'
CPY = '/home/hcis-s25/miniconda3/envs/CRTP/bin/python'
S15, W = 'hcis-s15@140.113.240.54', '/media/hcis-s15/ssd24/wang_carla10/fulltrain'
arms = ['%s_iso_s0' % m for m in ('RAND', 'UNC', 'LOSS', 'GRAD', 'KCG', 'HERD')]
while not os.path.exists(H + '/out/selv/dump_r1_iso.DONE'):
    time.sleep(30)
for a in arms:
    for cmd, lg in (([CPY, 'selv2_weights.py', a], 'weights_R1_%s.log'), ([CPY, 'sel2v_split.py', '2', a, 'nol0'], 'split_R2NV_%s.log')):
        with open(H + '/out/selv/logs/' + lg % a, 'w') as fh:
            subprocess.check_call(cmd, cwd=H, stdout=fh, stderr=subprocess.STDOUT)
import cc_run as C
runs = []
for a in arms:
    d = json.load(open(H + '/out/sel2/split_R2NV_%s.json' % a))
    assert d['risk_windows'] == 1600 and d['nol0']
    runs.append(dict(name='SEL2NV_' + a, clips=d['clips'], init=W + '/init/SEL_%s.pt' % a))
man = '/media/hcis-s25/data/wang/RiskBench/Brake/iso34504_tags/composition/out/selv/manifest_r2v.json'
json.dump(dict(runs=runs, ni_order=C.SP['ni_order'], ni_windows=C.SP['ni_windows']), open(man, 'w'))
subprocess.check_call(['scp', '-q', man, '%s:%s/sel2v/manifest.json' % (S15, W)])
subprocess.check_call(['ssh', S15, 'cd %s/sel2v && setsid nohup python3 s15_sel2v.py 2 > ../logs/sel2v_sched.log 2>&1 < /dev/null & echo $! > %s/logs/sel2v_sched.pid' % (W, W)], timeout=60)
print('launched on s15', len(runs))
