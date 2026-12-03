"""driver: run vea.py for every expected model as soon as its checkpoint exists (priority order), polling; GPU 1.   python vea_all.py"""
import os, subprocess, time
VJ = '/media/hcis-s25/data/wang/RiskBench/Brake/vjepa_risk'
OUT = '/media/hcis-s25/data/wang/RiskBench/Brake/iso34504_tags/composition/out/vea/'
M = ['RAND', 'UNC', 'LOSS', 'GRAD', 'KCG', 'HERD']
order = (['SEL_%s_iso_s0' % m for m in M] + ['SEL_%s_base_s0' % m for m in M] + ['SEL2N_%s_iso_s0' % m for m in M] + ['SEL2NV_%s_iso_s0' % m for m in M] +
         ['VJ_FULL'] + ['SEL_%s_isoK_s0' % m for m in M] + ['SEL2N_%s_base_s0' % m for m in M] + ['SEL2N_%s_isoK_s0' % m for m in M])
env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='1', PYTHONUNBUFFERED='1', VEA_K='10')
while True:
    todo = [r for r in order if not os.path.exists(OUT + r + '.parquet')]
    if not todo:
        break
    ready = [r for r in todo if os.path.exists('%s/runs/%s/step7500.pt' % (VJ, r))]
    if not ready:
        time.sleep(120); continue
    with open(OUT + 'vea.log', 'a') as fh:
        subprocess.call(['/home/hcis-s25/miniconda3/envs/vjepa/bin/python', '/media/hcis-s25/data/wang/RiskBench/Brake/iso34504_tags/composition/vea.py', ready[0]], cwd=VJ, env=env, stdout=fh, stderr=subprocess.STDOUT)
open(OUT + 'ALL.DONE', 'w').close()
