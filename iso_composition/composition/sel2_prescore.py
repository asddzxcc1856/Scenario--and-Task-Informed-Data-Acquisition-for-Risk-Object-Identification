"""Pre-compute every round-t selection (score with the arm's round t-1 model + sel2_split) ahead of training, so the selections can be
inspected on /iso/selr before the runs train (user 11-28 "the point is to see how it selects").  Inference only; sel2_run skips the
arms whose split already exists.     python sel2_prescore.py <t> <gpu> [seeds, e.g. 21 = seed 2 then 1]"""
import os
import subprocess
import sys

import sel2_run as S

t, g = int(sys.argv[1]), int(sys.argv[2])
arms = [a for kind, a in S.jobs(t) if kind == 'sel']
if len(sys.argv) > 3:
    arms = [a for sd in sys.argv[3] for a in arms if a.endswith('_s' + sd)]
arms.sort(key=lambda a: a.split('_')[1] == 'isoK')            # every base before any isoK (stable: seed order kept)
for a in arms:
    sp = os.path.join(S.O, 'split_R%d_%s.json' % (t, a))
    if os.path.exists(sp) or not os.path.exists(S.ckpt(S.run_name(t - 1, a))):
        continue
    S.score(S.run_name(t - 1, a), g)
    with open(os.path.join(S.O, 'logs', 'select_R%d_%s.log' % (t, a)), 'w') as fh:
        subprocess.check_call([S.SR.CPY, 'sel2_split.py', str(t), a], cwd=S.SS.HERE, stdout=fh, stderr=subprocess.STDOUT)
    S.R.log('preselected', S.run_name(t, a))
