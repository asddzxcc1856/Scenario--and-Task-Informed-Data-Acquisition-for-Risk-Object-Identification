"""Random stage-1 sets (and the nested Random 20% / 30% sets) for seeds > 0, same rule as seed 0: random permutation of the 4,314 training scenarios,
longest prefix with total frames <= B_p, nested (10% < 20% < 30%).   python ns_seedsets.py 1 2"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ns_budget as BU
for sd in map(int, sys.argv[1:]):
    rng = np.random.RandomState(sd)
    perm = [BU.TRAIN[i] for i in rng.permutation(len(BU.TRAIN))]
    cur = []
    for p in (10, 20, 30):
        cur = BU.prefix_leq(perm, BU.BUDGET_F[p], start=cur)
        f = os.path.join(BU.O, 'sel', 'random_s%d_%d.json' % (sd, p))
        if not os.path.exists(f):
            json.dump(sorted(cur), open(f, 'w'))
        print(sd, p, len(cur), BU.frames(cur), BU.BUDGET_F[p])
