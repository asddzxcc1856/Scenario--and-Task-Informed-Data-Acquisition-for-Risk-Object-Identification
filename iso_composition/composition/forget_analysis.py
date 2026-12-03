"""Does failure-/visual-guided round 2 weaken compositions the model already did well on, and more than plain (equal) SCC?   (user 11-29)
Per method (5), seed 0.  Start model = R1 +SCC.  Arms: equal SCC (SEL2NE), failure (SEL2N iso), visual (SEL2NV).  Test compositions only (50; 28 held-out / 22 seen).
'Previously successful' = test compositions with R1 +SCC Risk-IoU in the top third of that method's 50 (also reported: above median).
Outputs out/forget/forget.json (+ printed tables); also the link between a composition's quota change (vs equal) and its Risk-IoU change (seen compositions only)."""
import json, os
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); O = H + '/out/'; os.makedirs(O + 'forget', exist_ok=True)
m = json.load(open(O + 'sel/metrics.json')); m.update(json.load(open(O + 'sel2/metrics.json')))
HO = set(json.load(open(O + 'sel/status.json'))['held_out'])
M = ['RAND', 'UNC', 'LOSS', 'GRAD', 'KCG']
K = {'R1': 'SEL_%s_iso_s0', 'eq': 'SEL2NE_%s_iso_s0', 'fail': 'SEL2N_%s_iso_s0', 'vis': 'SEL2NV_%s_iso_s0'}
rng = np.random.default_rng(0)
rows = []
for me in M:
    pc = {k: pd.Series(m[v % me]['per_comp']) for k, v in K.items()}
    idx = pc['R1'].index
    for c in idx:
        rows.append(dict(method=me, comp=c, ho=c in HO, r1=pc['R1'][c], eq=pc['eq'][c], fail=pc['fail'][c], vis=pc['vis'][c]))
D = pd.DataFrame(rows)
for a in ('eq', 'fail', 'vis'): D['d_' + a] = D[a] - D.r1
D['top'] = D.groupby('method').r1.transform(lambda s: s >= s.quantile(2 / 3)); D['upper'] = D.groupby('method').r1.transform(lambda s: s >= s.median())
def boot(x):
    b = [rng.choice(x, len(x)).mean() for _ in range(2000)]; return '[%+.3f, %+.3f]' % (np.percentile(b, 2.5), np.percentile(b, 97.5))
out = {}
def block(name, q):
    r = {'n': int(len(q))}
    for a in ('eq', 'fail', 'vis'):
        d = q['d_' + a].values; r[a] = dict(mean=float(d.mean()), worse_share=float((d < -0.02).mean()), worse_mean=float(d[d < -0.02].mean()) if (d < -0.02).any() else 0.0, drop_sum=float(np.minimum(d, 0).mean()))
    for a in ('fail', 'vis'):
        d = (q[a] - q['eq']).values; r[a + '_minus_eq'] = dict(mean=float(d.mean()), ci=boot(d))
    out[name] = r
    print('\n== %s (n=%d compositions x methods)' % (name, len(q)))
    print('arm      mean change   share worsened(<-0.02)   mean size of those   avg of negative parts')
    for a, lab in (('eq', 'equal SCC'), ('fail', 'failure'), ('vis', 'visual')):
        x = r[a]; print('%-10s %+.3f        %3.0f%%                    %+.3f               %+.3f' % (lab, x['mean'], 100 * x['worse_share'], x['worse_mean'], x['drop_sum']))
    for a in ('fail', 'vis'): print('%s - equal: %+.3f  95%% CI %s' % (a, r[a + '_minus_eq']['mean'], r[a + '_minus_eq']['ci']))
block('top third of R1 +SCC (previously successful), all 50', D[D.top])
block('top third, held-out only', D[D.top & D.ho]); block('top third, seen only', D[D.top & ~D.ho])
block('above median', D[D.upper]); block('bottom third (previously weak)', D[D.r1 <= D.groupby('method').r1.transform(lambda s: s.quantile(1 / 3))]); block('all 50', D)
# per method for the top third
print('\n-- per method, top third: mean change equal / failure / visual  and share worsened')
for me in M:
    q = D[(D.method == me) & D.top]; print(me, len(q), '  '.join('%s %+.3f (%d%%)' % (a, q['d_' + a].mean(), 100 * (q['d_' + a] < -.02).mean()) for a in ('eq', 'fail', 'vis')))
# quota change vs performance change, seen compositions in the pool
s0 = json.load(open(O + 'sel/split_s0.json'))['arms']
R = []
for me in M:
    eq = json.load(open(O + 'sel2/split_R2NE_%s_iso_s0.json' % me))['alloc']
    for a, f in (('fail', 'sel2/split_R2N_%s_iso_s0.json'), ('vis', 'sel2/split_R2NV_%s_iso_s0.json')):
        al = json.load(open(O + f % me))['alloc']
        for c in set(al) | set(eq):
            q = D[(D.method == me) & (D.comp == c)]
            if len(q): R.append(dict(method=me, arm=a, comp=c, dalloc=al.get(c, 0) - eq.get(c, 0), dperf=float(q[a].iloc[0] - q['eq'].iloc[0])))
R = pd.DataFrame(R)
print('\n-- test compositions that are in the pool: change vs equal SCC against quota change vs equal SCC')
from scipy.stats import spearmanr
for a in ('fail', 'vis'):
    q = R[R.arm == a]; dn = q[q.dalloc < -3]; up = q[q.dalloc > 3]
    print(a, 'n', len(q), 'rho(dquota, dperf) %.2f' % spearmanr(q.dalloc, q.dperf)[0], '| quota cut >3 windows: n %d mean dperf %+.3f | quota raised >3: n %d mean dperf %+.3f' % (len(dn), dn.dperf.mean(), len(up), up.dperf.mean()))
    out['quota_' + a] = dict(n=int(len(q)), rho=float(spearmanr(q.dalloc, q.dperf)[0]), cut_n=int(len(dn)), cut_mean=float(dn.dperf.mean()), up_n=int(len(up)), up_mean=float(up.dperf.mean()))
json.dump(out, open(O + 'forget/forget.json', 'w'), indent=1); D.to_csv(O + 'forget/per_comp.csv', index=False)
