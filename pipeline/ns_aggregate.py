"""Mean / sample standard deviation (ddof=1) of Risk-IoU over seeds, per method and stage; writes out/newsplit/agg.json, ../risk-scenario-selection/docs/data/results.json
and a bar chart (mean with std error bars, dots = individual seeds) docs/assets/bars_<split>.png.   python ns_aggregate.py"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ns_names as NM
try:
    import ns_metrics as M          # needs pandas (vjepa env); the plot step runs in any python with matplotlib
except ImportError:
    M = None
HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(HERE, '..', '..', '..', 'risk-scenario-selection', 'docs')
METH = [('random', 'Random'), ('coreset', 'Core-Set'), ('sift', 'ActiveFT'), ('kecor', 'KECOR'), ('vaal', 'VAAL'), ('sead', 'SEAD'), ('sead_mean', 'SEAD-mean'), ('sccrand', 'SCC-Random'), ('ours', 'Ours'),
        ('evalguided', 'Eval-Guided'), ('coreset_scc', 'Core-Set-SCC'), ('sift_scc', 'ActiveFT-SCC'), ('kecor_scc', 'KECOR-SCC'), ('vaal_scc', 'VAAL-SCC'), ('sead_scc', 'SEAD-SCC'), ('sead_mean_scc', 'SEAD-mean-SCC')]
SEEDS = [int(x) for x in os.environ.get('NS_SEEDS', '0,1,2').split(',')]


CACHE = {}


def full(run, split):
    k = (run, split)
    if k not in CACHE:
        try:
            CACHE[k] = M.metrics(run, '_val' if split == 'val' else '')
        except Exception:
            CACHE[k] = None
    return CACHE[k]


def get(run, split):
    m = full(run, split)
    return None if m is None else m['riou']


TYPES = ['collision', 'interactive', 'obstacle', 'non-interactive']
MET = ['coverage', 'tv', 'tc', 'ba', 'riou']


def stat(v):
    v = [x for x in v if x is not None]
    if not v:
        return dict(n=0, mean=None, std=None, values=[])
    return dict(n=len(v), mean=float(np.mean(v)), std=float(np.std(v, ddof=1)) if len(v) > 1 else None, values=v)


def main():
    out = dict(seeds=SEEDS, stage1={}, stage2={})
    base = lambda s: 'ns_rand10_s0' if s == 0 else NM.run_id('random', 10, s)
    for sp in ('test', 'val'):
        out['stage1'][sp] = stat([get(base(s), sp) for s in SEEDS])
        for m, name in METH:
            for p in (20, 30):
                out['stage2'].setdefault(name, {}).setdefault(sp, {})[str(p)] = stat([get(NM.run_id(m, p, s), sp) for s in SEEDS])
    out['types'] = {}                                  # types[split][scenario type][method][p][metric] -> {n, mean, std, values}
    for sp in ('test', 'val'):
        for ty in TYPES:
            for m, name in METH:
                for p in (20, 30):
                    runs = [full(NM.run_id(m, p, s), sp) for s in SEEDS]
                    for met in (['tv'] if ty == 'non-interactive' else MET):
                        out['types'].setdefault(sp, {}).setdefault(ty, {}).setdefault(name, {}).setdefault(str(p), {})[met] = stat([r['types'][ty][met] for r in runs if r and ty in r.get('types', {})])
    out['full'] = {sp: {r: get(r, sp) for r in ('ns_full', 'cv_full_u22500')} for sp in ('test', 'val')}   # 100% references: 7,500 updates (0.75 epoch) and 22,500 updates (= the cumulative updates of the 30% runs)
    out['stage1_scc'] = {sp: stat([get(NM.run_id('ours', 10, s), sp) for s in SEEDS]) for sp in ('test', 'val')}
    out['stage1_scc_types'] = {sp: {ty: {met: stat([r['types'][ty][met] for r in [full(NM.run_id('ours', 10, s), sp) for s in SEEDS] if r and ty in r.get('types', {})]) for met in (['tv'] if ty == 'non-interactive' else MET)} for ty in TYPES} for sp in ('test', 'val')}
    out['stage1_types'] = {sp: {ty: {met: stat([r['types'][ty][met] for r in [full('ns_rand10_s0' if s == 0 else NM.run_id('random', 10, s), sp) for s in SEEDS] if r and ty in r.get('types', {})]) for met in (['tv'] if ty == 'non-interactive' else MET)} for ty in TYPES} for sp in ('test', 'val')}
    json.dump(out, open(os.path.join(HERE, 'out', 'newsplit', 'agg.json'), 'w'), indent=1)
    docs = os.path.join(DOCS, 'data', 'results.json')
    R = json.load(open(docs))
    LV = {'Random': 'Original', 'Core-Set': 'Official', 'ActiveFT': 'Official', 'KECOR': 'Official (selector)', 'VAAL': 'Faithful adaptation', 'SEAD': 'Reconstruction',
          'SEAD-mean': 'Reconstruction (length-normalised variant)', 'SCC-Random': 'Ours (ablation: SCC round 1, random Stage 2)', 'Ours': 'Ours (SCC round 1 + evaluation-guided Stage 2)',
          'Eval-Guided': 'Ours (ablation: random round 1 + evaluation-guided Stage 2)', 'Core-Set-SCC': 'Official, from SCC round-1 model', 'ActiveFT-SCC': 'Official, from SCC round-1 model',
          'KECOR-SCC': 'Official (selector), from SCC round-1 model', 'VAAL-SCC': 'Faithful adaptation, from SCC round-1 model', 'SEAD-SCC': 'Reconstruction, from SCC round-1 model',
          'SEAD-mean-SCC': 'Reconstruction, from SCC round-1 model'}
    R['stage2'] = [dict(method=n, level=LV[n]) for _, n in METH]
    R['rows'] = [r for r in R.get('rows', []) if r['method'].startswith('Full')]
    R.update(updated=time.strftime('%Y-%m-%d'), seeds=SEEDS, agg=out)
    json.dump(R, open(docs, 'w'), indent=1)
    return out


def curves(out):
    """Risk-IoU versus data budget (10 / 20 / 30 %) against the 100% references; one panel per (split, round-1 model)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(DOCS, 'assets'), exist_ok=True)
    fam = {'Random round 1': ['Random', 'Core-Set', 'ActiveFT', 'KECOR', 'VAAL', 'SEAD', 'SEAD-mean', 'Eval-Guided'],
           'SCC round 1': ['SCC-Random', 'Core-Set-SCC', 'ActiveFT-SCC', 'KECOR-SCC', 'VAAL-SCC', 'SEAD-SCC', 'SEAD-mean-SCC', 'Ours']}
    col = ['#6b7280', '#2b6cb0', '#2f855a', '#b7791f', '#805ad5', '#c05621', '#0f766e', '#b3261e']
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.6), dpi=150, sharey='row')
    for r, sp in enumerate(('test', 'val')):
        for c, (fn, names) in enumerate(fam.items()):
            ax = axs[r][c]
            st1 = out['stage1'][sp] if c == 0 else out['stage1_scc'][sp]
            for i, n in enumerate(names):
                pts = [(10, st1)] + [(int(p), out['stage2'][n][sp][p]) for p in ('20', '30')]
                pts = [(x, s) for x, s in pts if s['n']]
                if not pts:
                    continue
                x = [p[0] for p in pts]; m = [p[1]['mean'] for p in pts]; e = [p[1]['std'] or 0 for p in pts]
                ours = n in ('Ours', 'Eval-Guided')
                ax.errorbar(x, m, yerr=e, color=col[i], lw=2.6 if n == 'Ours' else 1.6, ls='-' if n != 'Eval-Guided' else '--', marker='o', ms=4, capsize=2.5, label=n, zorder=5 if ours else 3)
            for lab, key, ls in (('100% data, 22,500 updates', 'cv_full_u22500', '-.'), ('100% data, 7,500 updates', 'ns_full', ':')):
                v = out['full'][sp].get(key)
                if v is not None:
                    ax.axhline(v, color='k', ls=ls, lw=1.2, label=lab)
            ax.set_xticks([10, 20, 30]); ax.set_xticklabels(['10%', '20%', '30%'])
            ax.set_title('%s, %s' % ('Test' if sp == 'test' else 'Validation', fn), fontsize=10)
            ax.set_ylabel('Risk-IoU' if c == 0 else '')
            if r == 1:
                ax.set_xlabel('data budget (cumulative share of the training frames)', fontsize=8)
                ax.legend(fontsize=7, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.2), frameon=False)
            if not any(len(l.get_xdata()) for l in ax.lines if l.get_marker() == 'o'):
                ax.text(0.5, 0.5, 'no finished runs yet', transform=ax.transAxes, ha='center', color='#6b7280')
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Risk-IoU at 10%, 20% and 30% of the training frames versus training on 100% (mean and std over seeds)', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(DOCS, 'assets', 'budget_curves.png'))
    plt.close(fig)


def plots(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(DOCS, 'assets'), exist_ok=True)
    fams = [('Random round 1', ['Random', 'Core-Set', 'ActiveFT', 'KECOR', 'VAAL', 'SEAD', 'SEAD-mean', 'Eval-Guided']),
            ('SCC round 1', ['SCC-Random', 'Core-Set-SCC', 'ActiveFT-SCC', 'KECOR-SCC', 'VAAL-SCC', 'SEAD-SCC', 'SEAD-mean-SCC', 'Ours'])]
    for sp in ('test', 'val'):
        have = lambda n: any(out['stage2'][n][sp][p]['n'] for p in ('20', '30'))
        fams_h = [(fn, [n for n in ns if have(n)]) for fn, ns in fams]
        fams_h = [(fn, ns) for fn, ns in fams_h if ns]
        npos = sum(len(ns) for _, ns in fams_h) + max(0, len(fams_h) - 1) * 0.8
        fig, ax = plt.subplots(figsize=(max(8, 1.05 * npos + 2.2), 5.2), dpi=150)
        w = 0.38
        cols = {'20': '#6f9bd1', '30': '#1f4e8c'}
        x0, ticks, labels, allv = 0.0, [], [], []
        for fi, (fn, ns) in enumerate(fams_h):
            for j, p in enumerate(('20', '30')):
                st = [out['stage2'][n][sp][p] for n in ns]
                x = x0 + np.arange(len(ns)) + (j - 0.5) * w
                mean = [t['mean'] if t['mean'] is not None else 0 for t in st]
                err = [t['std'] or 0 for t in st]
                ax.bar(x, mean, w, yerr=err, capsize=3, color=cols[p], label='%s%% of frames' % p if fi == 0 else None)
                for xi, t in zip(x, st):
                    ax.scatter([xi] * len(t['values']), t['values'], s=9, color='k', zorder=3, alpha=.6)
                    allv += t['values']
            ticks += list(x0 + np.arange(len(ns))); labels += ns
            ax.text(x0 + (len(ns) - 1) / 2, 1.02, fn, transform=ax.get_xaxis_transform(), ha='center', fontsize=9, color='#52514e')
            x0 += len(ns) + 0.8
            if fi < len(fams_h) - 1:
                ax.axvline(x0 - 0.9, color='#c9c8c2', lw=1)
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, rotation=35, ha='right', fontsize=9)
        for k in ('Stage 1 random', 'Stage 1 SCC'):
            pass
        s1 = out['stage1'][sp]
        if s1['mean'] is not None:
            ax.axhline(s1['mean'], color='#b3261e', ls='--', lw=1, label='Stage 1, random 10%% (mean, n=%d)' % s1['n'])
        s2 = out.get('stage1_scc', {}).get(sp)
        if s2 and s2['mean'] is not None:
            ax.axhline(s2['mean'], color='#7a2a8a', ls=':', lw=1.2, label='Stage 1, SCC 10%% (mean, n=%d)' % s2['n'])
        lo = min(allv + [s1['mean'] or 1]) - 0.03
        ax.set_ylim(max(0, lo), None)
        ax.set_ylabel('Risk-IoU (%s)' % sp)
        ax.set_title('Stage 2, %s: mean and standard deviation over seeds (dots = seeds)' % sp, fontsize=10, pad=22)
        ax.legend(fontsize=8, loc='upper right', ncol=2, frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(DOCS, 'assets', 'bars_%s.png' % sp))
        plt.close(fig)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'plot':
        _a = json.load(open(os.path.join(HERE, 'out', 'newsplit', 'agg.json')))
        plots(_a)
        curves(_a)
    else:
        print(json.dumps(main()['stage1']))
