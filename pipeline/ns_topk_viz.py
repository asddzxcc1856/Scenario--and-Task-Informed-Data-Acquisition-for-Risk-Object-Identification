"""Who does each selection strategy pick?  (user 12-04)  Figures for the project page from the selected scenario sets (out/newsplit/sel/<method>_s<seed>_<p>.json).
  topk_types.png    share of the frames ADDED in round 1 (10->20%) and round 2 (20->30%) by scenario type, per strategy, against the training pool
  topk_objects.png  heatmap: share of the added frames by risk-object type (D1 of the Scenario Condition Composition), per strategy, against the pool
  topk_length.png   mean scenario length (frames) of the added scenarios and the number of scenarios, per strategy
  topk_table.json   per strategy: the compositions that received most added frames (for the page table)
Colours: the reference palette of the dataviz skill (categorical slots 1-4 validated, blue sequential ramp).   python3 ns_topk_viz.py [seed]"""
import json, os, sys, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(HERE, 'out', 'newsplit')
DOCS = os.path.join(HERE, '..', '..', '..', 'risk-scenario-selection', 'docs')
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
POOL = {r['name']: r for r in json.load(open(O + '/pool.json'))}
TRAIN = sorted(n for n, r in POOL.items() if r['split'] == 'train')
COMP = json.load(open(O + '/comp.json'))
FR = {n: POOL[n]['windows'] + 2 for n in POOL}
FAM = [('Random', 'random'), ('Core-Set', 'coreset'), ('ActiveFT', 'sift'), ('KECOR', 'kecor'), ('VAAL', 'vaal'), ('SEAD', 'sead'), ('SEAD-mean', 'sead_mean'), ('Eval-Guided', 'evalguided'),
       ('SCC-Random', 'sccrand'), ('Core-Set-SCC', 'coreset_scc'), ('ActiveFT-SCC', 'sift_scc'), ('KECOR-SCC', 'kecor_scc'), ('VAAL-SCC', 'vaal_scc'), ('SEAD-SCC', 'sead_scc'),
       ('SEAD-mean-SCC', 'sead_mean_scc'), ('Ours', 'ours')]
TYPES = ['collision', 'interactive', 'obstacle', 'non-interactive']
TCOL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']          # categorical slots 1-4 (validated, adjacent pairs)
SURF, INK, INK2, MUT = '#fcfcfb', '#0b0b0b', '#52514e', '#8a8984'
SEQ = ['#fcfcfb', '#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']


def load(key, p):
    f = os.path.join(O, 'sel', '%s_s%d_%d.json' % (key, SEED, p))
    return set(json.load(open(f))) if os.path.exists(f) else None


def sets():
    out = {}
    for name, key in FAM:
        scc = key in ('sccrand', 'ours') or key.endswith('_scc')
        s10 = load('ours' if scc else 'random', 10)
        s20, s30 = load(key, 20), load(key, 30)
        if s10 is None or s20 is None:
            continue
        out[name] = dict(r1=s20 - s10, r2=(s30 - s20) if s30 else None)
    return out


def share(names, by):
    c = collections.Counter()
    for n in names:
        c[by(n)] += FR[n]
    t = sum(c.values()) or 1
    return {k: v / t for k, v in c.items()}


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    S = sets()
    if not S:
        print('no selections yet'); return
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUT, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
    os.makedirs(os.path.join(DOCS, 'assets'), exist_ok=True)
    typ = lambda n: POOL[n]['type']
    pool_t = share(TRAIN, typ)
    names = list(S)
    # ---- A: scenario type of the added frames
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 0.42 * (len(names) + 1) + 1.9), dpi=150, sharey=True)
    for ax, (rk, title) in zip(axs, (('r1', 'Round 1: added 10% -> 20%'), ('r2', 'Round 2: added 20% -> 30%'))):
        rows = [('Training pool', pool_t)] + [(n, share(S[n][rk], typ)) for n in names if S[n][rk]]
        for i, (n, sh) in enumerate(rows):
            left = 0
            for t, c in zip(TYPES, TCOL):
                w = sh.get(t, 0)
                ax.barh(i, w, left=left, color=c, edgecolor=SURF, linewidth=1.5, height=0.72)
                if w >= 0.08:
                    ax.text(left + w / 2, i, '%d' % round(100 * w), ha='center', va='center', fontsize=7.5, color='#0b0b0b' if c in ('#eda100', '#1baf7a') else '#ffffff')
                left += w
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
        ax.set_xlim(0, 1); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(['0', '25', '50', '75', '100%'])
        ax.set_title(title, fontsize=10, loc='left'); ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(left=False)
        if ax.get_yticklabels():
            ax.get_yticklabels()[0].set_fontweight('bold')
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in TCOL]
    fig.legend(handles, TYPES, ncol=4, loc='lower center', frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle('Which scenario types does each strategy add? (share of the added frames, seed %d; numbers = %%)' % SEED, fontsize=11, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0.05, 1, 0.95)); fig.savefig(os.path.join(DOCS, 'assets', 'topk_types.png')); plt.close(fig)
    # ---- B: heatmap, risk-object type of everything added after round 1
    d1 = lambda n: COMP[n].split('|')[0]
    allsel = {n: (S[n]['r1'] | (S[n]['r2'] or set())) for n in names}
    cols = [k for k, _ in sorted(collections.Counter({k: v for k, v in share(TRAIN, d1).items()}).items(), key=lambda kv: -kv[1])]
    rows = [('Training pool', share(TRAIN, d1))] + [(n, share(allsel[n], d1)) for n in names]
    M = np.array([[sh.get(c, 0) for c in cols] for _, sh in rows])
    cmap = LinearSegmentedColormap.from_list('seq', SEQ)
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(cols), 0.42 * len(rows) + 1.8), dpi=150)
    ax.imshow(M, cmap=cmap, vmin=0, vmax=max(0.3, M.max()), aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j] >= 0.04:
                ax.text(j, i, '%d' % round(100 * M[i, j]), ha='center', va='center', fontsize=7.5, color='#ffffff' if M[i, j] > 0.17 else INK)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c.replace('no risk object', 'none or untagged') for c in cols], rotation=40, ha='right', fontsize=8)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.get_yticklabels()[0].set_fontweight('bold')
    ax.axhline(0.5, color=SURF, lw=3)
    ax.set_title('Which risk-object types does each strategy add? (%% of the frames added after round 1, seed %d)' % SEED, fontsize=10.5, loc='left')
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(DOCS, 'assets', 'topk_objects.png')); plt.close(fig)
    # ---- C: length of the added scenarios
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 0.38 * (len(names) + 1) + 1.5), dpi=150, sharey=True)
    pm = np.mean([FR[n] for n in TRAIN])
    rows = [(n, [FR[x] for x in allsel[n]]) for n in names]
    for ax, (what, f, lab) in zip(axs, (('len', lambda v: np.mean(v), 'mean frames per added scenario'), ('cnt', lambda v: len(v), 'number of added scenarios'))):
        vals = [f(v) for _, v in rows]
        ax.barh(range(len(rows)), vals, color='#2a78d6', height=0.62)
        if what == 'len':
            ax.axvline(pm, color=INK2, ls='--', lw=1); ax.annotate('pool mean %.1f' % pm, xy=(pm, 1.0), xycoords=('data', 'axes fraction'), xytext=(0, 3), textcoords='offset points', fontsize=7.5, color=INK2, ha='center')
        for i, v in enumerate(vals):
            ax.text(v, i, ' %.1f ' % v if what == 'len' else ' %d' % v, va='center', fontsize=7.5, color=INK, bbox=dict(fc=SURF, ec='none', pad=0.6))
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
        ax.set_xlabel(lab); ax.spines[['top', 'right', 'left']].set_visible(False); ax.tick_params(left=False)
        ax.set_xlim(0, max(vals) * 1.15)
    fig.suptitle('Do the strategies prefer long or short scenarios? (everything added after round 1, seed %d)' % SEED, fontsize=11, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(DOCS, 'assets', 'topk_length.png')); plt.close(fig)
    # ---- table: the compositions that received most added frames
    tab = {}
    for n in names:
        c = collections.Counter()
        for x in allsel[n]:
            c[COMP[x]] += FR[x]
        t = sum(c.values())
        tab[n] = [dict(c=k, share=v / t, scenarios=sum(1 for x in allsel[n] if COMP[x] == k)) for k, v in c.most_common(5)]
    tab['_pool'] = [dict(c=k, share=v) for k, v in sorted(share(TRAIN, lambda n: COMP[n]).items(), key=lambda kv: -kv[1])[:5]]
    json.dump(dict(seed=SEED, table=tab), open(os.path.join(DOCS, 'data', 'topk_table.json'), 'w'), indent=1)
    print('strategies:', names)


if __name__ == '__main__':
    main()
