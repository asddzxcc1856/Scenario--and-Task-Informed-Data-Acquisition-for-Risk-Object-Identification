"""Phase 2 Stage A pilot config (user 11-16 decision: N = 16 / 24 / 32 / 48 x Single-Condition / Pairwise / Random, ONE model each = 12,
on the fixed held-out scope, out/d3h).  Selection fixed before any training, from data only:
  Single-Condition, Pairwise   tie-break seed 0
  Random                       the selection seed whose (training windows, PC) is closest to the median of its 30 seeds (rank distance),
                               so one pilot draw is not an outlier in data volume or coverage
Time estimate: hours = 5.1 x (risk windows + non-interactive windows) / 12,769 (A_full of B x P x T: 1,795 risk + 10,974 non-interactive
windows, 15 epochs, 5.1 h on one A5000).   python d3_pilot.py -> out/d3h/pilot.json"""
import json
import os

import pandas as pd

from diversity import OUT

B = os.path.join(OUT, 'd3h')
NI_WIN, REF_WIN, REF_H = 10974, 12769, 5.1


def main():
    cfg = json.load(open(os.path.join(B, 'sampling_config.json')))
    m = pd.read_csv(os.path.join(B, 'sampling_coverage.csv')).merge(pd.read_csv(os.path.join(B, 'sampling_data_volume.csv')), on=['N', 'strategy', 'seed']) \
        .merge(pd.read_csv(os.path.join(B, 'ood_feasibility.csv')), on=['N', 'strategy', 'seed'])
    pick = []
    for n in cfg['grid']:
        for s in ('Single-Condition', 'Pairwise', 'Random'):
            g = m[(m.N == n) & (m.strategy == s)]
            if s == 'Random':
                d = (g.training_windows.rank(pct=True) - 0.5).abs() + (g.PC.rank(pct=True) - 0.5).abs()
                seed = int(g.loc[d.idxmin(), 'seed'])
            else:
                seed = 0
            r = g[g.seed == seed].iloc[0]
            c = next(x for x in cfg['runs'] if x['N'] == n and x['strategy'] == s and x['seed'] == seed)
            name = 'D3_%s_N%d_s%d' % ({'Single-Condition': 'SC', 'Pairwise': 'PC', 'Random': 'R'}[s], n, seed)
            pick.append(dict(name=name, N=n, strategy=s, selection_seed=seed, training_seed=0, SC=float(r.SC), PC=float(r.PC),
                             risk_windows=int(r.training_windows), events=int(r.training_events), variants=int(r.training_variants),
                             **{'held_k%d' % k: sum(v == k for v in c['held_k'].values()) for k in range(4)}, id_comps=int(r.ID_compositions),
                             hours=round(REF_H * (r.training_windows + NI_WIN) / REF_WIN, 1), compositions=c['compositions'], train_variants=c['variants']))
    # 11-16 user (data-efficiency goal): Full reference = EVERY composition of the scope (the 64 left after removing the fixed held-out
    # set; the 87-composition set would train on 23 held-out compositions), all windows; built from the same variant rule
    S = json.load(open(os.path.join(B, 'summary.json')))
    scope = set(cfg['scope'])
    d = pd.read_parquet(os.path.join(OUT, 'bpt', 'records.parquet'))
    d = d[d.cs_split == 'train']
    d['c3'] = d.type + '|' + d.behaviour + '|' + d.junction
    vc = d.groupby('variant').c3.agg(set)
    fv = sorted(v for v, cs in vc.items() if cs <= scope)
    fw = S['all_windows']
    pick.insert(0, dict(name='D3_FULL_N%d' % len(scope), N=len(scope), strategy='Full', selection_seed=None, training_seed=0, SC=1.0, PC=1.0,
                        risk_windows=int(fw), events=int(d[d.variant.isin(fv)].event.nunique()), variants=len(fv),
                        held_k0=0, held_k1=0, held_k2=0, held_k3=len(S['holdout']['fixed']), id_comps=None,
                        hours=round(REF_H * (fw + NI_WIN) / REF_WIN, 1), compositions=sorted(scope), train_variants=fv))
    json.dump(dict(runs=pick, total_hours=round(sum(p['hours'] for p in pick), 1), note=__doc__), open(os.path.join(B, 'pilot.json'), 'w'), indent=1)
    print(pd.DataFrame(pick)[['name', 'SC', 'PC', 'risk_windows', 'events', 'variants', 'held_k0', 'held_k1', 'held_k2', 'held_k3', 'id_comps', 'hours']].to_string(index=False))
    print('total %.1f GPU-h' % sum(p['hours'] for p in pick))


if __name__ == '__main__':
    main()
