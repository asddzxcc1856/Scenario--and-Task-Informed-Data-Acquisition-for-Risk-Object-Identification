"""Priority ranking of UNSEEN condition pairs for more performance gain (user 2026-11-15: "rank the priority for more performance gain
with more unseen pair"), B x P x T space, DET last checkpoint.

Unseen pair = legal pair outside the 120 pairs of K (no trained run has seen it; every run trains inside K).
  status   unused  = present in RiskBench (addable now from train-split records outside K)   missing = legal, no data (must be collected)
  beta     effect of one more seen pair on a record's Risk-IoU, per pair type (seen_pairs_ext.pair_types, within-record + run FE),
           shrunk toward the overall slope (empirical Bayes; unidentified types get the overall slope)
  gain     expected change of the outside-K OOD macro Risk-IoU = beta x (outside-K test compositions containing the pair / all of them)
           (additive: every such composition gains one seen pair)
  prior    for missing pairs (no test data): beta x share of the legal composition space that contains the pair
Greedy composition plan: among outside-K compositions with train events, repeatedly add the one whose not-yet-covered unseen pairs
carry the most gain (per composition), until every addable pair is covered -> the B+ candidate list.
  CS_SPACE=bpt python cs_priority.py   ->  out/bpt/priority_last.json"""
import itertools
import json
import os

import numpy as np
import pandas as pd

from cs_space import STATIC
from diversity import OUT

SPACE = os.environ.get('CS_SPACE', 'bpt')
CS = os.path.join(OUT, SPACE)


def pairs_of(c):
    v = c.split('|')
    return ['%d|%s|%d|%s' % (i, v[i], j, v[j]) for i, j in itertools.combinations(range(5), 2)]


def shrink(types, b0):
    """empirical-Bayes shrinkage of per-type slopes toward the overall slope b0"""
    idf = [t for t in types if t['n_comps_varying'] > 0 and t['ci'][1] > t['ci'][0]]
    se2 = {t['label']: ((t['ci'][1] - t['ci'][0]) / 3.92) ** 2 for t in idf}
    tau2 = max(0.0, float(np.var([t['beta'] for t in idf])) - float(np.mean(list(se2.values())))) if idf else 0.0
    out = {}
    for t in types:
        if t['label'] in se2:
            w = tau2 / (tau2 + se2[t['label']]) if tau2 > 0 else 0.0
            out[t['label']] = dict(beta=w * t['beta'] + (1 - w) * b0, raw=t['beta'], ci=t['ci'], w=w, identified=True)
        else:
            out[t['label']] = dict(beta=b0, raw=None, ci=None, w=0.0, identified=False)
    return out, tau2


def main():
    D = json.load(open(os.path.join(CS, 'design.json')))
    Rz = json.load(open(os.path.join(CS, 'results_det_last.json')))
    d = pd.read_parquet(os.path.join(CS, 'records.parquet'))
    se = Rz['seen_pairs_ext']
    b0 = se['slope']['beta']
    TL = {(int(a), int(b)): 'D%d×D%d' % (a + 1, b + 1) for a, b in D['pairs']}
    bt, tau2 = shrink(se['pair_types'], b0)
    kp = set(D['kpairs'])
    legal = set(D['legal_pairs'])
    tx = d[(d.cs_split == 'test') & d.comp.notna() & ~d.in_K]
    tr = d[(d.cs_split == 'train') & d.comp.notna() & ~d.in_K]
    nT = tx.comp.nunique()
    # reach on the outside-K test set
    t_comps, t_ev = {}, {}
    for c, g in tx.groupby('comp'):
        for p in pairs_of(c):
            t_comps[p] = t_comps.get(p, 0) + 1
            t_ev[p] = t_ev.get(p, 0) + g.event.nunique()
    # supply in the train split outside K
    s_rec, s_ev, s_comps = {}, {}, {}
    for c, g in tr.groupby('comp'):
        for p in pairs_of(c):
            s_rec[p] = s_rec.get(p, 0) + len(g)
            s_ev[p] = s_ev.get(p, 0) + g.event.nunique()
            s_comps[p] = s_comps.get(p, 0) + 1
    # any data at all (all splits) -> unused vs missing
    data_pairs = set(p for c in d.comp.dropna().unique() for p in pairs_of(c))
    # legal composition space (one rule: STATIC types must be Static), for the missing-pair prior
    vals = D['values']
    lc = [t for t in itertools.product(*vals) if not (t[0] in STATIC and t[1] != 'Static')]
    l_cnt = {}
    for t in lc:
        for p in pairs_of('|'.join(t)):
            l_cnt[p] = l_cnt.get(p, 0) + 1
    rows = []
    for p in sorted(legal - kp):
        a, x, b, y = p.split('|')
        ty = TL[(int(a), int(b))]
        beta = bt[ty]['beta']
        st = 'unused' if p in data_pairs else 'missing'
        rows.append(dict(pair=p, type=ty, x=x, y=y, a=int(a), b=int(b), status=st, beta=round(beta, 4), identified=bt[ty]['identified'],
                         test_comps=t_comps.get(p, 0), test_events=t_ev.get(p, 0),
                         gain=round(beta * t_comps.get(p, 0) / nT, 5),
                         prior=round(beta * l_cnt.get(p, 0) / len(lc), 5), legal_comps=l_cnt.get(p, 0),
                         train_comps=s_comps.get(p, 0), train_events=s_ev.get(p, 0), train_records=s_rec.get(p, 0),
                         addable=s_ev.get(p, 0) > 0))
    df = pd.DataFrame(rows)
    df['tier'] = np.where(df.addable & (df.gain > 0), 1, np.where(df.status == 'unused', 2, 3))
    df = df.sort_values(['tier', 'gain', 'prior', 'train_events'], ascending=[True, False, False, False]).reset_index(drop=True)
    df['rank'] = np.arange(1, len(df) + 1)
    # greedy composition plan (B+ candidates)
    gain = dict(zip(df.pair, df.gain))
    cand = {c: dict(ev=g.event.nunique(), rec=len(g), pairs=[p for p in pairs_of(c) if p in gain]) for c, g in tr.groupby('comp')}
    todo = set(df[df.tier == 1].pair)
    plan, cum, cev = [], 0.0, 0
    while todo:
        best = max(cand, key=lambda c: (sum(gain[p] for p in cand[c]['pairs'] if p in todo), -cand[c]['ev']))
        new = [p for p in cand[best]['pairs'] if p in todo]
        g = sum(gain[p] for p in new)
        if g <= 0:
            break
        cum += g
        cev += cand[best]['ev']
        in_test = best in set(tx.comp)
        plan.append(dict(step=len(plan) + 1, comp=best, new_pairs=len(new), gain=round(g, 5), cum_gain=round(cum, 4), events=cand[best]['ev'],
                         records=cand[best]['rec'], cum_events=cev, in_test=bool(in_test), pairs=new))
        todo -= set(new)
        del cand[best]
    # summary by pair type
    by_type = []
    for ty, g in df.groupby('type'):
        by_type.append(dict(type=ty, beta=bt[ty]['beta'], raw=bt[ty]['raw'], ci=bt[ty]['ci'], w=round(bt[ty]['w'], 3), identified=bt[ty]['identified'],
                            unseen=int(len(g)), unused=int((g.status == 'unused').sum()), missing=int((g.status == 'missing').sum()),
                            addable=int(g.addable.sum()), gain_sum=round(float(g.gain.sum()), 4)))
    by_type.sort(key=lambda r: -r['gain_sum'])
    # 11-15 user (Fig 12): composition-level marginal gain needs every legal pair (beta, outside-K test weight, legal-space weight) and every
    # legal composition (data status) -- the greedy MG(C) = sum over pairs of C not yet learned of beta_p * w_p runs in /api/iso/cs/compprio
    all_pairs = {}
    for p in sorted(legal):
        a, x, b, y = p.split('|')
        all_pairs[p] = [round(bt[TL[(int(a), int(b))]]['beta'], 5), round(t_comps.get(p, 0) / nT, 5), round(l_cnt.get(p, 0) / len(lc), 6)]
    tr_ev = tr.groupby('comp').event.nunique().to_dict()
    te_all = d[(d.cs_split == 'test') & d.comp.notna()].groupby('comp').event.nunique().to_dict()
    any_c = set(d.comp.dropna())
    Kc = set(D['test_comps'])
    comps = {}
    for t in lc:
        c = '|'.join(t)
        st = 'K' if c in Kc else 'addable' if tr_ev.get(c, 0) > 0 else 'test_only' if c in any_c else 'collect'
        comps[c] = [st, int(tr_ev.get(c, 0)), int(te_all.get(c, 0)) if c not in Kc else 0]
    # in-sample retrospective check: predicted outside-K gap to A = sum over K pairs a run has NOT seen of beta_p * w_p,
    # realized = A_full - run on the outside-K OOD macro (both from the same models the betas came from -> optimistic)
    retro = []
    Aoo = next((r['ood_out']['m'] for r in Rz['runs'] if r['name'] == 'A_full' and r.get('ood_out')), None)
    for r in D['runs']:
        x = next((q for q in Rz['runs'] if q['name'] == r['name']), None)
        if x is None or not x.get('ood_out') or Aoo is None or r['name'] == 'A_full':
            continue
        seen = set(q for c in r['comps'] for q in pairs_of(c))
        miss = [q for q in kp if q not in seen]
        retro.append(dict(run=r['name'], strategy=r['strategy'], N=r['N'], unseen_K=len(miss), pred=round(sum(all_pairs[q][0] * all_pairs[q][1] for q in miss), 5),
                          real=round(Aoo - x['ood_out']['m'], 5)))
    out = dict(all_pairs=all_pairs, comps=comps, kpairs=sorted(kp), retro=retro, b0=b0, b0_ci=se['slope']['ci'], tau2=tau2, n_test_comps=int(nT), n_legal_comps=len(lc), n_unseen=int(len(df)),
               tiers={int(k): int(v) for k, v in df.tier.value_counts().items()}, total_gain_tier1=round(float(df[df.tier == 1].gain.sum()), 4),
               by_type=by_type, pairs=df.to_dict('records'), plan=plan)
    json.dump(out, open(os.path.join(CS, 'priority_last.json'), 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('unseen %d | tiers %s | tier-1 expected gain %.3f | plan %d comps, %d events' % (len(df), out['tiers'], out['total_gain_tier1'], len(plan), cev))
    print(pd.DataFrame(by_type)[['type', 'beta', 'raw', 'w', 'unseen', 'unused', 'missing', 'addable', 'gain_sum']].to_string(index=False))
    print(df.head(20)[['rank', 'type', 'x', 'y', 'status', 'beta', 'test_comps', 'gain', 'train_events']].to_string(index=False))
    print(pd.DataFrame(plan)[['step', 'comp', 'new_pairs', 'gain', 'cum_gain', 'events', 'cum_events', 'in_test']].to_string(index=False))


if __name__ == '__main__':
    main()
