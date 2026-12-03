"""Data Collection Priority Score (user 2026-11-09: '只算優先分數' -- no training; a ranking HEURISTIC, not a proven predictor of the
gain of new data).  Per ISO condition value C_i, over the non-degenerate models:
  S_i  spurious dependence   share of models whose two-class verdict is 虛假特徵 (zs_invariance, strict BH)
  I_i  invariant consistency how much of the condition's TRUE risk effect the model reproduces on unseen test events:
                             mean over models of clip(<Delta_s, Delta_y> / ||Delta_y||^2, 0, 1)  (projection of the model's shift on the truth's);
                             1 for conditions that are not a risk factor (learning_map importance q > ALPHA: nothing to reproduce)
  P_i  OOD performance       mean test Risk-IoU of the value's records, divided by the largest value mean (0..1)
  G_i  interaction gap       representation level (zs_factor.py, Uselis et al. 2025): over every model and core pair, test cells that combine
                             this value with another one UNSEEN in that model's training: max(0, joint decoding on the pair's seen cells -
                             joint decoding on the unseen cell), mean; 0 when the value never occurs in an unseen test cell (n_unseen = 0)
  Priority = a S + b (1 - I) + c (1 - P) + d G      (default weights 1/4; the page lets them be changed)
Reported beside, not in the score:
  fixable   majority reason of the learning map: 有表示、沒使用 -> the information is already in Z_S, the readout ignores it: fix the
            model first, more data of the same kind is unlikely to help; 表示不足 -> data (more distinct events) + inputs
  support   training / test events (F463); test < 5 -> the value cannot be evaluated reliably: collect test events too
Pairs: every core-pair cell unseen in some model's training but present in the test events -> how often it fails (joint decoding,
Risk-IoU), and whether F463 (all training data) has it: no -> only NEW collection (CARLA) can fill it, yes -> selectable from data.
    python priority.py    -> out/zs/priority.json"""
import json
import os
from collections import defaultdict

import numpy as np

from diversity import clean
from zs_invariance import ALPHA, ZS


def main():
    INV = json.load(open(os.path.join(ZS, 'invariance_all.json')))
    LM = json.load(open(os.path.join(ZS, 'learning_map.json')))
    ok = [m['model'] for m in LM['models'] if not m['degenerate']]
    imp = {(r['dim'], r['value']): r for r in LM['importance']}
    # ---- G: unseen-cell joint-decoding deficit per value, and the pair table
    gap, pairs = defaultdict(list), {}
    f463 = json.load(open(os.path.join(ZS, 'F463_factor.json')))
    f463_seen = {(p['A'], p['B'], c['a'], c['b']) for p in f463['pairs'] for c in p['cells'] if c['seen']}
    for n in ok:
        f = os.path.join(ZS, '%s_factor.json' % n)
        if not os.path.exists(f):
            continue
        for p in json.load(open(f))['pairs']:
            js = p['probe'].get('joint_seen')
            for c in p['cells']:
                if c['seen'] or not c['test_records'] or js is None or c['joint'] is None:
                    continue
                g = max(0.0, js - c['joint'])
                gap[(p['A'], c['a'])].append(g); gap[(p['B'], c['b'])].append(g)
                k = (p['A'], p['B'], c['a'], c['b'])
                e = pairs.setdefault(k, dict(A=p['A'], B=p['B'], a=c['a'], b=c['b'], in_f463=k in f463_seen, models=[], test_events=c['test_events'],
                                             joint=[], riou=[], deficit=[]))
                e['models'].append(n); e['joint'].append(c['joint']); e['deficit'].append(g)
                if c['riou'] is not None:
                    e['riou'].append(c['riou'])
    rows = []
    for r in INV['matrix']:
        D, v = r['dim'], r['value']
        cs = {n: r['cells'][n] for n in ok if n in r['cells'] and r['cells'][n].get('verdict') not in (None, '無法判定', '模型退化')}
        if not cs:
            continue
        im = imp.get((D, v))
        important = bool(im and im['q'] <= ALPHA)
        S = float(np.mean([c['verdict'] == '虛假特徵' for c in cs.values()]))
        fr = []
        for c in cs.values():
            a, b = np.array(c.get('d_s_te') or []), np.array(c.get('d_g_te') or [])
            if len(a) and (b ** 2).sum() > 0:
                fr.append(float(np.clip(a @ b / (b @ b), 0, 1)))
        I = (float(np.mean(fr)) if fr else None) if important else 1.0
        P = float(np.nanmean([c['riou_te'] for c in cs.values() if c.get('riou_te') is not None])) if any(c.get('riou_te') is not None for c in cs.values()) else None
        g = gap.get((D, v), [])
        why = defaultdict(int)
        for n in ok:
            x = LM['cells'].get(D + '\u0001' + v, {}).get(n)
            if x and x.get('why'):
                why[x['why']] += 1
        f = r['cells'].get('F463', {})
        rows.append(dict(dim=D, value=v, important=important, imp_t=im['t'] if im else None, imp_q=im['q'] if im else None, S=S, I=I, P_raw=P,
                         G=float(np.mean(g)) if g else 0.0, n_unseen=len(g), n_models=len(cs), why=max(why, key=why.get) if why else None,
                         why_counts=dict(why), train_events=f.get('n_ev'), test_events=f.get('n_ev_te')))
    pmax = max(r['P_raw'] for r in rows if r['P_raw'] is not None)
    for r in rows:
        r['P'] = None if r['P_raw'] is None else r['P_raw'] / pmax
    pl = []
    for e in pairs.values():
        e.update(n_models=len(e['models']), joint=float(np.mean(e['joint'])), deficit=float(np.mean(e['deficit'])),
                 riou=float(np.mean(e['riou'])) if e['riou'] else None)
        pl.append(e)
    pl.sort(key=lambda e: (-e['n_models'] * e['deficit'], -e['test_events']))
    json.dump(clean(dict(models=ok, values=rows, pairs=pl, pmax=pmax)), open(os.path.join(ZS, 'priority.json'), 'w'), ensure_ascii=False)
    for r in sorted(rows, key=lambda r: -(r['S'] + (1 - (r['I'] or 0)) + (1 - (r['P'] or 0)) + r['G']) / 4)[:15]:
        print('%-5s %-40s S %.2f I %s P %s G %.2f (%d) %s' % (r['dim'][:5], r['value'].split(' > ')[-1][:40], r['S'], r['I'] is not None and '%.2f' % r['I'],
                                                         r['P'] is not None and '%.2f' % r['P'], r['G'], r['n_unseen'], r['why']))
    print(len(pl), 'unseen pair cells;', sum(not e['in_f463'] for e in pl), 'absent from all of F463')


if __name__ == '__main__':
    main()
