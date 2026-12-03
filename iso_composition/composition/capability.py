"""Dataset state x model capability -> deficits -> which ISO 34504 combinations the model needs next (user 2026-10-29).
Unit = one record = scenario x risk object (out/scen_vectors.jsonl, ISO value per dimension); events (independent basic scenarios)
are the bootstrap unit.  Each dataset is judged with its own model (user decision):
    rb   F463 (official CRTP protocol, MCR-rule labels, all 463 training events) on the test confirmation split, GT boxes (arm A)
    mcr  official CRTP (R1 'cacc', MCR-trained) on the MCR test split, GT boxes (arm Anat)
Per record: official per-object metrics averaged over its frames (Risk-IoU, Coverage, TC, BA), miss rate (no predicted tube while
the object is labelled risky), and per-step risk scores for AUROC (risk object's cells vs every other object in the same scenarios).
Cells = single values and cross-dimension value pairs.  For each cell: data state (training events, test events), test performance
with a 95 % event-bootstrap interval, training performance (training-split rows), and a diagnosis when the cell is weak:
    unseen-value   a value of the cell never occurs in training
    comp-gap       pair never in training although both values are (>= MIN_TR events each): compositional failure
    scarce         in training, but < MIN_TR events
    hard           enough training events and weak on the training split too (more of the same data unlikely to help)
    no-generalise  enough training events, fine on the training split, weak on test (needs more variety within the cell)
Pairs also get 'interaction' = the pair is worse than both of its values alone (the combination itself is the problem, not one value).
Untestable cells: value pairs allowed by the rules (rules.py) whose values both occur in the dataset but never together.
One run = one ITERATION (user 2026-10-29: every model evaluated after training gets a new capability matrix, iterate until every
scenario of the dataset performs well): out/cap/<ds>__<model>/{single,pairs,untested,needs}.csv + matrix.json, registry out/cap/iterations.json.
Run: CRTP python capability.py --ds rb --model r2x_tyF463e2_gt --label ... --note ...   (rb rows from phase1/run_cap.sh <model>)"""
import argparse
import glob
import itertools
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import rules as R

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
PA = '/media/hcis-s25/data/wang/RiskBench/Brake/github_page/FU_KAI_YU_official_github/Conformal_Risk_Tube_Prediction/param_analysis'
P1 = PA + '/six_layer/riskbench/phase1/out'
RBC = PA + '/eval_framework/cache/rb_variants.parquet'
MCR = '/media/hcis-s25/data/wang/RiskBench/Brake/Conformal_Risk_Tube_Prediction'
N463 = '/media/hcis-s25/data/wang/RiskBench/subset_probe_mcr/N463/train'
MIN_TR = 5                                   # training events a cell needs before "scarce" no longer applies
MIN_EV = {'rb': 10, 'mcr': 5}                # test events a cell needs before it can be called weak / strong (MCR test is 100 scenarios)
B = 1000
METRICS = ('riou', 'sep', 'cov', 'tv', 'tc', 'ba', 'miss')
# prediction-vs-GT quantities behind each metric (records.csv / drill-down only, user 2026-10-30 'compare with the Ground Truth numbers')
GTCMP = ('hit', 'gcells', 'pcells', 'tv_gt', 'iou', 'trp', 'trg', 'ps', 'pe', 'gs', 'ge')
JUDGE = ('riou',)                            # user 2026-10-29: Risk-IoU is THE capability measure; 'sep' (threshold-free) is reported only
BANDS = (0.3, 0.5)                           # capability colours, fixed across iterations: < 0.3 poor, 0.3-0.5 fair, >= 0.5 good (Risk-IoU)


def load_rows(d, model, arm):
    f = sorted(glob.glob(os.path.join(d, '*.parquet')))
    if not f:
        return None
    cols = ['model', 'arm', 'variant', 'frame', 'obj_id', 'risk'] + ['p%d' % k for k in range(8)] + [ 'risk_iou', 'covered', 'tc', 'ba', 'pred_vol', 'gt_vol'] + \
           ['s%d' % k for k in range(8)] + ['g%d' % k for k in range(8)]
    import pyarrow.parquet as pq
    r = pd.concat(pd.read_parquet(x, columns=[c for c in cols if c in pq.read_schema(x).names]).reindex(columns=cols) for x in f)
    r = r[(r.model == model) & (r.arm == arm)]
    return r


def per_record(r, sec):
    """(variant, obj) -> metrics of the risk object; variant -> (scores, labels) of the non-risk objects; (variant, obj) -> risk cells.
    sec(frame number) -> seconds from the start of the scenario (RiskBench 20 FPS, MCR one file per 0.25 s); future step k = +0.25 s k"""
    x = r[r.risk == 1].copy()
    # prediction vs GT, per record (GTCMP): hit / gcells = GT cells covered by the prediction / all GT cells, pcells = predicted cells on
    # the risk object (all summed over its frames); tv_gt = GT tube volume per frame (GT cells of every GT risk object in the frame, the
    # GT counterpart of tv); iou = mean per-frame cell IoU (the IoU factor of Risk-IoU); trp / trg = mean on/off switches along the 8 steps
    # (predicted / GT, what Time Consistency compares); ps, pe / gs, ge = earliest / latest absolute time (s) any frame's tube marks risky
    # (predicted / GT, what Boundary Alignment compares; NaN = never predicted)
    Pm = x[['p%d' % k for k in range(8)]].fillna(0).values.astype(int); Gm = x[['g%d' % k for k in range(8)]].fillna(0).values.astype(int)
    x['hit'] = (Pm & Gm).sum(1); x['gcells'] = Gm.sum(1); x['pcells'] = Pm.sum(1)
    un = (Pm | Gm).sum(1); x['iou'] = np.where(un > 0, x.hit / np.maximum(un, 1), np.nan)
    x['trp'] = (np.diff(Pm, axis=1) != 0).sum(1); x['trg'] = (np.diff(Gm, axis=1) != 0).sum(1)
    t0 = np.array([sec(int(f)) for f in x.frame]); st = np.arange(8) * 0.25
    first = lambda M: np.where(M.any(1), t0 + st[M.argmax(1)], np.nan)
    last = lambda M: np.where(M.any(1), t0 + st[7 - M[:, ::-1].argmax(1)], np.nan)
    x['ps'], x['pe'], x['gs'], x['ge'] = first(Pm), last(Pm), first(Gm), last(Gm)
    gv = x.groupby(['variant', 'frame']).gt_vol.sum()
    x['tv_gt'] = gv.reindex(pd.MultiIndex.from_arrays([x.variant, x.frame])).values
    x['miss'] = ((x.pred_vol == 0) & (x.gt_vol > 0)).astype(float)
    # tv = Tube Volume (official CRTP metric, per record): predicted tube cells (object x step, 8 steps per object) of EVERY object in
    # the target frame -- the risk object's own tube plus false-alarm tubes on the other objects -- averaged over the record's frames.
    # Lower is better at equal Coverage.  [10-30, user: drill-down table shows Coverage / Tube Volume / TC / BA / Risk-IoU]
    fv = r.groupby(['variant', 'frame']).pred_vol.sum()
    x['tv'] = fv.reindex(pd.MultiIndex.from_arrays([x.variant, x.frame])).values
    m = x.groupby(['variant', 'obj_id']).agg(riou=('risk_iou', 'mean'), cov=('covered', 'mean'), tv=('tv', 'mean'), tc=('tc', 'mean'), ba=('ba', 'mean'),
                                              miss=('miss', 'mean'), frames=('risk_iou', 'size'),
                                              hit=('hit', 'sum'), gcells=('gcells', 'sum'), pcells=('pcells', 'sum'), tv_gt=('tv_gt', 'mean'),
                                              iou=('iou', 'mean'), trp=('trp', 'mean'), trg=('trg', 'mean'),
                                              ps=('ps', 'min'), pe=('pe', 'max'), gs=('gs', 'min'), ge=('ge', 'max'))
    S, G = ['s%d' % k for k in range(8)], ['g%d' % k for k in range(8)]
    pos = {k: (g[S].values.ravel(), g[G].values.ravel()) for k, g in x.groupby(['variant', 'obj_id'])}
    neg = {k: g[S].values.ravel() for k, g in r[r.risk != 1].groupby('variant')}
    # sep = threshold-free separation of this risk object: AUROC of its labelled-risky cells against every non-risk object's cells
    # in the same scenario (NaN when the scenario has no other object).  Risk-IoU instead depends on the conformal threshold s >= 1 - q.
    sep = {}
    for k, (sc, g) in pos.items():
        n = neg.get(k[0], np.zeros(0)); p_ = sc[g == 1]
        p_, n = p_[np.isfinite(p_)], n[np.isfinite(n)]
        sep[k] = float(roc_auc_score(np.r_[np.ones(len(p_)), np.zeros(len(n))], np.r_[p_, n])) if len(p_) and len(n) else np.nan
    m['sep'] = [sep.get(k, np.nan) for k in m.index]
    return m, pos, neg


def boot(v, e, seed=0):
    d = pd.DataFrame(dict(v=v, e=e)).dropna().groupby('e').v.agg(['sum', 'count'])
    if len(d) < 2:
        return np.nan, np.nan
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    s, c = d['sum'].values[idx].sum(1), d['count'].values[idx].sum(1)
    return tuple(np.percentile(s / c, [2.5, 97.5]))


def auroc(recs, pos, neg):
    p = [pos[k] for k in recs if k in pos]
    if not p:
        return np.nan
    s = np.concatenate([a for a, _ in p] + [neg.get(v, np.zeros(0)) for v in {k[0] for k in recs}])
    y = np.concatenate([b for _, b in p] + [np.zeros(len(neg.get(v, ()))) for v in {k[0] for k in recs}])
    ok = np.isfinite(s) & (y >= 0)
    return float(roc_auc_score(y[ok], s[ok])) if ok.any() and 0 < y[ok].mean() < 1 else np.nan


def dataset(ds, model, arm, test_dir, train_dir, train_keys, test_keys, event):
    sec = (lambda f: f / 20.0) if ds == 'rb' else (lambda f: f * 0.25)
    V = [json.loads(x) for x in open(os.path.join(OUT, 'scen_vectors.jsonl'))]
    V = [r for r in V if r['ds'] == ds and r['obj'] != '']   # no risk object (non-interactive) -> no Risk-IoU, left out
    rec = {}
    for r in V:
        cells = sorted((k, p) for k, ps in r['v'].items() for p in ps)
        rec[(r['key'], int(float(r['obj'])))] = cells
    te_rows, tr_rows = load_rows(test_dir, model, arm), load_rows(train_dir, model, arm)
    if te_rows is None:   # 11-01: data-only iteration (model still training): data state per cell, Risk-IoU left empty
        tk = pd.MultiIndex.from_tuples([k for k in rec if k[0] in test_keys])
        te, pos, neg = pd.DataFrame(np.nan, index=tk, columns=list(METRICS + ('frames',) + GTCMP)), {}, {}
    else:
        te, pos, neg = per_record(te_rows, sec)
    tr = per_record(tr_rows, sec)[0] if tr_rows is not None else pd.DataFrame(columns=METRICS)
    te = te.loc[[k for k in te.index if k in rec]]; tr = tr.loc[[k for k in tr.index if k in rec]]
    split = {k: 'train' if k[0] in train_keys else 'test' if k[0] in test_keys else '' for k in rec}
    base = {m: float(te[m].mean()) for m in METRICS}
    tr_base = {m: float(tr[m].mean()) if len(tr) else np.nan for m in JUDGE}
    base_au = auroc(list(te.index), pos, neg)
    # index records by single value and by pair
    one, two = defaultdict(list), defaultdict(list)
    for k, cells in rec.items():
        for c in cells:
            one[c].append(k)
        for a, b in itertools.combinations(cells, 2):
            if a[0] != b[0]:
                two[(a, b)].append(k)

    def stats(keys):
        tk = [k for k in keys if split[k] == 'train']
        x = te.loc[[k for k in keys if k in te.index]]
        y = tr.loc[[k for k in keys if k in tr.index]]
        o = dict(tr_events=len({event(k[0]) for k in tk}), tr_records=len(tk),
                 te_events=len({event(k[0]) for k in x.index}), te_records=len(x))
        for m in METRICS:
            o[m] = float(x[m].mean()) if len(x) else np.nan
        o['auroc'] = auroc(list(x.index), pos, neg) if len(x) else np.nan      # pooled cells, for display
        o['tr_eval_records'] = len(y)
        for m in JUDGE:
            lo, hi = boot(x[m].values, [event(k[0]) for k in x.index]) if len(x) else (np.nan, np.nan)
            o.update({m + '_lo': lo, m + '_hi': hi})
            lo, hi = boot(y[m].values, [event(k[0]) for k in y.index]) if len(y) else (np.nan, np.nan)
            o.update({'tr_' + m: float(y[m].mean()) if len(y) else np.nan, 'tr_%s_lo' % m: lo, 'tr_%s_hi' % m: hi})
            o['weak_' + m] = bool(o['te_events'] >= MIN_EV[ds] and o[m + '_hi'] < base[m])
            o['strong_' + m] = bool(o['te_events'] >= MIN_EV[ds] and o[m + '_lo'] > base[m])
        o['weak'] = any(o['weak_' + m] for m in JUDGE)
        o['strong'] = any(o['strong_' + m] for m in JUDGE) and not o['weak']
        return o

    def diagnose(o, m, parts=None):
        if not o['weak_' + m]:
            return ''
        if parts is not None:
            if o['tr_events'] == 0 and all(p['tr_events'] >= MIN_TR for p in parts):
                return 'comp-gap'
            if any(p['tr_events'] == 0 for p in parts):
                return 'unseen-value'
        elif o['tr_events'] == 0:
            return 'unseen-value'
        if o['tr_events'] < MIN_TR:
            return 'scarce'
        h = o['tr_%s_hi' % m]
        if h == h and h < tr_base[m]:
            return 'hard'
        return 'no-generalise'

    S1 = {}
    for c, keys in one.items():
        o = stats(keys)
        for m in JUDGE:
            o['diag_' + m] = diagnose(o, m)
        S1[c] = o
    single = pd.DataFrame([dict(dim=c[0], value=c[1], **o) for c, o in S1.items()])
    rows = []
    for (a, b), keys in two.items():
        if not any(split[k] == 'test' for k in keys) and not any(split[k] == 'train' for k in keys):
            continue
        o = stats(keys)
        for m in JUDGE:
            o['diag_' + m] = diagnose(o, m, [S1[a], S1[b]])
            va, vb = S1[a][m], S1[b][m]
            o['interaction_' + m] = bool(o['weak_' + m] and va == va and vb == vb and o[m + '_hi'] < min(va, vb))
            o['worse_value_' + m] = 'a' if va <= vb else 'b'
        o['interaction'] = any(o['interaction_' + m] for m in JUDGE)
        rows.append(dict(dim_a=a[0], val_a=a[1], dim_b=b[0], val_b=b[1], **o))
    pairs = pd.DataFrame(rows)
    # untestable: allowed pairs of values seen in this dataset that never co-occur in it
    seen_pairs = {frozenset(p) for p in two}
    vals = sorted(one)
    un = []
    for a, b in itertools.combinations(vals, 2):
        if a[0] == b[0] or frozenset((a, b)) in seen_pairs:
            continue
        if R.violations({a[0]: a[1], b[0]: b[1]}):
            continue
        sa, sb = S1[a], S1[b]
        un.append(dict(dim_a=a[0], val_a=a[1], dim_b=b[0], val_b=b[1], riou_a=sa['riou'], riou_b=sb['riou'], sep_a=sa['sep'], sep_b=sb['sep'],
                       weak_a=sa['weak'], weak_b=sb['weak'], tr_events_a=sa['tr_events'], tr_events_b=sb['tr_events']))
    untested = pd.DataFrame(un)
    info = dict(model=model, arm=arm, test_records=len(te), train_eval_records=len(tr), base=base, tr_base=tr_base, base_auroc=base_au,
                test_events=len({event(k[0]) for k in te.index}), records=len(rec),
                records_train=sum(1 for v in split.values() if v == 'train'), records_test=sum(1 for v in split.values() if v == 'test'),
                train_events=len({event(k[0]) for k, v in split.items() if v == 'train'}),
                single_cells=len(single), pair_cells=len(pairs), untested_pairs=len(untested),
                pair_state={'train+test': int(((pairs.tr_events > 0) & (pairs.te_records > 0)).sum()),
                            'train only': int(((pairs.tr_events > 0) & (pairs.te_records == 0)).sum()),
                            'test only': int(((pairs.tr_events == 0) & (pairs.te_records > 0)).sum())},
                weak_single=int(single.weak.sum()), weak_pairs=int(pairs.weak.sum()), interaction_pairs=int(pairs.interaction.sum()),
                min_ev=MIN_EV[ds], min_tr=MIN_TR)
    for m in JUDGE:
        info['by_' + m] = dict(weak_single=int(single['weak_' + m].sum()), weak_pairs=int(pairs['weak_' + m].sum()),
                               strong_single=int(single['strong_' + m].sum()), interaction=int(pairs['interaction_' + m].sum()),
                               diag_single=single[single['weak_' + m]]['diag_' + m].value_counts().to_dict(),
                               diag_pairs=pairs[pairs['weak_' + m]]['diag_' + m].value_counts().to_dict())
    # one row per record (scenario x risk object) for the page's cell drill-down -> records.csv (user 2026-10-30: click a cell and watch
    # its scenarios with the predicted risk tube).  Metrics: test records from the test dump, training records from the 1-in-4 training
    # dump (blank when the record was not in it).  ids = the matrix value ids (dim=value) of the record, tab-separated.
    rr = []
    for k, cells in rec.items():
        if not split[k]:
            continue
        src = te if split[k] == 'test' else tr
        mt = src.loc[k] if k in src.index else None
        rr.append(dict(variant=k[0], obj=k[1], split=split[k], event=event(k[0]),
                       **{m: (float(mt[m]) if mt is not None else np.nan) for m in METRICS + ('frames',) + GTCMP},
                       ids='\t'.join(c[0] + '=' + c[1] for c in cells)))
    info['_records'] = pd.DataFrame(rr)
    return single, pairs, untested, info


def needs(ds, single, pairs, untested, info):
    """ranked list of what to collect next: weak cells whose diagnosis says more data of that combination should help"""
    out = []
    for m in JUDGE:
        b = info['base'][m]
        for r in single[single['weak_' + m]].to_dict('records'):
            out.append(dict(ds=ds, metric=m, cell='single', dim_a=r['dim'], val_a=r['value'], dim_b='', val_b='', diag=r['diag_' + m],
                            deficit=b - r[m], value=r[m], te_events=r['te_events'], tr_events=r['tr_events'], interaction=False))
        for r in pairs[pairs['weak_' + m]].to_dict('records'):
            out.append(dict(ds=ds, metric=m, cell='pair', dim_a=r['dim_a'], val_a=r['val_a'], dim_b=r['dim_b'], val_b=r['val_b'],
                            diag=r['diag_' + m], deficit=b - r[m], value=r[m], te_events=r['te_events'], tr_events=r['tr_events'],
                            interaction=r['interaction_' + m]))
    return out


def short(dim, path):
    """row / column label: the value path below the dimension"""
    d = dim.split('|', 1)[1]
    return path[len(d) + 3:] if path.startswith(d + ' > ') else path.split(' > ')[-1]


def matrix(ds, single, pairs, untested):
    """capability matrix: every value seen in the dataset x every other; cell = pair of values (training records, test Risk-IoU)"""
    def grp(dim):
        role, d = dim.split('|', 1)
        return 'ego' if role == 'ego' else 'risk' if role == 'risk' else 'scenery' if d.startswith('Scenery') else 'env'
    vals = []
    for r in single.sort_values(['dim', 'value']).to_dict('records'):
        vals.append(dict(id=r['dim'] + '=' + r['value'], dim=r['dim'], cat=r['dim'].split('|', 1)[1].split(' > ')[1], group=grp(r['dim']),
                         label=short(r['dim'], r['value']), tr_records=r['tr_records'], tr_events=r['tr_events'], te_records=r['te_records'],
                         te_events=r['te_events'], riou=r['riou'], riou_lo=r['riou_lo'], riou_hi=r['riou_hi'], sep=r['sep'],
                         tr_riou=r['tr_riou'], diag=r['diag_riou'], weak=r['weak_riou']))
    cells = {}
    for r in pairs.to_dict('records'):
        k = r['dim_a'] + '=' + r['val_a'] + '||' + r['dim_b'] + '=' + r['val_b']
        cells[k] = dict(tr=r['tr_records'], tre=r['tr_events'], te=r['te_records'], tee=r['te_events'], riou=r['riou'],
                        lo=r['riou_lo'], hi=r['riou_hi'], tr_riou=r['tr_riou'], sep=r['sep'], diag=r['diag_riou'],
                        weak=r['weak_riou'], inter=r['interaction_riou'])
    for r in untested.to_dict('records'):
        cells[r['dim_a'] + '=' + r['val_a'] + '||' + r['dim_b'] + '=' + r['val_b']] = dict(tr=0, te=0, none=1)
    return dict(values=vals, cells=cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', choices=('rb', 'mcr'), required=True)
    ap.add_argument('--model', required=True, help='rb: p1_common CKPT name dumped by phase1/run_cap.sh; mcr: cacc')
    ap.add_argument('--label', default='', help='iteration name shown on the page')
    ap.add_argument('--note', default='', help='what changed in this iteration (training data, labels, ...)')
    ap.add_argument('--subset', default='', help='rb only (11-01, diversity experiment C): training split = subset_probe_mcr/<subset>/train '
                                                   'instead of N463; rows from phase1 rows_div_<N>_{conf,train}; without rows -> data-only iteration')
    ap.add_argument('--rows', default='', help='with --subset (11-03): suffix of re-scored row dirs, e.g. __risk (rescore.py); --model must '
                                               'then be the re-scored model name <model>__risk')
    a = ap.parse_args()
    import re
    import time
    if a.ds == 'rb' and a.subset:
        rbt = pd.read_parquet(RBC, columns=['key', 'basic_id'])
        bid = dict(zip(rbt.key, rbt.basic_id))
        n = a.subset.replace('DIV_', '')
        c = dict(model=a.model, arm='A', test_dir=P1 + '/rows_div_%s_conf%s' % (n, a.rows), train_dir=P1 + '/rows_div_%s_train%s' % (n, a.rows),
                 train_keys=set(os.listdir(os.path.join(os.path.dirname(N463.rstrip('/').rsplit('/', 1)[0]), a.subset, 'train'))),
                 test_keys=set(open(P1 + '/conf_keys.txt').read().strip().split(',')), event=lambda k: bid.get(k, k))
    elif a.ds == 'rb':
        rbt = pd.read_parquet(RBC, columns=['key', 'basic_id'])
        bid = dict(zip(rbt.key, rbt.basic_id))
        c = dict(model=a.model, arm='A', test_dir=P1 + '/rows_cap_%s_conf' % a.model, train_dir=P1 + '/rows_cap_%s_train' % a.model,
                 train_keys=set(os.listdir(N463)), test_keys=set(open(P1 + '/conf_keys.txt').read().strip().split(',')),
                 event=lambda k: bid.get(k, k))
    else:
        c = dict(model=a.model, arm='Anat', test_dir=P1 + '/rows_all_mcr_test', train_dir=P1 + '/rows_all_mcr_train',
                 train_keys=set(os.listdir(MCR + '/train')), test_keys=set(os.listdir(MCR + '/test')),
                 event=lambda k: re.sub(r'_\d+$', '', k))
    single, pairs, untested, info = dataset(a.ds, **c)
    it = '%s__%s' % (a.ds, a.model)
    d = os.path.join(OUT, 'cap', it); os.makedirs(d, exist_ok=True)
    info.pop('_records').to_csv(os.path.join(d, 'records.csv'), index=False)
    single.to_csv(os.path.join(d, 'single.csv'), index=False)
    pairs.to_csv(os.path.join(d, 'pairs.csv'), index=False)
    untested.to_csv(os.path.join(d, 'untested.csv'), index=False)
    nd = pd.DataFrame(needs(a.ds, single, pairs, untested, info))
    (nd.sort_values('deficit', ascending=False) if 'deficit' in nd else nd).to_csv(os.path.join(d, 'needs.csv'), index=False)
    M = matrix(a.ds, single, pairs, untested)
    sc = [x for x in M['cells'].values() if not x.get('none')]
    ev = [x for x in sc if x['tee'] >= MIN_EV[a.ds] and x['riou'] == x['riou']]
    info.update(id=it, ds=a.ds, label=a.label or a.model, note=a.note, time=time.strftime('%Y-%m-%d %H:%M'), bands=BANDS,
                cells=dict(total=len(M['cells']), no_data=len(M['cells']) - len(sc),
                           no_test=sum(1 for x in sc if not x['te']), no_train=sum(1 for x in sc if not x['tr']),
                           evaluated=len(ev), good=sum(1 for x in ev if x['riou'] >= BANDS[1]),
                           fair=sum(1 for x in ev if BANDS[0] <= x['riou'] < BANDS[1]), poor=sum(1 for x in ev if x['riou'] < BANDS[0])))
    json.dump(dict(info=info, **M), open(os.path.join(d, 'matrix.json'), 'w'), default=float, ensure_ascii=False)
    # iteration registry: one entry per (dataset, model); re-running the same model replaces its entry
    reg_p = os.path.join(OUT, 'cap', 'iterations.json')
    reg = [x for x in (json.load(open(reg_p)) if os.path.exists(reg_p) else []) if x['id'] != it]
    reg.append({k: info[k] for k in ('id', 'ds', 'model', 'label', 'note', 'time', 'base', 'cells', 'test_records', 'test_events', 'train_events')})
    json.dump(reg, open(reg_p, 'w'), indent=1, default=float, ensure_ascii=False)
    print(json.dumps(info, default=float, ensure_ascii=False))


if __name__ == '__main__':
    main()
