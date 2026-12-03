"""Representation space per scenario prediction vs single / pair coverage on D1-D5 (user 11-22).  Input: rep_extract.py outputs.

Coverage of a test record in run r (D1 type, D2 behaviour, D3 junction, D4 risk onset, D5 risk duration; values from bpt records.parquet;
the run's training = its materialised variants in subset_probe_mcr/<run>/train):
  trained   the record's D1-D3 composition is one of the run's training compositions (in-scope ID; the reference set)
  k         held-out records (28 fixed D1-D3 compositions): number of UNSEEN value pairs among the 10 D1-D5 pairs, shown as 0 / 1 / 2 / 3 / >=4
  single    number of unseen single values (0 for ~98 % of held-out records; flagged separately)
Per (run, record) = mean over the record's target frames of its risk object:
  riou      record Risk-IoU from the run's dump (capability.per_record)
  logit     mean pre-sigmoid score over 8 steps; gate a_o; gate_top1 (risk object has the largest gate in the frame)
  p_h       linear probe on h (LSTM state, before the gate): logistic regression risk vs non-risk objects, fitted on the run's TRAINED test
            records, applied to the record -> does the object branch encode "risky" for this scenario?
  p_x       same probe on x (after gate + out_layer, what the score head reads)
  nov_h / nov_x  novelty = log2( mean cosine distance to the 10 nearest objects (any object) of trained-composition scenes from other
            events / the median of that quantity over trained risk objects )  (0 = as familiar as a typical trained risk object)
  cka       linear CKA of x between the run and Full-64 seed 0 on the same objects, per coverage group (representation agreement)
Diagnosis per held-out record (run-level thresholds from the trained reference):
  encoded & passed   p_h high, gate not suppressed, still low score   -> head / calibration
  encoded, gated out p_h high, gate below the trained 25th percentile
  not encoded        p_h below the trained risk objects' 25th percentile
Statistics: group means with event-cluster bootstrap; slope per unseen pair with run fixed effects, SE clustered by event.
    python rep_analyze.py   -> out/d3h/rep/analysis.json, records.csv"""
import glob
import itertools
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from capability import P1, per_record
from diversity import OUT

RD = os.path.join(OUT, 'd3h', 'rep')
SP = '/media/hcis-s25/data/wang/RiskBench/subset_probe_mcr'
C5 = ['type', 'behaviour', 'junction', 'onset', 'dur']
KL = ['0', '1', '2', '3', '>=4']
rng = np.random.default_rng(0)


def load_records():
    rec = pd.read_parquet(os.path.join(OUT, 'bpt', 'records.parquet'))
    rec['c3'] = rec.type + '|' + rec.behaviour + '|' + rec.junction
    return rec


def coverage(run, rec, HO):
    tr = rec[(rec.cs_split == 'train') & rec.variant.isin(set(os.listdir(os.path.join(SP, re.sub(r'_t\d+$', '', run), 'train'))))]
    single = {(i, x) for i in range(5) for x in tr[C5[i]].unique()}
    pair = {(i, j, a, b) for i, j in itertools.combinations(range(5), 2) for a, b in zip(tr[C5[i]], tr[C5[j]])}
    c3 = set(tr.c3)
    te = rec[rec.cs_split == 'test'].copy()
    te['trained'] = te.c3.isin(c3)
    te['held'] = te.c3.isin(HO)
    te['single'] = [sum((i, r[C5[i]]) not in single for i in range(5)) for _, r in te.iterrows()]
    te['unseen_pairs'] = [sum((i, j, r[C5[i]], r[C5[j]]) not in pair for i, j in itertools.combinations(range(5), 2)) for _, r in te.iterrows()]
    te['k'] = np.where(te.held, te.unseen_pairs.clip(upper=4).astype(int).astype(str).str.replace('4', '>=4'), np.where(te.trained, 'trained', 'other'))
    return te[['variant', 'obj', 'event', 'c3', 'trained', 'held', 'single', 'unseen_pairs', 'k'] + C5]


def cos_knn(A, B, k=10, same=None):
    A = A / np.linalg.norm(A, axis=1, keepdims=True).clip(1e-6)
    B = B / np.linalg.norm(B, axis=1, keepdims=True).clip(1e-6)
    D = 1 - A @ B.T
    if same is not None:
        D[same] = np.inf
    return np.sort(D, axis=1)[:, :k].mean(1)


def cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def run_one(run, rec, HO, ref=None):
    d = pd.read_parquet(os.path.join(RD, run + '.parquet'))
    z = np.load(os.path.join(RD, run + '.npz'))
    H, X = z['h'].astype(np.float32), z['x'].astype(np.float32)
    d['row'] = np.arange(len(d))
    d['logit'] = d[['l%d' % q for q in range(8)]].mean(1)
    cov = coverage(run, rec, HO).rename(columns={'obj': 'obj_id'})
    d = d.merge(cov[['variant', 'obj_id', 'event', 'k', 'trained', 'held', 'single', 'unseen_pairs']], on=['variant', 'obj_id'], how='left')
    ev_of = dict(zip(rec.variant, rec.event))
    d['event'] = d.variant.map(ev_of)
    # gate rank within frame
    d['gate_top1'] = (d.groupby(['variant', 'frame']).gate.transform('max') <= d.gate + 1e-12).astype(int)
    ref_obj = d[d.variant.isin(set(cov.loc[cov.trained, 'variant']))]           # all objects of trained-composition scenes
    lab = (ref_obj.risk == 1).astype(int).to_numpy()
    out = {}
    if len(set(lab)) < 2 or not (d.trained == True).any():
        print('  %s: no trained reference objects, skipped' % run)
        return None, out
    for nm, F in (('h', H), ('x', X)):
        mu, sd = F[ref_obj.row].mean(0), F[ref_obj.row].std(0) + 1e-6
        clf = LogisticRegression(max_iter=2000, C=0.1, class_weight='balanced').fit((F[ref_obj.row] - mu) / sd, lab)
        d['p_' + nm] = clf.predict_proba((F - mu) / sd)[:, 1]
        # novelty vs trained risk objects of OTHER events
        tr = ref_obj                                                         # every object of trained-composition scenes (input familiarity)
        rk = d[d.risk == 1]
        same = rk.event.to_numpy()[:, None] == tr.event.to_numpy()[None, :]
        nv = cos_knn(F[rk.row], F[tr.row], same=same)
        base = np.median(nv[rk.trained.to_numpy() == True])
        d.loc[rk.index, 'nov_' + nm] = np.log2(nv / base)                     # 0 = as close to trained data as a typical trained risk object
    rk = d[(d.risk == 1) & (d.matched == 1)]
    # record level
    g = rk.groupby(['variant', 'obj_id'])
    R = g.agg(event=('event', 'first'), k=('k', 'first'), trained=('trained', 'first'), held=('held', 'first'), single=('single', 'first'),
              unseen_pairs=('unseen_pairs', 'first'), logit=('logit', 'mean'), smax=('smax', 'mean'), gate=('gate', 'mean'), gate_top1=('gate_top1', 'mean'),
              p_h=('p_h', 'mean'), p_x=('p_x', 'mean'), nov_h=('nov_h', 'mean'), nov_x=('nov_x', 'mean'), n_obj=('n_obj', 'mean')).reset_index()
    fs = sorted(glob.glob(os.path.join(P1, 'rows_detd3_%s_test' % run, 'chunk_*.parquet')))
    m, _, _ = per_record(pd.concat([pd.read_parquet(f) for f in fs]), lambda f: int(f) / 20.0)
    m = m.reset_index()[['variant', 'obj_id', 'riou', 'cov', 'ba', 'tc', 'tv']]
    m['obj_id'] = m.obj_id.astype(int)
    R = R.merge(m, on=['variant', 'obj_id'], how='left')
    tref = R[R.trained == True]
    q = lambda c: float(tref[c].quantile(0.25))
    R['diag'] = np.where(R.p_h < q('p_h'), 'not encoded', np.where(R.gate < q('gate'), 'encoded, gated out', np.where(R.riou < 0.5, 'encoded & passed, low score', 'ok')))
    R['run'] = run
    if ref is not None:                                                          # CKA vs Full-64 seed 0 on the same risk objects
        rx = ref[1]
        j = rk.merge(ref[0][['variant', 'frame', 'slot', 'row']].rename(columns={'row': 'rrow'}), on=['variant', 'frame', 'slot'])
        out['cka'] = {kk: cka(X[gg.row], rx[gg.rrow]) for kk, gg in j.groupby('k') if len(gg) >= 30}
    out['probe_auc_ref'] = None
    return R, out


def boot(df, col, n=500):
    ev = df.event.unique()
    g = {e: x[col].to_numpy() for e, x in df.groupby('event')}
    s = [np.nanmean(np.concatenate([g[e] for e in rng.choice(ev, len(ev))])) for _ in range(n)]
    return [float(np.nanpercentile(s, 2.5)), float(np.nanpercentile(s, 97.5))]


def slope(R, col):
    """col ~ unseen_pairs + run FE on held-out records, event-cluster bootstrap"""
    h = R[R.held == True].dropna(subset=[col])
    if h.event.nunique() < 3 or h.unseen_pairs.nunique() < 2:
        return dict(beta=None, ci=None, n=int(len(h)))
    def b(x):
        y = x[col] - x.groupby('run')[col].transform('mean')
        u = x.unseen_pairs - x.groupby('run').unseen_pairs.transform('mean')
        return float((u * y).sum() / max((u * u).sum(), 1e-9))
    ev = h.event.unique(); g = {e: x for e, x in h.groupby('event')}
    bs = [b(pd.concat([g[e] for e in rng.choice(ev, len(ev))])) for _ in range(300)]
    return dict(beta=b(h), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=int(len(h)))


def main():
    rec = load_records()
    HO = set(json.load(open(os.path.join(OUT, 'd3h', 'summary.json')))['holdout']['fixed'])
    runs = sorted(os.path.basename(f)[:-8] for f in glob.glob(os.path.join(RD, '*.parquet')) if not f.endswith('records.parquet'))
    ref = None
    if 'D3_FULL_N64' in runs:
        rd = pd.read_parquet(os.path.join(RD, 'D3_FULL_N64.parquet')); rd['row'] = np.arange(len(rd))
        ref = (rd, np.load(os.path.join(RD, 'D3_FULL_N64.npz'))['x'].astype(np.float32))
    Rs, extra = [], {}
    for r in runs:
        R, o = run_one(r, rec, HO, ref)
        if R is None:
            continue
        Rs.append(R); extra[r] = o
        print(r, len(R), R.groupby('k').riou.mean().round(3).to_dict(), flush=True)
    R = pd.concat(Rs, ignore_index=True)
    R['family'] = np.where(R.run.str.startswith('D3T'), 'D3T', 'D3')
    R.to_csv(os.path.join(RD, 'records.csv'), index=False)
    MET = ['riou', 'cov', 'ba', 'tc', 'tv', 'logit', 'gate', 'gate_top1', 'p_h', 'p_x', 'nov_h', 'nov_x']
    groups = ['trained'] + KL
    tab = {}
    for fam in ('all', 'D3', 'D3T'):
        z = R if fam == 'all' else R[R.family == fam]
        tab[fam] = []
        for kk in groups:
            g = z[z.k == kk]
            if not len(g):
                continue
            row = dict(k=kk, n=int(len(g)), records=int(g[['variant', 'obj_id']].drop_duplicates().shape[0]), events=int(g.event.nunique()), runs=int(g.run.nunique()))
            for c in MET:
                row[c] = float(g[c].mean()); row[c + '_ci'] = boot(g, c)
            row['diag'] = g.diag.value_counts(normalize=True).round(4).to_dict()
            tab[fam].append(row)
    sl = {c: slope(R, c) for c in MET}
    single = {s: dict(n=int(len(g)), riou=float(g.riou.mean()), p_h=float(g.p_h.mean()), nov_h=float(g.nov_h.mean())) for s, g in R[R.held == True].groupby('single')}
    # which representation quantity tracks held-out Risk-IoU (within run: centred)
    h = R[R.held == True].copy()
    corr = {}
    for c in ['logit', 'gate', 'gate_top1', 'p_h', 'p_x', 'nov_h', 'nov_x']:
        a = h[c] - h.groupby('run')[c].transform('mean'); b = h.riou - h.groupby('run').riou.transform('mean')
        corr[c] = float(pd.Series(a).corr(pd.Series(b), method='spearman'))
    ck = {}
    for r, o in extra.items():
        for kk, v in (o.get('cka') or {}).items():
            ck.setdefault(kk, []).append(v)
    out = dict(runs=runs, n_runs=len(runs), groups=tab, slope_per_unseen_pair=sl, single=single, within_run_corr_riou=corr,
               cka_vs_full64={kk: dict(mean=float(np.mean(v)), sd=float(np.std(v)), n=len(v)) for kk, v in ck.items()},
               definition=dict(dims=C5, k='held-out records: number of unseen value pairs among the 10 D1-D5 pairs (4 = 4 or more)', reference='trained = composition in the run training'))
    json.dump(out, open(os.path.join(RD, 'analysis.json'), 'w'), indent=1, default=float)
    for row in tab['all']:
        print('%-8s n %5d  riou %.3f  p_h %.2f  p_x %.2f  gate %.3f top1 %.2f  nov_h %.2f nov_x %.2f  %s' % (row['k'], row['n'], row['riou'], row['p_h'], row['p_x'], row['gate'], row['gate_top1'], row['nov_h'], row['nov_x'], row['diag']))
    print('slopes', {c: v['beta'] and round(v['beta'], 4) for c, v in sl.items()})
    print('within-run corr with riou', {c: round(v, 2) for c, v in corr.items()})
    print('CKA', out['cka_vs_full64'])


if __name__ == '__main__':
    main()
