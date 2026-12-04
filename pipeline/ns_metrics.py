"""Risk-IoU on the new-setting test (rows_ns_vj_<run>_test).  Same convention as cc_status.metrics: per (variant, object) mean of risk_iou over the
risk windows (a missed GT object counts 0 in the rows), then per variant (mean over its objects), then mean over test variants = 'riou'.
Also by interaction type and the non-interactive false-alarm volume (mean predicted tube volume per variant)."""
import glob, os, sys, json
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from capability import P1
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'newsplit')


def rows(out, cols):
    d = os.path.join(P1, out)
    if not os.path.exists(os.path.join(d, 'done')):
        return None
    return pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(os.path.join(d, 'chunk_*.parquet')))])


def metrics(run, suffix=''):
    x = rows('rows_ns_vj_%s_test' % run + suffix, ['variant', 'obj_id', 'risk', 'risk_iou', 'iou', 'covered', 'tc', 'ba', 'pred_vol'])
    y = rows('rows_ns_vjni_%s_test' % run + suffix, ['variant', 'pred_vol'])
    if x is None:
        return None
    o = x[x.risk == 1].groupby(['variant', 'obj_id']).risk_iou.mean().reset_index()
    v = o.groupby('variant').risk_iou.mean()
    pool = {r['name']: r['type'] for r in json.load(open(O + '/pool.json'))}
    t = v.rename_axis('variant').reset_index()
    t['type'] = t.variant.map(pool)
    out = dict(run=run, riou=float(v.mean()), n_variants=int(len(v)), n_objects=int(len(o)),
               by_type={k: float(g.risk_iou.mean()) for k, g in t.groupby('type')})
    # CRTP-paper metrics (Coverage, Tube Volume, TC, BA, Risk-IoU) per scenario type; same convention: mean over windows per object, over objects per scenario, over scenarios per type.
    # TV = mean predicted risky steps (0-8) per window, i.e. not on the scale of the paper's TV.  Non-interactive scenarios have no risk object: only the false-alarm tube volume is defined.
    cols = ['risk_iou', 'iou', 'covered', 'tc', 'ba', 'pred_vol']
    r = x[x.risk == 1].groupby(['variant', 'obj_id'])[cols].mean().reset_index().groupby('variant')[cols].mean()
    r['type'] = r.index.map(pool)
    ty = {}
    for k, g in r.groupby('type'):
        ty[k] = dict(n=int(len(g)), coverage=float(g.covered.mean()), tv=float(g.pred_vol.mean()), tc=float(g.tc.mean()), ba=float(g.ba.mean()), riou=float(g.risk_iou.mean()), iou=float(g.iou.mean()))
    if y is not None:
        fa = y.groupby('variant').pred_vol.mean()
        ty['non-interactive'] = dict(n=int(len(fa)), tv=float(fa.mean()))
    out['types'] = ty
    if y is not None:
        out['fa_pred_vol'] = float(y.groupby('variant').pred_vol.mean().mean())
    return out


if __name__ == '__main__':
    print(json.dumps(metrics(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ''), indent=1))
