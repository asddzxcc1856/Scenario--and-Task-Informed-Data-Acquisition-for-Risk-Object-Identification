"""Analysis of out/vea/<run>.parquet (vea.py): what averages hide.  user 11-29.
 1 per model: mean tube IoU (the average view) next to the DISTRIBUTION of how the prediction is produced: shares of attribution (own / other / ring / background),
   own-box enrichment (own share / own-box area), counterfactual reliance (share of objects whose logit drops >= 1 when geometry / vision / own cells / background is removed)
 2 attribution pattern per object (object-focused / background-focused / context-focused / dispersed) and the success rate inside each pattern
 3 paired round change (same objects, same method): objects improved / worsened / unchanged vs the mean change, by composition, box-size tercile and pattern
 4 held-out vs seen compositions
Pattern rule (fixed before looking): own share >= .5 -> object; else bg >= .4 -> background; else other+ring >= .3 -> context; else dispersed.  Success = tube IoU >= .5.
    python vea_analyze.py   -> prints tables, out/vea/summary.json"""
import json, os, sys, glob
import numpy as np, pandas as pd
sys.argv = sys.argv[:1]
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'vea') + '/'
HO = set(json.load(open(O + 'comp_map.json'))['held_out'])
D = {os.path.basename(f)[:-8]: pd.read_parquet(f) for f in glob.glob(O + '*.parquet')}
def pat(r):
    if r.own >= .5: return 'object'
    if r.bg >= .4: return 'background'
    if r.other + r.ring >= .3: return 'context'
    return 'dispersed'
for k, d in D.items():
    d['ok'] = d.tube_iou >= .5; d['ho'] = d.comp.isin(HO); d['enrich'] = d.own / d.own_area.clip(lower=1 / 640)
    d['pat'] = d.apply(pat, axis=1); d['key'] = d.variant + '|' + d.obj.astype(str) + '|' + d.i.astype(str)
def model_row(k, d):
    return dict(model=k, n=len(d), tube_iou=d.tube_iou.mean(), success=d.ok.mean(), ho_success=d[d.ho].ok.mean(), seen_success=d[~d.ho].ok.mean(),
                own=d.own.mean(), bg=d.bg.mean(), enrich_med=d.enrich.median(), conc=d.conc_top5.mean(),
                rely_geo=(d.d_geo <= -1).mean(), rely_vis=(d.d_vis <= -1).mean(), rely_own=(d.d_own <= -1).mean(), rely_bg=(d.d_bg <= -1).mean(),
                **{'pat_' + p: (d.pat == p).mean() for p in ('object', 'background', 'context', 'dispersed')})
T = pd.DataFrame([model_row(k, d) for k, d in sorted(D.items())]).set_index('model')
pd.set_option('display.width', 250); pd.set_option('display.float_format', lambda x: '%.3f' % x)
print('== 1 per model (n objects per model = %d)' % T.n.iloc[0]); print(T.drop(columns='n').to_string())
allp = pd.concat([d.assign(model=k) for k, d in D.items()])
print('\n== 2 success rate inside each attribution pattern (all models pooled; n)')
g = allp.groupby('pat').ok.agg(['mean', 'size']); print(g.to_string())
print('\n== 2b success by own-box size tercile x pattern')
allp['size'] = pd.qcut(allp.own_area, 3, labels=['small', 'mid', 'large'])
print(allp.pivot_table(index='size', columns='pat', values='ok', aggfunc='mean').to_string())
S = {}
def pair(a, b):
    if a not in D or b not in D: return
    x = D[a].set_index('key'); y = D[b].set_index('key'); ix = x.index.intersection(y.index)
    x, y = x.loc[ix], y.loc[ix]; dd = y.tube_iou - x.tube_iou
    r = dict(a=a, b=b, n=len(ix), mean_change=dd.mean(), improved=(dd > .1).mean(), worsened=(dd < -.1).mean(), unchanged=(dd.abs() <= .1).mean(),
             d_own_attr=(y.own - x.own).mean(), d_enrich=(y.enrich - x.enrich).mean(), d_rely_geo=((y.d_geo <= -1).mean() - (x.d_geo <= -1).mean()),
             d_rely_bg=((y.d_bg <= -1).mean() - (x.d_bg <= -1).mean()))
    c = pd.DataFrame({'c': x.comp, 'ho': x.ho, 'dd': dd}).groupby('c').dd.mean()
    r.update(comps_improved=int((c > .02).sum()), comps_worsened=int((c < -.02).sum()), comps=len(c), best=c.sort_values().tail(2).round(2).to_dict(), worst=c.sort_values().head(2).round(2).to_dict())
    r['ho_change'] = float(dd[x.ho].mean()); r['seen_change'] = float(dd[~x.ho].mean())
    sz = pd.qcut(x.own_area, 3, labels=['small', 'mid', 'large']); r['by_size'] = dd.groupby(sz).mean().round(3).to_dict()
    r['by_pattern_before'] = dd.groupby(x.pat).mean().round(3).to_dict()
    S[a + ' -> ' + b] = r
    return r
M = ['RAND', 'UNC', 'LOSS', 'GRAD', 'KCG', 'HERD']
for m in M:
    pair('SEL_%s_iso_s0' % m, 'SEL2N_%s_iso_s0' % m); pair('SEL2N_%s_iso_s0' % m, 'SEL2NV_%s_iso_s0' % m); pair('SEL_%s_base_s0' % m, 'SEL_%s_iso_s0' % m)
print('\n== 3 paired changes (same objects): mean vs how many objects really changed')
for k, r in S.items():
    print('%s  n=%d  mean %+.3f | improved %.0f%% worsened %.0f%% unchanged %.0f%% | comps improved %d / worsened %d of %d | HO %+.3f seen %+.3f | by size %s | d_own_attr %+.3f d_rely_geo %+.3f d_rely_bg %+.3f' % (
        k, r['n'], r['mean_change'], 100 * r['improved'], 100 * r['worsened'], 100 * r['unchanged'], r['comps_improved'], r['comps_worsened'], r['comps'], r['ho_change'], r['seen_change'], r['by_size'], r['d_own_attr'], r['d_rely_geo'], r['d_rely_bg']))
json.dump(dict(models=T.reset_index().to_dict('records'), pairs=list(S.values())), open(O + 'summary.json', 'w'), indent=1, default=float)
