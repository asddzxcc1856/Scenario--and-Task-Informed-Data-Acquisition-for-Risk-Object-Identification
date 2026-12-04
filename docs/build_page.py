"""Renders index.html from data/results.json.  Re-run after every update of the results:  python build_page.py
Numbers that are null are shown as 'pending'; nothing is invented.  The GitHub Pages site is just this folder."""
import json, os, html, re
H = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(H, 'data', 'results.json')))
src_pdf = os.path.join(H, '..', 'paper', 'pdf', 'latest.pdf')      # the site (docs/) must be self-contained for GitHub Pages: copy the newest preview PDF next to the page
pdf = os.path.join(H, 'paper', 'latest.pdf')
if os.path.exists(src_pdf):
    os.makedirs(os.path.dirname(pdf), exist_ok=True)
    import shutil
    shutil.copyfile(src_pdf, pdf)


def cell(v, fmt='%.3f'):
    return '<td class="pend">pending</td>' if v is None else '<td>%s</td>' % (fmt % v if isinstance(v, float) else '{:,}'.format(v))


demos = ''.join('<figure><img src="assets/%s" alt="demo" loading="lazy"><figcaption>%s</figcaption></figure>' % (d['file'], html.escape(d['caption'])) for d in R['demos'])
pdf_btn = '<a class="btn" href="paper/latest.pdf">Paper (PDF)</a>' if os.path.exists(pdf) else '<span class="btn off">Paper (PDF): not built yet</span>'
AG = R.get('agg')
TY = [('collision', 'Collision'), ('interactive', 'Interactive'), ('obstacle', 'Obstacle'), ('non-interactive', 'Non-interactive')]
MN = [('coverage', 'Coverage &uarr;'), ('tv', 'TV &darr;'), ('tc', 'TC &uarr;'), ('ba', 'BA &uarr;'), ('riou', 'Risk-IoU &uarr;')]


def ms(s, d=3):
    if not s or s['n'] == 0:
        return '<td class="pend">pending</td>'
    return '<td>%s%s <span class="n">(n=%d)</span></td>' % (('%.*f' % (d, s['mean'])), (' &plusmn; %.*f' % (d, s['std'])) if s['std'] is not None else '', s['n'])


nseed = len(AG['seeds']) if AG else 0
res = '<section><h2>Stage 1: first round (10%% of the frames)</h2><p>The first round compares two ways of choosing the initial 10%%: <b>random</b> selection and <b>Scenario Condition Compositions (SCC)</b> selection (ISO 34504 compositions of risk-object type, behaviour and junction, equal share per composition). Each is trained once from the pretrained encoder for every seed. The Stage-2 runs of the baselines start from the random model, those of our method from the composition model. Entries are mean &plusmn; sample standard deviation over finished seeds (n = seeds finished, target %d).</p>' % nseed
res += '<div class="tw"><table><thead><tr><th>First-round selection</th><th>Risk-IoU (test)</th><th>Risk-IoU (validation)</th></tr></thead><tbody><tr><td>Random 10%%</td>%s%s</tr><tr class="ours"><td>SCC 10%%</td>%s%s</tr></tbody></table></div></section>' % (ms(AG['stage1']['test']), ms(AG['stage1']['val']), ms(AG['stage1_scc']['test']), ms(AG['stage1_scc']['val']))
res += '<section><h2>Stage 2: method-specific acquisition (all scenario types)</h2><p>From the Stage-1 model each method selects the next 10% of the frames (round 1, 20% in total) and trains continually, then selects another 10% with the new model (round 2, 30% in total).</p>'
res += '<div class="tw"><table><thead><tr><th rowspan="2">Method</th><th rowspan="2">Implementation status</th><th colspan="2">Test</th><th colspan="2">Validation</th></tr><tr><th>20%</th><th>30%</th><th>20%</th><th>30%</th></tr></thead><tbody>'
for r in R['stage2']:
    n = r['method']
    res += '<tr%s><td>%s</td><td>%s</td>%s%s%s%s</tr>' % (' class="ours"' if r['level'].startswith('Ours') else '', html.escape(n), html.escape(r['level']), ms(AG['stage2'][n]['test']['20']), ms(AG['stage2'][n]['test']['30']), ms(AG['stage2'][n]['val']['20']), ms(AG['stage2'][n]['val']['30']))
for r in R['rows']:
    res += '<tr class="%s"><td>%s</td><td>%s</td><td colspan="4"><span class="pend">pending</span></td></tr>' % ('ours' if r['level'].startswith('Ours') else 'ref', html.escape(r['method']), html.escape(r['level']))
res += '</tbody></table></div>'
for sp in ('test', 'val'):
    if os.path.exists(os.path.join(H, 'assets', 'bars_%s.png' % sp)):
        res += '<figure><img src="assets/bars_%s.png" alt="Risk-IoU bars (%s)" loading="lazy"><figcaption>Risk-IoU (%s): bar = mean over seeds, error bar = standard deviation, dots = individual seeds, dashed line = Stage 1.</figcaption></figure>' % (sp, sp, sp)
if os.path.exists(os.path.join(H, 'assets', 'budget_curves.png')):
    res += '<figure><img src="assets/budget_curves.png" alt="Risk-IoU versus data budget" loading="lazy"><figcaption>Risk-IoU at 10%, 20% and 30% of the training frames (mean and standard deviation over finished seeds) against models trained on 100% of the data: dash-dotted = 22,500 updates (as many cumulative updates as the 30% runs), dotted = 7,500 updates. Left column: continued from the random round-1 model; right column: continued from the SCC round-1 model.</figcaption></figure>'
res += '</section>'
res += '<section><h2>Results by scenario type (test maps)</h2><p>The four RiskBench scenario types, with the metrics of the CRTP paper: Coverage (share of ground-truth risk objects whose risk interval is fully covered), Tube Volume (TV, lower = tighter), Temporal Consistency (TC), Boundary Alignment (BA) and Risk-IoU. Per object the metric is averaged over windows, then over the objects of a scenario, then over the scenarios of the type, then over seeds (mean &plusmn; std). <b>Our TV is the mean number of predicted risky steps per window (0-8), not on the scale of the paper&rsquo;s TV, so absolute TV values are not comparable with the paper.</b> Non-interactive scenarios contain no risk object, so only the false-alarm tube volume (lower = fewer false alarms) is defined for them.</p>'
for key, name in TY:
    mets = [('tv', 'False-alarm TV &darr;')] if key == 'non-interactive' else MN
    n1 = AG['stage1_types']['test'][key]
    res += '<h3>%s</h3><div class="tw"><table><thead><tr><th rowspan="2">Method</th>%s</tr><tr>%s</tr></thead><tbody>' % (name, ''.join('<th colspan="2">%s</th>' % m[1] for m in mets), ''.join('<th>20%</th><th>30%</th>' for _ in mets))
    res += '<tr class="ref"><td>Round 1: Random 10%%</td>%s</tr><tr class="ref"><td>Round 1: SCC 10%%</td>%s</tr>' % (''.join('<td colspan="2" style="text-align:center">%s</td>' % re.sub(r'^<td[^>]*>|</td>$', '', ms(n1[m[0]])) for m in mets), ''.join('<td colspan="2" style="text-align:center">%s</td>' % re.sub(r'^<td[^>]*>|</td>$', '', ms(AG['stage1_scc_types']['test'][key][m[0]])) for m in mets))
    for r in R['stage2']:
        t = AG['types']['test'][key][r['method']]
        res += '<tr%s><td>%s</td>%s</tr>' % (' class="ours"' if r['level'].startswith('Ours') else '', html.escape(r['method']), ''.join(ms(t['20'][m[0]]) + ms(t['30'][m[0]]) for m in mets))
    res += '</tbody></table></div>'
res += '<p class="todo" style="font-size:14px">Subset Selection is not yet run. Our method is not yet evaluated.</p></section>'
# ---- which scenarios does each strategy select (ns_topk_viz.py)
tk = os.path.join(H, 'data', 'topk_table.json')
if os.path.exists(tk) and os.path.exists(os.path.join(H, 'assets', 'topk_types.png')):
    T = json.load(open(tk))
    res += '<section><h2>Which scenarios does each strategy select?</h2><p>For every strategy, the scenarios it added in round 1 (10%% &rarr; 20%%) and round 2 (20%% &rarr; 30%%), shown for seed %d, against the training pool. &ldquo;none or untagged&rdquo; is a scenario without a risk object or without an ISO risk-object type tag.</p>' % T['seed']
    for f, cap in (('topk_types.png', 'Scenario type of the added frames.'), ('topk_objects.png', 'Risk-object type of the added frames (heatmap, darker = larger share).'), ('topk_length.png', 'Length and number of the added scenarios.')):
        res += '<figure><img src="assets/%s" alt="%s" loading="lazy"><figcaption>%s</figcaption></figure>' % (f, cap, cap)
    res += '<h3>Most-selected compositions (share of the added frames)</h3><div class="tw"><table><thead><tr><th>Strategy</th><th>Top 5 scenario condition compositions (risk object | behaviour | junction)</th></tr></thead><tbody>'
    pool_row = ', '.join('%s (%.0f%%)' % (x['c'].replace('|', ' | '), 100 * x['share']) for x in T['table']['_pool'])
    res += '<tr class="ref"><td>Training pool</td><td style="text-align:left;white-space:normal">%s</td></tr>' % html.escape(pool_row)
    for k, v in T['table'].items():
        if k == '_pool':
            continue
        res += '<tr><td>%s</td><td style="text-align:left;white-space:normal">%s</td></tr>' % (html.escape(k), html.escape(', '.join('%s (%.0f%%, %d scen.)' % (x['c'].replace('|', ' | '), 100 * x['share'], x['scenarios']) for x in v)))
    res += '</tbody></table></div></section>'
page = open(os.path.join(H, 'template.html')).read()
page = page.replace('{{RESULTS}}', res)
for k, v in {'{{DEMOS}}': demos, '{{PDF}}': pdf_btn, '{{UPDATED}}': R['updated'], '{{STATUS}}': html.escape(R['status'])}.items():
    page = page.replace(k, v)
open(os.path.join(H, 'index.html'), 'w').write(page)
print('index.html written; updated', R['updated'])
