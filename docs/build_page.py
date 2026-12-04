"""Renders index.html from data/results.json.  Re-run after every update of the results:  python build_page.py
Numbers that are null are shown as 'pending'; nothing is invented.  The GitHub Pages site is just this folder."""
import json, os, html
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
def f(v):
    return '<td class="pend">pending</td>' if v is None else '<td>%.3f</td>' % v
s1 = R['stage1']
res = '<section><h2>Stage 1: shared initial set</h2><p>One random 10%% of the training frames (%s frames), identical for every method, trained once from the pretrained encoder. All Stage-2 runs start from this model.</p>' % '{:,}'.format(s1['frames'])
res += '<div class="tw"><table><thead><tr><th>Model</th><th>Risk-IoU (test)</th><th>Risk-IoU (validation)</th></tr></thead><tbody><tr><td>Random 10%% (%s)</td>%s%s</tr></tbody></table></div></section>' % (s1['run'], f(s1['test']), f(s1['val']))
res += '<section><h2>Stage 2: method-specific acquisition</h2><p>From the Stage-1 model each method selects the next 10% of the frames (round 1, 20% in total) and trains continually, then selects another 10% with the new model (round 2, 30% in total). Risk-IoU is higher-is-better; single seed.</p>'
res += '<div class="tw"><table><thead><tr><th rowspan="2">Method</th><th rowspan="2">Implementation status</th><th colspan="2">Test</th><th colspan="2">Validation</th></tr><tr><th>20%</th><th>30%</th><th>20%</th><th>30%</th></tr></thead><tbody>'
for r in R['stage2']:
    res += '<tr><td>%s</td><td>%s</td>%s%s%s%s</tr>' % (html.escape(r['method']), html.escape(r['level']), f(r['test']['20']), f(r['test']['30']), f(r['val']['20']), f(r['val']['30']))
for r in R['rows']:
    res += '<tr class="%s"><td>%s</td><td>%s</td><td colspan="4"><span class="pend">pending</span></td></tr>' % ('ours' if r['level'] == 'Ours' else 'ref', html.escape(r['method']), html.escape(r['level']))
res += '</tbody></table></div><p class="todo" style="font-size:14px">Mean over seeds with standard deviation will replace the single-seed numbers. Subset Selection is not yet run.</p></section>'
page = open(os.path.join(H, 'template.html')).read()
page = page.replace('{{RESULTS}}', res)
for k, v in {'{{DEMOS}}': demos, '{{PDF}}': pdf_btn, '{{UPDATED}}': R['updated'], '{{STATUS}}': html.escape(R['status'])}.items():
    page = page.replace(k, v)
open(os.path.join(H, 'index.html'), 'w').write(page)
print('index.html written; updated', R['updated'])
