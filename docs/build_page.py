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


rows = ''
for r in R['rows']:
    if '100' in r['riou']:
        rows += '<tr class="ref"><td>%s</td><td>%s</td><td colspan="3">%s</td><td colspan="3">%s</td></tr>\n' % (
            html.escape(r['method']), html.escape(r['level']), cell(r['riou']['100'])[4:-5] if r['riou']['100'] is not None else '<span class="pend">pending</span>', '{:,}'.format(r['windows']['100']))
        continue
    cls = ' class="ours"' if r['level'] == 'Ours' else ''
    rows += '<tr%s><td>%s</td><td>%s</td>%s</tr>\n' % (cls, html.escape(r['method']), html.escape(r['level']),
            ''.join(cell(r['riou'][k]) for k in ('10', '20', '30')) + ''.join(cell(r['windows'][k]) for k in ('10', '20', '30')))
demos = ''.join('<figure><img src="assets/%s" alt="demo" loading="lazy"><figcaption>%s</figcaption></figure>' % (d['file'], html.escape(d['caption'])) for d in R['demos'])
pdf_btn = '<a class="btn" href="paper/latest.pdf">Paper (PDF)</a>' if os.path.exists(pdf) else '<span class="btn off">Paper (PDF): not built yet</span>'
page = open(os.path.join(H, 'template.html')).read()
for k, v in {'{{ROWS}}': rows, '{{DEMOS}}': demos, '{{PDF}}': pdf_btn, '{{UPDATED}}': R['updated'], '{{STATUS}}': html.escape(R['status'])}.items():
    page = page.replace(k, v)
open(os.path.join(H, 'index.html'), 'w').write(page)
print('index.html written; updated', R['updated'])
