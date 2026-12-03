"""Preview PDF of main.tex WITHOUT a TeX engine (none is installed on the build machine).
Parses the subset of LaTeX used in main.tex and lays it out with reportlab (single column); equations are rendered with matplotlib mathtext.
This is a progress-tracking preview, NOT the IEEEtran typesetting: fonts, numbering and layout differ from a real LaTeX build.
    /usr/bin/python3 build_pdf.py            -> pdf/<YYYY-MM-DD>_<n>.pdf and pdf/latest_preview.pdf (a build never overwrites an older dated file)
"""
import datetime, hashlib, os, re, shutil, sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageTemplate, Paragraph, Spacer, Table, TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, '.mathcache')
os.makedirs(CACHE, exist_ok=True)
plt.rcParams['mathtext.fontset'] = 'stix'
RED = '#C00000'

SRC = open(os.path.join(HERE, 'main.tex'), encoding='utf-8').read()
SRC = re.sub(r'(?m)(?<!\\)%.*$', '', SRC)
BIB = open(os.path.join(HERE, 'refs.bib'), encoding='utf-8').read()
STRINGS = {}
for _m in re.finditer(r'@STRING\{\s*(\w+)\s*=\s*"(.*?)"\s*\}', open(os.path.join(HERE, 'IEEEabrv.bib'), encoding='utf-8').read(), re.S):
    STRINGS[_m.group(1)] = _m.group(2)


# ------------------------------------------------------------------ helpers
def balanced(s, i):
    """s[i] == '{' -> (content, index after the closing brace)"""
    d = 0
    for j in range(i, len(s)):
        if s[j] == '{' and (j == 0 or s[j - 1] != '\\'):
            d += 1
        elif s[j] == '}' and (j == 0 or s[j - 1] != '\\'):
            d -= 1
            if d == 0:
                return s[i + 1:j], j + 1
    return s[i + 1:], len(s)


def grab(s, name, nargs=1):
    """find \\name{...}{...} -> list of (args, start, end)"""
    out = []
    for m in re.finditer(r'\\%s(?![A-Za-z])' % re.escape(name), s):
        i, args = m.end(), []
        for _ in range(nargs):
            while i < len(s) and s[i] in ' \n\t*':
                i += 1
            if i >= len(s) or s[i] != '{':
                break
            a, i = balanced(s, i)
            args.append(a)
        if len(args) == nargs:
            out.append((args, m.start(), i))
    return out


def sub_macro(s, name, fn, nargs=1):
    for args, a, b in reversed(grab(s, name, nargs)):
        s = s[:a] + fn(*args) + s[b:]
    return s


MATH_FIX = [(r'\riou', r'\mathrm{RIoU}'), (r'\win', r'\mathrm{win}'), (r'\tfrac', r'\frac'), (r'\bigl', ''), (r'\bigr', ''), (r'\Bigl', ''),
            (r'\Bigr', ''), (r'\Big', ''), (r'\big', ''), (r'\|', r'\Vert '), (r'\arg\max', r'\mathrm{arg\,max}'), (r'\!', ''), (r'\;', r'\ '),
            (r'\text', r'\mathrm'), (r'\emph', r'\mathit'), (r'\hat I', r'\hat{I}'), (r'\frac12', r'\frac{1}{2}')]


def math_img(expr, size=10.5):
    e = expr.strip()
    for a, b in MATH_FIX:
        e = e.replace(a, b)
    e = re.sub(r'\\hat\s+([A-Za-z])', r'\\hat{\1}', e)
    e = re.sub(r'\\mathcal\s*([A-Za-z])', r'\\mathcal{\1}', e)
    e = re.sub(r'\\le(?![A-Za-z])', r'\\leq', e)
    e = re.sub(r'\\ge(?![A-Za-z])', r'\\geq', e)
    e = re.sub(r'\\ne(?![A-Za-z])', r'\\neq', e)
    key = hashlib.md5((e + str(size)).encode()).hexdigest()
    path = os.path.join(CACHE, key + '.png')
    if not os.path.exists(path):
        fig = plt.figure(figsize=(0.01, 0.01))
        try:
            fig.text(0, 0, '$%s$' % e, fontsize=size)
            fig.savefig(path, dpi=300, bbox_inches='tight', pad_inches=0.02, transparent=True)
        except Exception:
            plt.close(fig)
            return None
        plt.close(fig)
    from PIL import Image as PI
    w, h = PI.open(path).size
    return path, w * 72.0 / 300, h * 72.0 / 300


CITES, LABELS = [], {}


def cite_num(k):
    if k not in CITES:
        CITES.append(k)
    return CITES.index(k) + 1


def esc(t):
    return t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def tex2rl(t):
    maths = []

    def keep(m):
        maths.append(m.group(1))
        return '\x00%d\x00' % (len(maths) - 1)
    t = re.sub(r'(?<!\\)\$(.+?)(?<!\\)\$', keep, t, flags=re.S)
    t = re.sub(r'\\IEEEPARstart\{(.)\}\{', lambda m: m.group(1) + '{', t)
    t = sub_macro(t, 'label', lambda x: '')
    t = sub_macro(t, 'cite', lambda k: '[' + ','.join(str(cite_num(x.strip())) for x in k.split(',')) + ']')
    t = sub_macro(t, 'ref', lambda k: LABELS.get(k, '?'))
    t = sub_macro(t, 'eqref', lambda k: '(' + LABELS.get(k, '?') + ')')
    t = sub_macro(t, 'todo', lambda x: '\x01' + x + '\x02')
    t = sub_macro(t, 'emph', lambda x: '\x03' + x + '\x04')
    t = sub_macro(t, 'textbf', lambda x: '\x05' + x + '\x06')
    t = sub_macro(t, 'texttt', lambda x: '\x07' + x + '\x08')
    t = sub_macro(t, 'textcolor', lambda c, x: '\x01' + x + '\x02', 2)
    t = sub_macro(t, 'paragraph', lambda x: '\x05' + x + '.\x06 ')
    t = re.sub(r'\\TBD', '\x01--\x02', t)
    t = t.replace('\\&', '\x09').replace('\\%', '%').replace('\\_', '_').replace('\\$', '$').replace('~', '\u00a0').replace('---', '\u2014').replace('--', '\u2013')
    t = t.replace('``', '\u201c').replace("''", '\u201d').replace('\\\\', ' ')
    t = re.sub(r'\\(?:large|small|centering|hline|noindent)\b', '', t)
    t = re.sub(r'\\[A-Za-z]+\*?', '', t)
    t = t.replace('{', '').replace('}', '')
    t = esc(t).replace('\x09', '&amp;')
    t = t.replace('\x01', '<font color="%s">[' % RED).replace('\x02', ']</font>').replace('\x03', '<i>').replace('\x04', '</i>')
    t = t.replace('\x05', '<b>').replace('\x06', '</b>').replace('\x07', '<font name="Courier" size="8.5">').replace('\x08', '</font>')

    def put(m):
        r = math_img(maths[int(m.group(1))])
        if not r:
            return '<i>%s</i>' % esc(maths[int(m.group(1))])
        p, w, h = r
        return '<img src="%s" width="%.1f" height="%.1f" valign="%.1f"/>' % (p, w, h, -h * 0.28)
    t = re.sub(r'\x00(\d+)\x00', put, t)
    return re.sub(r'[ \t]*\n[ \t]*', ' ', t).strip()


# ------------------------------------------------------------------ styles
S = lambda name, **kw: ParagraphStyle(name, fontName=kw.pop('fontName', 'Times-Roman'), **kw)
ST = {
    'title': S('title', fontName='Times-Bold', fontSize=17, leading=21, alignment=TA_CENTER, spaceAfter=6),
    'auth': S('auth', fontSize=10.5, leading=13, alignment=TA_CENTER, spaceAfter=10),
    'abs': S('abs', fontName='Times-Bold', fontSize=9.5, leading=12, alignment=TA_JUSTIFY, leftIndent=24, rightIndent=24, spaceAfter=6),
    'h1': S('h1', fontName='Times-Bold', fontSize=11.5, leading=14, spaceBefore=12, spaceAfter=4),
    'h2': S('h2', fontName='Times-BoldItalic', fontSize=10.5, leading=13, spaceBefore=8, spaceAfter=3),
    'p': S('p', fontSize=10, leading=12.6, alignment=TA_JUSTIFY, spaceAfter=5),
    'li': S('li', fontSize=10, leading=12.6, alignment=TA_JUSTIFY, leftIndent=16, bulletIndent=4, spaceAfter=2),
    'cap': S('cap', fontSize=8.5, leading=10.5, alignment=TA_CENTER, spaceAfter=3, spaceBefore=6),
    'cell': S('cell', fontSize=7.8, leading=9.4),
    'cellc': S('cellc', fontSize=7.8, leading=9.4, alignment=TA_CENTER),
    'bib': S('bib', fontSize=8.8, leading=10.8, leftIndent=18, firstLineIndent=-18, spaceAfter=2),
}
W = letter[0] - 2 * inch


def cellp(c, style='cell'):
    t = tex2rl(c)
    st = ST[style]
    if '<img' in t:
        st = ParagraphStyle(style + 'm', parent=st, leading=14)
    return Paragraph(t, st)


def table_flow(env, spec_cols):
    rows = [r for r in re.split(r'\\\\', env) if r.strip()]
    data, spans, rules, ri = [], [], [], 0
    for r in rows:
        for rule in re.findall(r'\\(toprule|midrule|bottomrule|cmidrule\([^)]*\)\{[^}]*\})', r):
            rules.append((rule.split('{')[0].split('(')[0], ri))
        r = re.sub(r'\\(toprule|midrule|bottomrule)', '', r)
        r = re.sub(r'\\cmidrule\([^)]*\)\{[^}]*\}', '', r)
        cells, ci, row = re.split(r'(?<!\\)&', r), 0, []
        for c in cells:
            c = c.strip()
            mc = re.match(r'\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$', c, re.S)
            mr = re.match(r'\\multirow\{(\d+)\}\{[^}]*\}\{(.*)\}$', c, re.S)
            if mc:
                n = int(mc.group(1)); row.append(cellp(mc.group(2), 'cellc')); spans.append(('SPAN', (ci, ri), (ci + n - 1, ri)))
                row += [''] * (n - 1); ci += n
            elif mr:
                n = int(mr.group(1)); row.append(cellp(mr.group(2))); spans.append(('SPAN', (ci, ri), (ci, ri + n - 1))); ci += 1
            else:
                row.append(cellp(c)); ci += 1
        data.append(row); ri += 1
    ncol = max(len(r) for r in data)
    for r in data:
        r += [''] * (ncol - len(r))
    def wt(col):
        best = 6
        for p in col:
            if hasattr(p, 'text'):
                txt = re.sub(r'<[^>]+>', '', p.text)
                best = max(best, min(len(txt), 40) * 0.6, max([len(w) for w in txt.split()] + [0]) * 1.15)
        return best
    lens = [wt(col) for col in zip(*data)]
    tot = float(sum(lens))
    cw = [W * l / tot for l in lens]
    t = Table(data, colWidths=cw, repeatRows=1)
    st = [('VALIGN', (0, 0), (-1, -1), 'MIDDLE'), ('LEFTPADDING', (0, 0), (-1, -1), 3), ('RIGHTPADDING', (0, 0), (-1, -1), 3), ('TOPPADDING', (0, 0), (-1, -1), 2), ('BOTTOMPADDING', (0, 0), (-1, -1), 2)] + spans
    for kind, r in rules:
        y = r - 1 if kind == 'midrule' else r
        if kind == 'toprule':
            st.append(('LINEABOVE', (0, 0), (-1, 0), 0.9, colors.black))
        elif kind == 'midrule' and 0 <= r - 1 < len(data):
            st.append(('LINEBELOW', (0, r - 1), (-1, r - 1), 0.5, colors.black))
        elif kind == 'bottomrule':
            st.append(('LINEBELOW', (0, len(data) - 1), (-1, len(data) - 1), 0.9, colors.black))
    t.setStyle(TableStyle(st))
    return t


def build_story():
    body = SRC[SRC.index('\\begin{document}') + len('\\begin{document}'):SRC.index('\\end{document}')]
    # number tables / equations first so \ref works
    tn = en = 0
    for m in re.finditer(r'\\begin\{(table\*?|equation)\}.*?\\end\{\1\}', body, re.S):
        lab = re.search(r'\\label\{([^}]*)\}', m.group(0))
        if m.group(1).startswith('table'):
            tn += 1
            if lab: LABELS[lab.group(1)] = ['I', 'II', 'III', 'IV', 'V', 'VI'][tn - 1]
        else:
            en += 1
            if lab: LABELS[lab.group(1)] = str(en)
    secn, subn, cur = 0, 0, ''
    for m in re.finditer(r'\\section\*?\{|\\subsection\{|\\label\{([^}]*)\}', body):
        g = m.group(0)
        if g.startswith('\\section'):
            if not g.startswith('\\section*'):
                secn += 1; subn = 0; cur = ['I','II','III','IV','V','VI','VII','VIII','IX','X'][secn - 1]
            else:
                cur = ''
        elif g.startswith('\\subsection'):
            subn += 1
            cur = ['I','II','III','IV','V','VI','VII','VIII','IX','X'][secn - 1] + '-' + chr(64 + subn)
        elif m.group(1) and m.group(1).startswith('sec:'):
            LABELS[m.group(1)] = cur
    story = []
    title = grab(SRC, 'title')[0][0][0]
    story.append(Paragraph(tex2rl(title).replace('\u00a0', ' '), ST['title']))
    story.append(Paragraph('<font color="%s">[Authors] [Affiliations]</font>' % RED, ST['auth']))
    ab = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', body, re.S).group(1)
    story.append(Paragraph('<i>Abstract</i>\u2014' + tex2rl(ab), ST['abs']))
    kw = re.search(r'\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}', body, re.S).group(1)
    story.append(Paragraph('<i>Index Terms</i>\u2014' + tex2rl(kw), ST['abs']))
    rest = body[body.index('\\end{IEEEkeywords}') + len('\\end{IEEEkeywords}'):]
    rest = rest[:rest.index('\\bibliographystyle')]
    pos, sec_i, sub_i = 0, 0, 0
    tok = re.compile(r'\\section\*?\{|\\subsection\{|\\begin\{(itemize|equation|table\*?)\}')
    chunks = []
    while True:
        m = tok.search(rest, pos)
        if not m:
            chunks.append(('text', rest[pos:])); break
        chunks.append(('text', rest[pos:m.start()]))
        if m.group(0).startswith('\\section') or m.group(0).startswith('\\subsection'):
            title, e = balanced(rest, m.end() - 1)
            kind = 'sec*' if m.group(0).startswith('\\section*') else 'sec' if m.group(0).startswith('\\section') else 'sub'
            chunks.append((kind, title)); pos = e
        else:
            env = m.group(1); e = rest.index('\\end{%s}' % env, m.end())
            chunks.append((env, rest[m.end():e])); pos = e + len('\\end{%s}' % env)
    romans = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X']
    for kind, c in chunks:
        if kind == 'sec' or kind == 'sec*':
            if kind == 'sec':
                sec_i += 1; sub_i = 0
                story.append(Paragraph('%s. %s' % (romans[sec_i - 1], tex2rl(c).upper()), ST['h1']))
            else:
                story.append(Paragraph(tex2rl(c).upper(), ST['h1']))
        elif kind == 'sub':
            sub_i += 1
            story.append(Paragraph('%s. %s' % (chr(64 + sub_i), tex2rl(c)), ST['h2']))
        elif kind == 'itemize':
            for it in [x for x in re.split(r'\\item', c)[1:]]:
                story.append(Paragraph(tex2rl(it), ST['li'], bulletText='\u2022'))
        elif kind == 'equation':
            lab = re.search(r'\\label\{([^}]*)\}', c)
            expr = re.sub(r'\\label\{[^}]*\}', '', c).replace('&', ' ').strip()
            for part in [p for p in re.split(r'\\\\', expr) if p.strip()][:1]:
                r = math_img(part, 11)
                num = '(%s)' % LABELS.get(lab.group(1), '') if lab else ''
                if r:
                    p, w, h = r
                    tbl = Table([['', Image(p, width=w, height=h), Paragraph(num, ST['p'])]], colWidths=[0.6 * inch, W - 1.2 * inch, 0.6 * inch])
                    tbl.setStyle(TableStyle([('ALIGN', (1, 0), (1, 0), 'CENTER'), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE')]))
                    story.append(tbl)
                else:
                    story.append(Paragraph('<i>%s</i> %s' % (esc(part), num), ST['p']))
        elif kind.startswith('table'):
            cap = grab(c, 'caption')
            capt = cap[0][0][0] if cap else ''
            ti = c.index('\\begin{tabular}') + len('\\begin{tabular}')
            spec, tj = balanced(c, ti)
            body_t = c[tj:c.index('\\end{tabular}')]
            class _T: pass
            tab = _T(); tab.group = lambda n, _s=spec: _s
            lab = re.search(r'\\label\{([^}]*)\}', c)
            story.append(Paragraph('TABLE %s. %s' % (LABELS.get(lab.group(1), '') if lab else '', tex2rl(re.sub(r'\\label\{[^}]*\}', '', capt))), ST['cap']))
            story.append(table_flow(body_t, tab.group(1)))
            story.append(Spacer(1, 6))
        else:
            for para in re.split(r'\n\s*\n', c):
                para = para.strip()
                if para:
                    story.append(Paragraph(tex2rl(para), ST['p']))
    return story


def bib_entries():
    out = {}
    for m in re.finditer(r'@(\w+)\{(\w+),(.*?)\n\}\n', BIB, re.S):
        f = {}
        for k, v in re.findall(r'(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}', m.group(3)):
            f[k] = v
        for k, v in re.findall(r'(\w+)\s*=\s*([A-Za-z_]\w*)\s*,?\s*$', m.group(3), re.M):
            if v in STRINGS:
                f[k] = STRINGS[v]
        out[m.group(2)] = (m.group(1), f)
    return out


def fmt_authors(a):
    names = [x.strip() for x in a.split(' and ')]
    return names[0] if len(names) == 1 else ', '.join(names[:-1]) + (',' if len(names) > 2 else '') + ' and ' + names[-1]


def references():
    be = bib_entries()
    story = [Paragraph('REFERENCES', ST['h1'])]
    for i, k in enumerate(CITES):
        typ, f = be[k]
        clean = lambda s: re.sub(r'[{}]', '', s).replace('\\"u', '\u00fc').replace('{\\"u}', '\u00fc')
        venue = f.get('booktitle') or f.get('journal') or f.get('institution', '')
        s = '%s, \u201c%s,\u201d %s%s, %s.%s' % (clean(fmt_authors(f.get('author', ''))), clean(f.get('title', '')), ('in ' if typ == 'inproceedings' else ''),
                                                clean(venue), f.get('year', ''), (' ' + clean(f['note']) + '.') if f.get('note') else '')
        s = esc(s)
        s = s.replace('VERIFY', '<font color="%s">VERIFY</font>' % RED)
        story.append(Paragraph('[%d] %s' % (i + 1, s), ST['bib']))
    return story


def main():
    date = datetime.date.today().isoformat()
    outdir = os.path.join(HERE, 'pdf'); os.makedirs(outdir, exist_ok=True)
    name, n = date, 1
    while os.path.exists(os.path.join(outdir, name + '.pdf')):
        n += 1; name = '%s_%d' % (date, n)
    path = os.path.join(outdir, name + '.pdf')

    def deco(c, d):
        c.saveState(); c.setFont('Times-Italic', 8); c.setFillColor(colors.grey)
        c.drawString(inch, letter[1] - 0.6 * inch, 'DRAFT %s  \u2014 preview build (reportlab), not typeset by LaTeX' % name)
        c.drawRightString(letter[0] - inch, 0.6 * inch, str(d.page)); c.restoreState()
    doc = BaseDocTemplate(path, pagesize=letter, leftMargin=inch, rightMargin=inch, topMargin=inch, bottomMargin=inch,
                          title='Scenario- and Task-Informed Data Acquisition for Risk Object Identification (draft %s)' % name)
    doc.addPageTemplates([PageTemplate(frames=[Frame(inch, inch, W, letter[1] - 2 * inch, id='f')], onPage=deco)])
    story = build_story()
    story += references()
    doc.build(story)
    shutil.copyfile(path, os.path.join(outdir, 'latest_preview.pdf'))   # latest.pdf is reserved for the real LaTeX build (cloud workflow)
    print('wrote', path, os.path.getsize(path) // 1024, 'KB;', len(CITES), 'references')


if __name__ == '__main__':
    main()
