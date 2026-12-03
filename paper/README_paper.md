# Paper draft (LaTeX, IEEEtran journal)

- `main.tex`, `refs.bib`. No LaTeX distribution is installed on this machine, so the file has NOT been compiled; check with `pdflatex main && bibtex main && pdflatex main && pdflatex main` elsewhere.
- Red text (`\todo{...}`, `\TBD`) marks placeholders and numbers that do not exist yet. No result in the draft is real except the dataset statistics, budgets, protocol and the verified baseline-implementation facts.
- Target venue is not fixed: the pasted text describes how to PROPOSE a T-ITS special issue; it contains no theme, deadline or template. IEEEtran `journal` works for both T-ITS and T-IV.
- `refs.bib`: every entry must be verified (first-author names marked "and others" / "VERIFY").
- Method section is the initial proposal; it must be rewritten when the final method is fixed.

## Building the PDF (no TeX engine on the build machine)
`/usr/bin/python3 build_pdf.py` parses main.tex and writes `pdf/<YYYY-MM-DD>[_n].pdf` (never overwrites an older dated file) and `pdf/latest.pdf`.
It is a **preview build** (reportlab single column, equations via matplotlib mathtext): fonts, numbering and layout differ from IEEEtran. For the camera-ready PDF compile `main.tex` with a real LaTeX engine.
Run it after every change of main.tex / refs.bib.

## Real LaTeX build (Overleaf-style, in the cloud)
`.github/workflows/paper.yml` compiles `paper/main.tex` with TeX Live (pdfLaTeX + BibTeX, IEEE ITSS conference template, IEEEtranBST2 bibliography) on every push that touches `paper/`.
`./fetch_cloud_pdf.sh` downloads the newest successful run to `pdf/<date>_latex[_n].pdf` and `pdf/latest.pdf` (the reportlab preview now writes `pdf/latest_preview.pdf`).
