#!/bin/bash
# Download the PDF of the newest successful "Build paper" run (real pdfLaTeX + BibTeX on GitHub Actions, Overleaf-style)
# and store it as paper/pdf/<date>_latex[_n].pdf and paper/pdf/latest.pdf.   usage: ./fetch_cloud_pdf.sh [run-id]
set -e
cd "$(dirname "$0")"
R=$(git remote get-url origin | sed -E 's#.*github.com[:/]##; s#\.git$##')
ID=${1:-$(gh run list -R "$R" --workflow "Build paper" --status success --limit 1 --json databaseId --jq '.[0].databaseId')}
T=$(mktemp -d); gh run download "$ID" -R "$R" -n paper-pdf -D "$T"
D=$(date +%F); N="pdf/${D}_latex"; i=1; while [ -e "$N.pdf" ]; do i=$((i+1)); N="pdf/${D}_latex_$i"; done
cp "$T/main.pdf" "$N.pdf"; cp "$T/main.pdf" pdf/latest.pdf
echo "run $ID -> $N.pdf ($(pdfinfo "$N.pdf" | grep Pages))"; grep -c '^!' "$T/main.log" | sed 's/^/LaTeX errors: /'
