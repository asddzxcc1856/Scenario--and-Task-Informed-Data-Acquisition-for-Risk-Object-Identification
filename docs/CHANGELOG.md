# Changelog (newest first)

## 2026-12-03
- VAAL now runs the official VAE, discriminator, sampler and objective on frames (faithful adaptation; official defaults at tiny scale do not separate labelled/unlabelled data, see `selection/official/README_vaal.md`).
- Final experiment design fixed: complete-scenario selection, fixed total 3-frame-window budget (`pipeline/ns_budget.py`).
- BP/BCP map split adopted for all four interaction types (`pipeline/split_bp.py`, `ns_build.py`); validation roots added for development.
- Baselines: Core-Set, SIFT and the KECOR selector run official code; SEAD and subset selection reconstructed from the papers (`selection/official/`); ActiveAD, CRB, PPAL, UMD, Diversity-based excluded (reasons in `selection/refm_selectors.py`).
- Runs started (seed 0): 100% data and random 10/20/30%. No selection method evaluated yet.
- Paper draft (`paper/`) and project page (`project_page/`) created; all results pending.
- `paper/build_pdf.py`: preview PDF without a TeX engine; first dated build `paper/pdf/2026-12-03.pdf` (6 pages, all results pending).
- References: authors read from the PDFs in z_Reference; RiskBench and CRTP papers added.
