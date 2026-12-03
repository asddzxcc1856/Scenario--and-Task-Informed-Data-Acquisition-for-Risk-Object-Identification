# Changelog (newest first)

## 2026-12-03
- Final experiment design fixed: complete-scenario selection, fixed total 3-frame-window budget (`pipeline/ns_budget.py`).
- BP/BCP map split adopted for all four interaction types (`pipeline/split_bp.py`, `ns_build.py`); validation roots added for development.
- Baselines: Core-Set, SIFT and the KECOR selector run official code; SEAD and subset selection reconstructed from the papers (`selection/official/`); ActiveAD, CRB, PPAL, UMD, Diversity-based excluded (reasons in `selection/refm_selectors.py`).
- Runs started (seed 0): 100% data and random 10/20/30%. No selection method evaluated yet.
- Paper draft (`paper/`) and project page (`project_page/`) created; all results pending.
