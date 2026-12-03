# SEAD reconstruction (`sead_recon.py`)

**Evidence level: Faithful Adaptation (reconstructed from paper).** SEAD (Jiang et al., arXiv:2503.11062v1) has no public code ("Source code will be released").
Everything below comes from Sec. 3.3, Eq. 2-3, Alg. 1, Sec. 4.1, Fig. 3, Fig. 5 of the paper; the ActiveAD paper (2403.02877) was read for the protocol
(30% budget, 10% initial + 10% per round, retrain per round, clip-level units, conf 0.5) but it does not define the feature shift, so it adds nothing to the FS design.
Note: the earlier `specs/sead.md` is consistent with the paper; its "softmax over 48 bins + 1-D EMD" is *our* earlier assumption, now kept only as option `emd_mode='hist1d'`.

**Intentional deviations (only these two):** (1) no key-frame trimming (Eq. 4) -- the unit is the whole scenario; (2) no stratified initial round (Sec. 3.2) -- stage 1 is a shared random set.
Retraining from scratch each round (Alg. 1 line 15) is a protocol matter outside this file.

## API
- `feature_shift(agent_seq, scene_seq, form='am', reduce='group_mean', fdim=16, ground='l2', emd_mode='set', normalise='none', scale=(1,1))` -> dict `fs_a, fs_m, fs_t` (per frame pair, length T-1), `fs_sum` (Eq. 3, primary), `fs_mean` (length-normalised).
- `rank(per_scenario_agent, per_scenario_scene, labeled, n, length_norm=False, stream_scale='none', **feature_shift_kw)` -> `np.ndarray` of n distinct unlabelled indices, descending score (stable ties). `rank_both(...)` returns sum- and mean-based top-n and `n_differ`.
- Shapes: agent item `[T,N,Da]` (all valid) or `(feat[T,N,Da], valid[T,N] bool)`, e.g. N=40 decoder queries, Da=256; scene item `[T,M,Dm]` (M map cells = encoder tokens spatially pooled to a small grid) or `[T,Dm]` (M=1), Dm=768; either may be `None`. Lists over the pool, same length.

## Paper statement -> implementation -> status
| Paper statement | Our implementation | Status |
|---|---|---|
| Clip = T frames; per frame agent feature F_a,t and map feature F_m,t | per-window agent queries (masked) and pooled encoder tokens | stated (feature source adapted: no BEV/deformable queries) |
| Reduce F_a -> F_a' before EMD (Sec. 3.3) | `reduce_dim` | stated (existence) |
| "reduce EMD complexity by averaging the elements" (Sec. 4.1) | `group_mean`: average contiguous channel groups D -> F' | stated in spirit; operator exact form **NOT STATED - our choice** |
| F' dimensionality | 16 | **NOT STATED - our choice** |
| FS = EMD(F_cur, F_prev), consecutive frames (Eq. 2), Rubner 2000 | exact EMD, total cost / total flow, between consecutive windows | stated |
| What the "distribution" is (set of agents? vector as histogram?) | set-valued: each frame = uniform-weight set of valid objects' reduced vectors; map = set of M cells (M=1 -> L2 between pooled vectors) | **NOT STATED - our choice** (alt `emd_mode='hist1d'`) |
| Ground distance | L2 on reduced vectors (`ground='l1'` alt) | **NOT STATED - our choice** |
| Signature weights | uniform 1/n (equal size -> Hungarian; unequal -> HiGHS transport LP) | **NOT STATED - our choice** |
| Empty valid set in a frame | contributes 0 | **NOT STATED - our choice** |
| Feature normalisation before reduction | none (`normalise='l2'` alt) | **NOT STATED - our choice** |
| Same EMD for map as for agent ("analogous") | identical pipeline | stated |
| FS_s = sum_t (FS_a,t + FS_m,t) (Eq. 3) | `fs_sum`; unscaled sum of the two streams (`stream_scale='std'` alt) | stated; relative scaling **NOT STATED - our choice** (no scaling) |
| Sum index t = 1..T | frame 1 has no predecessor -> sum over t=2..T (FS_1 = 0) | **NOT STATED - our choice** |
| Sum (not mean) -> longer clips score higher | primary = sum; `length_norm=True` mean variant exposed, not chosen by us | stated (sum); normalisation not discussed |
| Top-n clips by FS_s, n = phase budget | `rank`, unlabelled only, descending | stated |
| Fig. 5: other FS forms: "BEV" (FS directly on BEV) vs "A&M" | `form='bev'` (scene stream, no reduction, no key-element split), `form='am'` default; `agent`/`map` single-stream ablations | two forms stated; no other forms named; BEV analogue **our choice**; single-stream forms not in paper |
| FS computed on every frame or only 2 Hz keyframes | every window | **NOT STATED - our choice** |
| Key frames Eq. 4, stratified init Eq. 1 | not implemented | **intentional deviation** |

## Tests (CPU only, `CUDA_VISIBLE_DEVICES=''`; `python test_sead_recon.py`)
- `emd_set` vs `scipy.stats.wasserstein_distance`: 30 random 1-D cases (equal/unequal sizes), weighted case -> match to 1e-7.
- Multi-D equal size vs `linear_sum_assignment` mean cost; LP path vs Hungarian via duplicated sets; unequal sizes vs Hungarian on points replicated to common size; identity = 0, symmetry; hist1d vs scipy on bin positions. All pass.
- API: shapes, masked-agent manual per-frame check, constant sequence -> 0, rank returns distinct unlabelled, descending, bool/int `labeled` equal.

## Sensitivity on synthetic data (P=80 scenarios, T 20-120, 10 labeled, top-12; overlap with default)
reduce=mean 9/12; F'=4 10/12; F'=48 12/12; randproj 12/12; no reduction 12/12; ground L1 12/12; unit-norm 11/12; hist1d interpretation 10/12;
**stream_scale=std 7/12**; form=agent 11/12, **form=map 3/12**, form=bev 3/12; **length-normalised 7/12 (5 of top-12 differ from the sum)**.
Reading: ranking is robust to the reduction operator/dim and ground metric (>=9/12), but sensitive to (a) the relative scale of the agent vs map stream (Eq. 3 plain sum lets the larger-magnitude stream dominate; in this synthetic pool the agent stream, 12 objects x 64 dims, does) and (b) length handling. These two are the choices worth reporting both ways on real data. Synthetic magnitudes are arbitrary, so the numbers show sensitivity direction, not size on real features.
