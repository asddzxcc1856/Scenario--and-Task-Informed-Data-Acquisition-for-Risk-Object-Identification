# div3d: Diversity-based AL for 3D detection (Lin et al., IEEE T-ITS 2024, arXiv 2205.07708v3)

Source: paper PDF (Sec. III-A..D, IV-A, V-C/E/G/H) + official repo
https://github.com/Linkon87/Exploring-Diversity-based-Active-Learning-for-3D-Object-Detection-in-Autonomous-Driving
(commit d70f969). Key files: det3d/selectors/spatial_temporal_feature_selector.py (`SpatialTemporalFeatureSelector.select_samples`),
spatial_temporal_selector.py, base_selector.py (`get_cost_amount`). Paper says only "Code is available at link"; the URL came from the coordinator.

## 1. Summary
Pure-diversity AL: pick the next batch by greedy k-Center (farthest-first) in a distance space built from metadata
(spatial: GPS location via KNN-graph geodesic; temporal: same-stream timestamp gap) and, optionally, a model feature
distance (global-average-pooled backbone map). No uncertainty. Spatial+Temporal needs no model, so it also works for cold start.
Compared in the paper: Random, Feature, Spatial, Temporal, Spatial+Temporal, Spatial+Temporal+Feature, plus Badge, CALD, PPAL, UWE, Entropy.
Best: Spa.+Temp. (avg rank 1.7) and Spa.+Temp.+Feat. (2.0). Gains over Random are about +2 mAP (VoxelNet, 1200-4800 budget).

## 2. Algorithm
Greedy k-Center, Eq.1 / Alg.1: min over B_t of max_{x_i in S_u} min_{x_j in B_t U S_l} d(x_i,x_j), s.t. C(B_t) <= b_t.
1. Init S_l (random, cost <= b_0); S_u = S \ S_l.
2. Repeat until cost b~ >= b_t: x~ = argmax_{x_i in S_u} min_{x_j in S_l U B_t} d(x_i,x_j); add to B_t; remove from S_u; b~ = C(B_t).
3. Annotate B_t; S_l += B_t; retrain detector on S_l (from scratch, 20 epochs); next round.
Distance terms:
- Spatial (Eq.3-4): KNN graph (K=8) over all N_l+N_u locations, edge weight = ||loc_i-loc_j||_2^2 (paper) if neighbor else inf;
  d_s = shortest path (Dijkstra). Samples from different areas (Singapore vs Boston): "a large constant".
  Repo: uses UNSQUARED Euclid. distance on 2-D xy, cKDTree.query(k+1), symmetrised, scipy csgraph.shortest_path(method="D"); unreachable pairs = inf (-> normalised to 1). Differs from paper (squared).
- Temporal (Eq.5): d_t = |ts_i - ts_j| if same stream id else +inf. Repo: frame-index difference within the same log file, 1e6 across logs.
- Feature (Eq.6): f_i = global-average-pool of backbone feature map; d_f = ||f_i - f_j||_2^2 (paper).
  Repo: `torch.sqrt((feats - feats[i])**2).sum(1)` = L1 distance, not squared L2 (code/paper mismatch); feats = fpn_feats[-1].mean over H,W.
- Normalisation (Eq.7): d_bar = 1 - exp(-d), applied to each term separately (RBF beats linear max-scaling, Table V).
- Combination (Eq.8): d = lam_s*d_bar_s + lam_t*d_bar_t + lam_f*d_bar_f. Sum beats min/max (Table IV).
  Hyperparameters: Spa+Temp lam_s=1, lam_t=1, lam_f=0; Spa+Temp+Feat lam=(1,1,1); K=8; p=2. lam_t=0.5 slightly better at 4800 (44.75 vs 44.20), lam_f in 0..5 flat.
  Feature term enabled from the 2nd selection round on (best at "after 1200"; Table VIII/IX); with 600 start it is on from round 1 (44.49).
  Repo code: spatial weight fixed to 1 (no lambda_s); lambda_t=1, lambda_f=1 defaults.
- Cost (Eq.9): C(B) = c_f*n_frames + c_b*n_boxes, c_f=0.12, c_b=0.04 (nuScenes train total 36,314). Repo `get_cost_amount` counts GT boxes of already-labelled frames; loop stops when cost exceeds current_budget and the overshooting frame is dropped.
Repo selection loop (verbatim core, spatial_temporal_feature_selector.py L222-258):
```
distances = np.stack([distance_map[i] for i in sampled_index_list]); fps_distances = distances.min(0)
selected_index_list = [int(np.argmax(fps_distances))]       # (random pick if S_l empty)
while True:
    idx = selected_index_list[-1]
    fps_distances = np.stack([fps_distances, distance_map[idx]]).min(0)
    selected_index = int(np.argmax(fps_distances))
    cost_amount += cost_f + n_gt_boxes[selected_index]*cost_b
    if cost_amount > current_budget: break
    selected_index_list.append(selected_index)
```
Note: the already-selected frames have fps_distance 0 so argmax never re-picks them (assert enforces).

## 3. Per-round flow (paper/repo)
Round 0: 600-cost random (fixed across methods; "warm start" variant: select with Spa+Temp, Table II). Rounds 1..3: budgets 1200/2400/4800 cumulative;
compute distance maps (feature map needs current detector forward pass over whole pool; spatial/temporal cached), run greedy loop, add batch to
labelled set, retrain from scratch (20 ep, bs 8, VoxelNet; +6 ep RGB for BEVFusion), eval on val. 3 seeds. Not stated: whether batch ever uses early-stopping/validation.

## 4. Inputs needed vs our system (video-variant pool ~4,300; 10%/10%/10% rounds)
| Needed | Available? |
|---|---|
| per-sample location (GPS/IMU) | Yes, if CARLA ego pose / scenario map position is logged per variant (not stated by me; verify). Label-free. |
| stream id + timestamp | Partial: variants are whole clips, so no within-clip temporal pairs. Cross-variant analog needed (see 5). |
| backbone feature vector | Yes: 768-d encoder token feature per frame window from current V-JEPA 2.1; no labels needed. |
| annotation cost (frames, boxes) | Yes but labels of unselected variants must not be used: use frames count (known) as cost; box count is label info -> do not use (or use detector-free proxy). |
| risk probabilities | Not used by this method. |

## 5. 3D-detection-specific parts and proposed adaptation
- Unit = frame -> unit = variant. Proposed: variant-level feature f_v = mean over frame windows of the 768-d encoder token (GAP over time, analogue of GAP over map); d_f = ||f_i-f_j||_2^2 (paper form, not repo's L1).
- Spatial: variant location = ego start position (or mean xy over the clip) in the map frame; different towns/maps = large constant (paper's "different areas" rule; value not stated). KNN K=8 + Dijkstra on squared (paper) distance; Town identity gives disconnected components.
- Temporal: paper's term is within-drive time gap. Clips have no shared stream. Proposed analogue: stream id = (town, route/scenario family id) and timestamp = within-family generation index if one is meaningful; else set lam_t=0 (Spa+Feat variant). This is OUR adaptation, not in the paper.
- Cost: C(B)=c_f*frames; budget stated as number of variants (10% each) so use count-based stop: select exactly N_round variants (no overshoot drop needed).
- Normalise with 1-exp(-d); d_f scale depends on 768-d features: paper gives no scale rule (raw distances normalised as-is; may saturate -> consider dividing by median pairwise d_f; our choice, flag it).
- Rounds: R1 random 10%; R2/R3: greedy k-Center from the labelled set S_l with d = d_s + d_t(+ d_f from model of previous round). Feature term on in both rounds (model trained on 10% random is the "600" analogue, paper enables at 600 in main result).
- Retraining between rounds from scratch per paper; our LoRA setup: not stated, follow our existing protocol.

## 6. Unsure / not stated
- Exact value of the "large constant" for cross-area spatial distance; repo leaves inf (-> 1 after RBF) instead.
- Paper Eq.3 uses squared Euclid distance for edges, repo uses unsquared; paper Eq.6 squared L2, repo L1. Which was used for reported numbers is unknown.
- Spatial weight lam_s is not in repo (fixed 1); paper Eq.8 lists it.
- Whether RBF saturation (d in raw units: metres, frame counts, feature norm) was tuned: no scale parameter in Eq.7.
- Tie-breaking in argmax: np.argmax first index.
- Feature-layer choice for BEVFusion not stated; VoxelNet uses last FPN output (repo).
- How temporal term should act when there is no within-stream sampling (our clips): paper silent; our adaptation is unvalidated.
- Cold-start with empty S_l: repo picks a random seed sample; paper init is random labelled set.
