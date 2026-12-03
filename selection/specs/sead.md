# SEAD spec (Brake/z_Reference/2503.11062v1.pdf)

Title (from PDF): "Active Learning from Scene Embeddings for End-to-End Autonomous Driving" (Jiang, Li, Hu, Ma, Wang, Zhang; ECNU / KargoBot / SJTU).
Venue: arXiv:2503.11062v1 [cs.CV], 14 Mar 2025. Preprint; no conference/journal venue printed. Method name SEAD.
Official code: PDF says "Source code will be released". A gh search (repos + code, 2026-12-03) found NO official repo, only
list entries (e.g. vasgaowei/BEV-Perception README). Therefore no code logic can be quoted; everything below is from the paper text/Alg. 1.

## 1. Summary
SEAD is a clip-level active learning method for BEV-based end-to-end driving (VAD-Tiny on nuScenes). Initial batch: NOT random;
stratified-random over 12 strata built from free metadata (day/night x sunny/rainy x CAN-bus acceleration/yaw "valuable/normal").
Later batches: run the current model on the unlabeled clips, take its BEV-derived agent and map query features per frame, compute
frame-to-frame Earth Mover's Distance ("feature shift", FS) of those features, sum over the clip, and take top-n clips by FS.
Then key frames (longest run of frames with an object closer than a distance threshold) are chosen inside each clip for labeling.
The model is retrained from scratch on all selected data each round. Budget 30%, 10% per round, 3 batches.

## 2. Exact algorithm
Setting: pool P={x_i}, i in [N] clips, each T frames; labeled P^ (start empty); budget B; I iterations; n_itr clips per iteration.
Round 0 (initial, uses metadata, no model; paper Sec 3.2, Alg 1 lines 3-6):
 1. Static split: training set into DS, DR, NS, NR (day/night x sunny/rainy; from nuScenes scene description/lighting, "inspired by Lu 2024 ActiveAD").
 2. Dynamic scores per scene from CAN bus: Acc = std of y-axis acceleration over the scene; Yaw = cumulative turning angle.
    Sort each; selection ratio lambda splits into "valuable" (top lambda) and "normal": Acc_v/Acc_n, Yaw_v/Yaw_n. lambda = 1/3.
 3. Eq.1: B = Acc_v ∩ Yaw_v ; N = Acc_n ∩ Yaw_n ; S = D_T − (B ∩ N)  [as printed; S is meant to be "exactly one valuable"]. 
 4. 12 subsets P_{x,y}, x in {DS,DR,NS,NR}, y in {B,S,N}. Per-stratum quota n^_{x,y} = n_itr * n_{x,y} / sum_{x,y} n_{x,y}
    (proportional to stratum size). Random-sample n^_{x,y} clips from each P_{x,y}; add to K; P^ = {(x_i,y_i)}_{i in K}.
 5. Train f_0 from scratch on P^.
Rounds itr>=1 (Alg 1 lines 8-15):
 6. P_itr = P − P_K (unselected clips).
 7. Inference with f_{itr-1} on every clip in P_itr. Per frame t get agent feature F_a,t (agent queries Q_a with BEV features as value,
    deformable-attention style [Zhu 2020]) and map feature F_m,t (analogous).
 8. Dimension reduction F -> F' (low-dim projection; "reduce EMD complexity by averaging the elements", Sec 4.1). Exact operator: not stated beyond "averaging".
 9. Eq.2: FS_t = EMD(F_cur, F_prev) between consecutive frames (Rubner 2000), computed for agent (FS_a,t) and map (FS_m,t).
10. Eq.3: FS_s = sum_{t=1..T} (FS_a,t + FS_m,t).
11. Sort clips by FS_s descending; take top n_itr (n_itr = per-phase budget) -> add to K.
12. Key-frame selection per selected clip (Eq.4): run detection head; drop targets with confidence < theta_tau=0.5; y_k = 1 if
    min_i ||p_ego − p_i|| < theta_d = 5.0 m else 0. Keep the LONGEST consecutive run of y_k=1 frames; only those frames are labeled.
13. P^ = P^ + selected key frames (with labels). Train f_itr from scratch on all P^ (cosine annealing, AdamW, wd 0.01, lr 2e-4, 20 epochs, 8x4090, bs 1/GPU).
Hyperparameters: lambda=1/3, theta_tau=0.5, theta_d=5.0 m, 3 batches x 10% (30% total) of clips. Budgets 10/20/30%. Seeds/repeats: not stated.
Ablation (Tab.3): FS alone (no key frames) is not clearly better than the initial strategy alone; paper reports mixed gains from FS at 10%-30%.

## 3. Per-round flow
R0 (10%): stratified-random from metadata -> label -> train from scratch. R1 (->20%): f_0 scores unlabeled clips by FS_s, top 10% (clips) ->
label key frames -> retrain from scratch on all. R2 (->30%): f_1 scores remaining, top 10% -> label -> retrain from scratch.
Note selection ratios are at clip level; actual labeled volume is lower because of key-frame trimming.

## 4. Inputs needed vs our system
- Per-frame representation sequence of each unlabeled clip: available (768-d V-JEPA token per 3-frame window; one per window along the clip).
- Frame-to-frame distance between consecutive representations: available (compute ourselves).
- Detection confidences / ego-to-object distance for key frames: partially (risk probs yes; metric distance needs GT/tracking = label-ish, see 5).
- Metadata for initial split (weather, light, accel std, yaw): variant parameters (weather/time) available in scenario config; ego accel/yaw
  from simulator logs only if treated as non-label sensor data -> confirm. NOT needed in our protocol since stage 1 is fixed random.
- Labels of unselected clips: NOT used by SEAD (FS uses only the model forward pass). Compatible with the no-label-leak rule.

## 5. Task-specific parts and proposed adaptation
- BEV agent/map query features -> no BEV. Proposal: use the 768-d encoder token feature per window (pooled over tokens, or per-object ROI-pooled
  token if available) as the single "scene embedding"; run separately for (a) global pooled feature. Map/agent split is dropped (keep as optional: object-ROI pooled = "agent").
- EMD on feature vectors: paper does not define the distributions. Proposal: after mean-pool-to-low-dim (e.g. average groups of channels, 768->e.g. 48/64 bins, softmax/L1-normalised nonneg) compute 1-D EMD = sum |CDF_a − CDF_b|; fallback: L2/cosine shift (paper Fig.5 says other FS forms also beat random). Flag as our assumption.
- FS_s = sum over windows of FS_t (sum, not mean => longer clips score higher; paper uses fixed ~20 s scenes). Proposal: keep sum as specified but ALSO report mean-normalised variant; primary = as written. Variants have 50-250 frames so length bias is real.
- Round 0: replaced by the shared 10% random stage 1 (per user protocol); the metadata-stratified initial strategy is an ablation arm only (strata: our weather/time-of-day x ISO-tag dynamics).
- Key frames (Eq.4): our unit is a whole variant and labels are per clip -> DROP key-frame trimming (select whole clips); note it as deviation.
- Retrain between rounds: from scratch per paper (Alg.1 line 15). Our system may warm-start; use from-scratch if compute allows, state which.
- Budget: n_itr = 10% of ~4,300 variants (~430) per round; rounds at 20%, 30%.

## 6. Unsure / not stated
- Official code: none found; exact EMD ground metric, how features are normalised to distributions, the dim-reduction operator, and the BEV->agent/map query details: not stated.
- Eq.1 as printed (S = D_T − (B ∩ N)) looks like a typo; intended S = one-valuable subset (inferred).
- Whether FS is computed on every frame pair or only annotated 2 Hz keyframes: not stated.
- Whether n_itr in round 0 uses per-stratum rounding/min-1: not stated. Number of seeds: not stated.
- Is FS_s normalised by clip length: not stated (Eq.3 is a plain sum).
- The paper's own Tab.3 shows FS alone barely beats initial-strategy-only gains; expect modest effect.
- Table 1 numbers for baselines are copied from ActiveAD (Lu 2024), not re-run.
