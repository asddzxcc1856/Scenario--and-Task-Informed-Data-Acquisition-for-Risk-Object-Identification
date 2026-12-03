# ActiveAD implementation spec (Lu et al., arXiv 2403.02877v1)

Source: /media/hcis-s25/data/wang/RiskBench/Brake/z_Reference/2403.02877v1.pdf (Sec. 3, 4, 5.1, Alg. 1).
Official repo: github.com/Thinklab-SJTU/ActiveAD (retitled "[CVPR 2026]"). On 2026-12-03 it contains ONLY README.md
(abstract); no code, no selection logic to quote. The PDF says "Source code will be made publicly available".
Everything below is from the paper text. Model in paper: VAD-Tiny (not ours).

## 1. Summary
ActiveAD is clip-level (whole-scene) active learning for end-to-end driving. The initial set (n0) is chosen by
"Ego-Diversity": a two-level stratification by weather-lighting and ego driving command, with gamma<1 flattening
the strata sizes toward minority strata, then evenly spaced picks over mean-speed order inside each stratum. Later
rounds retrain from scratch on the labeled pool, run inference on the unlabeled pool, score each clip with
L = L_DE + alpha*L_SC + beta*L_AU (displacement error vs recorded human trajectory, soft-collision closeness of
predicted ego/agent trajectories, entropy of agent mode probabilities weighted by proximity), min-max normalise each
term over all scenes, and take the top n_i clips. Paper claims 30% selected data matches full-data training.

## 2. Exact algorithm
Notation: clip X_i=(S_i, tau_i, O_i), O_i=(speed v_i, driving commands cmd_i, weather w_i, lighting l_i) are all
annotation-free; Y_i (boxes, lane seg., attributes) are the expensive labels. Unit = clip, not frame.
Stage A, Ego-Diversity initial selection (alternative: random n0):
 1. First level (4 subsets): Day-Sunny DS, Day-Rainy DR, Night-Sunny NS, Night-Rainy NR (nuScenes descriptions).
 2. Second level inside each: per clip count left and right commands over the whole clip.
    L_cnt>=tau_c and R_cnt>=tau_c -> Overtake (O); only L_cnt>tau_c -> Turn Left (L); only R_cnt>tau_c -> Turn Right (R);
    else Go Straight (S). (Paper says ">= tau_c" for overtake and "> tau_c" for single turn; kept verbatim, boundary
    inconsistency is not resolved in the paper.)
 3. Per clip: average speed; sort ascending within each (x,y) subset.
 4. Proportions (n_x = size of first-level subset, n_{x,y} = size of second-level subset):
    P_x = n_x^g / sum_{z in DS,DR,NS,NR} n_z^g                                   (Eq.1)
    P_{x,y} = P_x * n_{x,y}^g / sum_{z in L,R,O,S} n_{x,z}^g                     (Eq.2)
    budget for subset: n^l_{x,y} = n0 * P_{x,y}. g=1 -> equal share per category; g<1 biases toward small categories.
 5. In each (x,y) subset pick n^l_{x,y} samples "at regular intervals" over the speed-sorted list; union -> K.
    Rounding / empty-subset / shortfall handling: not stated.
Stage B, per-round scoring (for each unlabeled clip, using the model trained on labeled pool):
 6. L_DE = (1/T) sum_t || tau_t - tau*_t ||_2   (Eq.3; tau = predicted ego plan, tau* = recorded human ego trajectory;
    needs no annotation; T = frames in clip).
 7. L_SC = sum_t exp( - min_{a in agents} (tau_{t,ego} - tau_{t,a}) )   (Eq.4; agents with confidence < eps_a dropped;
    the text writes the difference, the intent is the closest ego-agent distance; norm/per-agent form not stated).
 8. L_AU = - sum_a exp(delta_d - d_a) * sum_{i=1..N_m} P_i(a) log P_i(a)   (Eq.5; agents farther than delta_d dropped
    per text; P_i = confidence of motion mode i, N_m modes; d_a = predicted ego-agent distance). Weight W(a)=exp(delta_d-d_a).
 9. Normalise each of L_DE, L_SC, L_AU to [0,1] "according to all scenes value respectively" (min-max over the unlabeled
    pool is the natural reading; exact formula not stated).
 10. L = L_DE + alpha*L_SC + beta*L_AU   (Eq.6). Sort descending, take top n_i unlabeled clips (pure top-k, no
     diversity/redundancy term, no batch de-duplication).
Hyperparameters (Sec. 5.1): B=30% of data; n0=10%; then 10% per round, 2 rounds (10->20->30%). tau_c=4; gamma=0.5;
alpha=1; beta=1; eps_a=0.5 (agent confidence); delta_d=3.0 m. Training: model retrained each round (Alg.1: "from
scratch"), AdamW, cosine annealing, 20 epochs, wd 0.01, lr 2e-4, default VAD-Tiny config. Loss weights alpha,beta
for training the planner: not stated (the alpha, beta here are selection weights only). Seeds/repeats: not stated.

## 3. Per-round flow (Alg. 1)
 K = {} ; K = Ego-Diversity(n0) (or random n0)
 for itr in 1..M (M=2): P_l = labeled clips in K (with Y); P_u = rest;
   train f(.;w) from scratch on P_l; infer on P_u; compute L_DE, L_SC, L_AU, normalise, combine;
   sort descending; add top n_itr (10% of N) clip indices to K.
 return K (|K| = B). Labels of P_u are not touched by scoring (DE uses the recorded ego trajectory, not Y).
Note: in the paper the 10% Ego-Diversity set is shared across ablation rows with different selectors.

## 4. Inputs from our system
| Needed | Available? |
|---|---|
| Pool of clips (~4,300 variants) as unit | yes |
| Model trained on labeled subset, inference on unlabeled | yes (retrain between rounds, LoRA V-JEPA 2.1) |
| Weather / lighting per variant | yes if in scenario params (CARLA config); NOTE project memory says weather was constant in many sets -> strata may collapse to 1-2; verify |
| Ego driving command per frame (L/R counts) | derivable from scenario metadata / ego trajectory (not an RGB-model output); confirm field |
| Ego average speed per clip | derivable from scenario metadata (ego speed); confirm |
| Recorded ego (human) trajectory tau* | ego log likely present; but model has no ego plan -> L_DE not computable |
| Predicted ego plan, agent trajectories, agent mode probabilities | NOT available (no planning/motion module) |
| Risk-object labels / risk tube GT of unselected variants | must NOT be used |
| 768-d encoder token per window; per-object per-horizon sigmoid risk p[o,h] | yes |
| Per-object distance d_a to ego | only if from perception/meta (not labels); otherwise skip weighting |

## 5. Planning-specific parts and adaptation to a risk-tube task
Planning-specific: L_DE (ego plan vs human trajectory), L_SC (predicted ego/agent trajectory distance, collision
proxy), L_AU (entropy over agent motion modes). The initial Ego-Diversity step is NOT planning-specific except that
it uses ego command and speed metadata; it ports directly if metadata exist (stage 1 in our protocol, however, is
specified as random 10%, so Ego-Diversity would be an optional alternative initial set, not default).
Our scoring variants (all label-free on the pool; keep Eq.6 shape, per-term min-max over pool, alpha=beta=1,
top-k per round with n_i=10%):
 Variant V1 "risk-tube uncertainty" replacing L_AU (+ closeness replacing L_SC), no L_DE:
   For clip c, frames t, objects o, horizons h with p=sigmoid output: binary entropy H(p)=-p log p-(1-p)log(1-p).
   L_AU' = mean_t sum_o w_o * mean_h H(p_{t,o,h}), w_o = exp(delta_d-d_o) if object distance is available else 1.
   L_SC' (soft-collision analogue) = sum_t exp(-min_o dist) is not computable from the model alone; use instead
   "risk mass" L_SC' = mean_t max_{o,h} p_{t,o,h} (high predicted risk ~ near-collision), keep eps_a-style gating
   (ignore objects with max_h p < 0.5 for the entropy term, mirroring eps_a=0.5). L = L_SC' + L_AU' (L_DE dropped).
 Variant V2 "temporal consistency as displacement-error proxy" (stands in for L_DE: DE measures disagreement with a
   reference; we have no reference, so measure disagreement of the tube with itself over time):
   Horizon h at frame t predicts the event at time t+h*dt; the tube at frame t+1 should agree with the tube at t
   shifted by one step. L_TC = (1/T) sum_t sum_o mean_h | p_{t,o,h+1} - p_{t+1,o,h} | (frame/horizon step aligned to the
   8-horizon, 2.0 s grid; map via object id/slot; unmatched objects skipped). Optionally also encoder-token drift
   ||z_{t+1}-z_t||_2 is NOT used as a criterion (it measures scene change, not model error).
   L = L_TC + alpha*L_SC' + beta*L_AU' (L_SC', L_AU' as in V1). Equivalent to ActiveAD's three-term sum with each term
   given a label-free risk-tube counterpart.
 Both: aggregate per clip over frames (mean; paper's L_SC sums over t, so length-biased: use mean to avoid favouring
 long ~250-frame clips; sum vs mean is a stated deviation). Pool = unlabeled variants only; retrain between rounds.
 Optional ActiveAD-faithful init for stage 1: Ego-Diversity with strata from our metadata (weather-lighting x ego
 command via tau_c on ego turn counts), gamma=0.5, speed-sorted regular-interval pick; fall back to random if strata
 degenerate.

## 6. Unsure / not stated
 - Official code unavailable (README only), so rounding, empty strata, tie-breaking and the exact normalisation are unknown.
 - Eq.4 as typeset has no norm inside min(); Eq.5 uses exp(delta_d-d_a) but text says agents beyond delta_d are filtered:
   both are kept as written; combined behaviour not stated.
 - tau_c boundary (">=" for overtake vs ">" for single turns) inconsistent in text.
 - Whether DE's tau* is the recorded GT ego log (yes by text: "recorded in the dataset") and whether L_DE needs closed-loop; open-loop only.
 - Training for later rounds: Alg.1 says from scratch; Sec. 5.1 says "model is retrained". Warm start vs scratch not otherwise stated.
 - How P_u excludes the initial set across Ego-Diversity vs random (shared 10% in ablation only).
 - Number of seeds and variance: not stated. Metrics are planning L2 and collision rate (not risk IoU), so transfer of the
   paper's gains to risk-object identification is untested; V1/V2 are our proposals, not from the paper.
 - Our weather/lighting strata may be degenerate (constant weather noted in project memory), reducing Ego-Diversity to command x speed.
