# VFMSEL reconstruction (Keser et al., IEEE IV 2025)

**Evidence level: Faithful Adaptation (reconstructed from paper).** No code exists (the PDF only links openai/CLIP; no repo found). Everything
below is read from the paper itself (Sec. III-B, Sec. IV, Fig. 1-3, Tables I-II); the earlier `specs/vfmsel.md` was checked against it and
agrees (one addition: Eq. 4 as printed excludes the positive from the denominator, see table).
Code: `vfmsel_recon.py` (this folder). Not run for real: GPUs busy; only CPU smoke tests.

## What the paper fixes
Two stages, one-shot, label-free. (1) Fine-tune the CLIP image encoder f_theta with a multi-view contrastive loss (Eq. 1-4). (2) Embed every
training image, L2-normalise (Eq. 5), DBSCAN with core-point rule (Eq. 6), per cluster keep the floor(alpha|C_j|) samples closest to the centroid
by cosine (Eq. 7). Cityscapes 2,975 imgs, alpha in {0.1,0.25,0.5}. Fine-tuning ablation (Table II, RN101) gives +0.011 to +0.027 mIoU. Fig. 2
shows grayscale, colour jitter, horizontal flip, posterize on two images; Fig. 3 reports intra-class similarity +2.17%, inter-class -45.58%.

## Paper statement -> our implementation -> status

| Item | Paper statement | Our implementation | Status |
|---|---|---|---|
| Foundation model | CLIP RN50/RN101/ViT-B/16 image encoder, f: R^{HxWx3} -> R^d (Eq. 1) | V-JEPA 2.1 ViT-B/16 encoder of our risk model, tokens mean-pooled to R^768, **no projection head** (Eq. 3 uses f directly) | stated (model swapped, ours) |
| Sample / unit | an RGB image x_i | a 3-frame window (encoder-native input) for fine-tuning and embedding; `unit='frame'` = one frame repeated 3x. Scenario embedding = L2-normalised mean of its window embeddings | adaptation. Window default because V-JEPA is a video encoder and a repeated still is off its training distribution; the selection unit is a scenario so per-window embeddings must be pooled anyway |
| Views, Eq. 2 | k stochastic views v_i^j = T(x_i) | `ViewMaker`, same random params across the 3 frames of a window, independent per view | stated (form) |
| k (number of views) | "k different views", no value | **k = 2** | NOT STATED - our choice. SimCLR uses 2 views; Eq. 4 then has one (j,l) pair per image |
| Augmentations | named only in Fig. 2: grayscale, colour jitter, horizontal flip, posterize | grayscale, colour jitter, posterize ON; **horizontal flip OFF by default** (`--hflip` re-enables) | names stated; whether they are the training T is NOT STATED (we assume yes). Flip dropped because it swaps left/right semantics (side of cut-in/turn/junction arm, left- vs right-hand traffic); positives that erase this would defeat a scenario-diversity selector. Colour/posterize/gray keep geometry and are valid. No crop/blur/cutout: not named, and crops change object-scale cues |
| Augmentation strengths | not given | ColorJitter(b,c,s=0.4, hue=0.1) p=0.8, grayscale p=0.2, posterize bits in {3,4,5} p=0.2, flip p=0.5 (if on), independent composition | NOT STATED - SimCLR defaults (jitter 0.8x(0.4,0.4,0.4,0.1), gray 0.2); posterize bits are ours |
| Loss, Eq. 4 | sum over i, j<l of -log exp(cos(z_i^j,z_i^l)/tau) / sum_{m != i} exp(cos(z_i^j,z_m^l)/tau) | `multiview_infonce`, default `denominator='paper'` = exactly as printed (positive excluded from the denominator, negatives = view l of the other images in the batch). `--denominator infonce` = standard NT-Xent including the positive. Mean instead of sum over pairs (constant factor only) | stated (formula); reduction (mean vs sum) NOT STATED - ours, keeps lr independent of batch/k. Note: printed form is not standard InfoNCE; kept literal as default |
| tau | "tau > 0", no value | **0.1** | NOT STATED - SimCLR (0.1-0.5, 0.1 with cosine at larger batch); OpenCLIP init 0.07 |
| Which parameters are tuned | "fine-tune the VFM image encoder"; scheme (full/partial/LoRA) not given | **LoRA r=16, alpha=32 on attn.qkv and attn.proj**, rest frozen (identical to `configs/vitb_lora.yaml`, `vjrisk/lora.py`) | NOT STATED - our choice. Same adapter as the risk model, fits 24 GB, cheap, keeps pretrained features; saved as `lora.pt` (loadable into the risk model's `encoder.` namespace) |
| Optimiser | not given (the SGD settings are for the downstream segmenter only) | AdamW, betas (0.9, 0.999), grad-clip 1.0 | NOT STATED - AdamW is the OpenCLIP / ViT fine-tuning default |
| lr, weight decay | not given | lr 1e-4, wd 0.05, 5% linear warm-up then cosine to 0 | NOT STATED - common LoRA lr 1e-4; wd/warm-up/cosine = our risk-model recipe and OpenCLIP's |
| Epochs | not given | **10 epochs**; one epoch = every training scenario once (a random window of it) => ~135 steps/epoch at batch 32 for 4,314 scenarios | NOT STATED - short adaptation (contrastive fine-tunes of a pretrained encoder are 5-20 epochs); window-sampled epoch so long scenarios do not dominate |
| Batch size | not given | **32 images** (64 clips with k=2); distinct scenarios inside a batch (no same-scenario false negatives); no grad accumulation (would shrink the negative set) | NOT STATED - largest that fits a 24 GB GPU with bf16 + grad checkpointing is our estimate (untested here); SimCLR/OpenCLIP use far larger batches, so tau/negatives are weaker |
| Embedding, Eq. 5 | e_i = f(x_i)/\|f(x_i)\| | L2-normalised, per window then per scenario (mean, renormalised) | stated |
| DBSCAN, Eq. 6 | core point if \|{q: \|e_p-e_q\| <= eps}\| >= minPts, euclidean on unit vectors | sklearn DBSCAN, euclidean, `dbscan()`; clustering is run on the **unlabelled** pool only, per round | stated |
| eps | "maximum neighbourhood radius", no value | `eps_for_noise`: bisection for the **smallest eps leaving <= 10% noise** (on (0,2]) | NOT STATED - our choice. Smallest = finest clusters that still cover 90% of the pool, so the per-cluster rule does not collapse into one cluster. The paper gives no way to hit a budget through eps |
| minPts | no value | **5** | NOT STATED - sklearn/Ester et al. default |
| How the budget is hit | via alpha per cluster (10/25/50%) | no eps tuning for the budget. `rank()` returns an order whose prefix reproduces the per-cluster proportional cut at a common fraction (below); `take_budget` takes the nearest prefix to the window budget | stated (alpha rule); order construction = adaptation |
| Noise points | "isolated outliers"; Eq. 7 union is over clusters only | default `noise_policy='drop'`: not chosen by the rule, appended at the end of the order (farthest-first) so the budget can always be filled. `'group'` = one pseudo-cluster cut proportionally | NOT STATED explicitly - literal reading of S = union_j; fill-up tail is ours |
| Centroid, Eq. 7 | mu_j = mean of e_i in C_j; select top floor(alpha\|C_j\|) closest by cosine | same; centroid re-normalised for the cosine (does not change the ranking) | stated |
| alpha | in (0,1]; {0.1,0.25,0.5} | alpha = B_windows / (windows of the unlabelled pool); a prefix at budget B is the set with key <= alpha | stated (values); our budget is in windows |
| Iteration | one-shot | fine-tune once (on the whole train pool, no labels), embed once, then `rank` per round on the remaining pool (the same embeddings) | stated (one-shot); per-round re-ranking is our protocol |
| Seeds / variance | none reported | `--seed`; only the fine-tune is stochastic | - |

## Order construction in `rank` (how prefixes equal the proportional allocation)
For each DBSCAN cluster sort members by cosine to the centroid (descending). With W_j the cluster's total windows and cum_r the windows of its
first r+1 members, each member gets key = cum_r / W_j (fraction of the cluster consumed). The order sorts all clustered scenarios by (key,
-cosine). A prefix is then "the closest members up to a common fraction f of every cluster" - the proportional allocation. With one window per
unit this is Eq. 7 exactly: member r is chosen iff (r+1)/|C| <= alpha, i.e. r+1 <= floor(alpha|C|) (asserted in the smoke test; `info['paper_S']`
returns the literal set). Cluster size is measured in windows because the budget is in windows; scenarios are indivisible, hence "nearest prefix".

## Choices that are NOT STATED (defaults)
k=2; tau=0.1; augmentation strengths (SimCLR) and that Fig. 2's four are the training T; horizontal flip off (driving); LoRA r16/alpha32 on
qkv+proj as the tuning scheme; AdamW, lr 1e-4, wd 0.05, warm-up 5% + cosine, clip 1.0; 10 epochs; batch 32; loss reduction mean; eps by smallest
value with <=10% noise; minPts 5; noise dropped (tail-filled farthest-first); window as the sample unit with scenario = mean of windows.

## Usage
```
export CUDA_VISIBLE_DEVICES=...   # GPU free
python vfmsel_recon.py finetune --out OUT        # OUT/lora.pt, OUT/embeddings.npz (names, windows, scenario_emb, window_emb fp16), config.json
python vfmsel_recon.py embed --out OUT0          # frozen encoder ('w/o FT' arm, Table II analogue)
python vfmsel_recon.py smoke                     # CPU smoke tests
```
```python
from vfmsel_recon import rank, take_budget
order = rank(scenario_emb, windows, labeled, B_windows)       # unlabelled indices, prefix = proportional allocation
chosen = take_budget(order, windows, B_windows)
```
Smoke results (CPU, executed): synthetic 5-blob pool: eps 0.486, 5 clusters, selected 2,573 windows for budget 2,583, cluster shares
tracked the pool shares; Eq. 7 exactness check passed; tiny fine-tune (8 windows at 64x160, 3 steps, same views, lr 2e-3) loss 1.879 -> 1.780 -> 1.547.
Not done: any real fine-tune, resource/batch-size measurement at 256x640, and the check that 'paper' denominator trains stably for 10 epochs.
