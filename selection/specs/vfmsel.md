# VFMSEL spec: Subset Selection via Fine-Tuned Vision Foundation Model + DBSCAN

Source: Keser, Simsek, Karacor, Knoll, "Subset Selection for Autonomous Driving Datasets
via Fine-Tuning Vision Foundation Models", 2025 IEEE Intelligent Vehicles Symposium (IV),
Cluj-Napoca, pp. 2251-2256 (DOI 10.1109/IV64158.2025.11097819). Text: /tmp/vfm/r.txt.
Official code: NOT FOUND. The PDF gives no code link (only footnote to openai/CLIP) and a web
search of IEEE/TUM pages found no repo. So no code can be quoted. Selection logic below is
quoted from the paper text (Sec. III-B), not from code.

## 1. Summary
Two-stage, label-free (self-supervised) selection. (1) Fine-tune the CLIP image encoder with a
multi-view contrastive loss so augmented views of the same image embed close together. (2) Embed
every training image with the fine-tuned encoder, L2-normalise, run DBSCAN, and within each
DBSCAN cluster keep the floor(alpha*|C_j|) samples closest (cosine) to the cluster centroid.
Evaluated on Cityscapes (2,975 train imgs) semantic segmentation, DeepLabV3+; beats random
selection at 10/25/50%. It is a diversity/redundancy-removal method; no task loss or labels used.

## 2. Exact algorithm (paper)
Setup: D = {x_i}, i=1..N, x_i in R^{HxWx3}. Encoder f_theta: R^{HxWx3} -> R^d (eq 1).
Foundation model: CLIP (OpenAI); variants CLIP-RN50, CLIP-RN101, CLIP-ViT-B/16 (ViT-B/16 best;
Table II ablation uses RN101). Feature: image-encoder embedding of the whole image (CLIP space).
Stage A, fine-tuning (self-supervised, no labels):
 1. For each image make k stochastic views v_i^j = T(x_i), j=1..k (eq 2). T = augmentation.
    Augmentations named only in the Fig. 2 analysis: grayscale, color jitter, horizontal flip,
    posterize. Whether these are the training T, and the value of k: not stated.
 2. z_i^j = f_theta(v_i^j) (eq 3).
 3. Minimise (eq 4, as printed):
    L(theta) = - sum_{i=1..N} sum_{j=1..k} sum_{l=j+1..k}
      log [ exp( z_i^j . z_i^l / (|z_i^j||z_i^l| tau) ) /
            sum_{m != i} exp( z_i^j . z_m^l / (|z_i^j||z_m^l| tau) ) ]
    i.e. InfoNCE-style: positives = other views of same image, negatives = views of other images,
    cosine similarity, temperature tau>0. Value of tau, optimiser, lr, epochs, batch size, which
    layers are tuned (full vs partial), augmentation strengths: not stated.
Stage B, selection (run once on fine-tuned encoder):
 4. e_i = f_theta(x_i)/||f_theta(x_i)||_2 for all i; E = {e_i} (eq 5).
 5. DBSCAN on E with Euclidean radius eps and minPts (core point: |{q in E: ||e_p-e_q||_2<=eps}|
    >= minPts, eq 6). Points that are not core (and not reachable) are "outliers".
    eps, minPts values: not stated.
 6. For each cluster C_j: mu_j = (1/|C_j|) sum_{i in C_j} e_i (eq 7).
 7. S = union_j { top floor(alpha*|C_j|) samples of C_j closest to mu_j under cosine similarity },
    alpha in (0,1]. alpha in {0.1, 0.25, 0.5} -> 10/25/50% of D_train.
 Note: budget is realised via alpha per cluster (proportional allocation), so |S| ~ alpha*N
 minus rounding and minus outliers if they are dropped. Treatment of DBSCAN noise points
 (kept / dropped / topped-up) is not stated; how eps was tuned to hit exact budget: not stated.
Downstream protocol: DeepLabV3+ (MobileNetV3, ResNet50, ResNet101), CE loss, SGD momentum 0.9,
lr 0.01, wd 1e-4; metric mIoU on 500 val images. Epochs/schedule/crop: not stated.
Results (mIoU, MobileNetV3, 10/25/50%): Random .552/.618/.685; CLIP-ViT-B/16 .561/.639/.728.
Fine-tuning ablation (RN101): w/o FT .545/.620/.667 vs FT .556/.646/.691 (MobileNetV3).
No seeds / variance reported.

## 3. One-shot or iterative
One-shot. Fine-tune once, cluster once, pick S once at a fixed alpha. No rounds, no feedback from
the downstream model, no retraining between selections. The paper discusses online/dynamic
selection only as future work. Any iterative use in our 2-round protocol is OUR adaptation.

## 4. Inputs needed from our system vs availability
- Pool images/clips (RGB, ~4,300 variants, 50-250 frames each): AVAILABLE, unlabeled use only.
- A vision encoder to embed: AVAILABLE as V-JEPA 2.1 ViT-B/16 (768-d token per 3-frame window).
  Paper uses CLIP; we do not have/need CLIP (it could be added, but we keep our model).
- Augmentation function T for contrastive fine-tuning: must be written (torchvision), NOT in
  system yet. Fine-tune target = encoder LoRA (or a small projection head), AVAILABLE (LoRA).
- Labels of unselected variants: NOT needed and must not be used. Method is label-free: OK.
- Currently selected/labeled set (stage 1 random 10%): AVAILABLE; paper has no equivalent.
- DBSCAN (sklearn) and cosine top-k: trivial, available.
- Risk-tube predictions: not used by the paper's method.

## 5. Task-specific parts and proposed adaptation
Paper-specific: single images, CLIP, segmentation downstream, Cityscapes, one-shot from scratch.
Proposal (keeps method's essence: contrastive-FT embedding + DBSCAN + centroid-nearest per cluster):
 a. Embedding of a variant: for each variant take its window features (768-d encoder token per
    3-frame window), mean-pool over windows (optionally also temporal mean of L2-normed windows)
    -> one vector per variant, then L2-normalise. (Pooling choice is ours, not the paper's.)
 b. Contrastive FT (optional, flagged): positives = two augmented views (colour jitter, grayscale,
    horizontal flip, posterize as in Fig. 2, applied identically to all 3 frames of a window) of the
    same variant clip; negatives = other variants in batch; loss eq 4 with tau=0.07 (OUR choice,
    not stated in paper); LoRA parameters only, few epochs, on the whole unlabeled pool (4,300
    variants) or on pool minus labeled; no labels. Record whether FT is used as an ablation
    (paper's Table II shows FT helps by ~1-3 mIoU points).
    CAUTION: horizontal flip changes left/right semantics of risk; consider dropping flip for our task.
 c. Stage 2 round r (budget 10% of 4,300 = ~430 variants): candidate pool = unselected variants U.
    Run DBSCAN on embeddings of U (or of all variants, then restrict to U); per cluster pick
    floor(alpha*|C_j|) nearest to centroid with alpha chosen so total = budget; tune eps (binary
    search on eps with minPts fixed) until selected count ~ budget; fill remainder / handle noise by
    taking noise points round-robin (our rule; paper silent). Trim or top-up to exact budget.
 d. Round 2: refit nothing (paper is one-shot) OR recompute embedding with the retrained risk
    model's encoder; default = keep the fixed embedding and cluster U again after removing already
    chosen items (so the method stays label-free and non-adaptive). Document that this makes it a
    non-adaptive diversity baseline; its rounds differ only by the shrinking candidate pool.
 e. Optionally exclude clusters already well represented in the labeled set (our extension, would
    deviate from paper): not default.
 f. Seeds: DBSCAN is deterministic; vary seeds only via FT and the stage-1 random 10%.

## 6. Unsure / not stated
- Official code: none found; every hyperparameter below is not stated: k (views), tau, augmentation
  set used in training, optimiser/lr/epochs/batch size for FT, which CLIP layers are tuned,
  eps, minPts, outlier handling, how eps was set to meet the 10/25/50% budgets, image resolution
  / preprocessing, number of runs/seeds, segmentation training epochs.
- Eq 4 as printed has a sum over l=j+1..k with negatives of view l from other images; its exact
  normalisation (e.g. 1/k) is not stated; the typeset equation is garbled in the PDF text, check
  the PDF figure of eq (4) before coding.
- Whether DBSCAN noise samples are included in S: ambiguous (text says outliers are "isolated").
  Taking only cluster members would make |S| < alpha*N; our fill rule is a guess.
- The paper claims "outperforms full dataset" only for MobileNetV3 at 50% in table terms
  (.728 vs .727); differences are small and unreplicated (no variance).
- Related-work text cites Byerly et al. that far-from-centre samples are more informative, which
  contradicts the centroid-nearest choice; paper does not discuss this.
- Whether embedding a video variant by pooling is meaningful for risk objects (global scene
  similarity may not capture rare risk events): untested; risk-relevant diversity is not
  guaranteed by CLIP-space scene similarity.
