# VAAL with the official code (Sinha et al., ICCV 2019, arXiv 1904.00370v3)

**Evidence level: Faithful Adaptation.** Official VAE, Discriminator, AdversarySampler and training objective, applied to frames
instead of CIFAR images. The only things changed are the data plumbing (frames, scenario aggregation) and the removal of the task model.

Files: `vaal_official.py` (API), `precompute_vaal_cache.py`, `test_vaal_official.py` + `validation_vaal.json`, `vendor/vaal/` (copies of the
official `model.py`, `sampler.py`, `solver.py`, LICENSE, from `z_Reference/repos/vaal` HEAD; `model.py` and `sampler.py` are BYTE-IDENTICAL and are imported;
`solver.py` is kept only for reference, it is not imported). Nothing under `z_Reference/repos` was touched.

## API
- `cache_frames(scenario_dirs, cache_dir=official/cache_vaal32, size=32)` : resize once, one uint8 npy `(W,32,32,3)` per scenario. All 4,314 pool-train scenarios
  (80,107 frames) are already cached (`precompute_vaal_cache.py`, 22 s; reload is milliseconds).
- `frame_scores(dirs, labeled_idx, seed, device, **hp)` -> list of per-scenario arrays with D(mu) of each frame (NaN for labelled scenarios; only unlabelled
  frames are scored, as sampler.py). `return_models=True` also returns (vae, disc, unlabelled frames).
- `rank(dirs, labeled_idx, n, seed=0, device='cpu', **hp)` -> n distinct unlabelled scenario indices, lowest mean D(mu) first (`rank_from_scores` is the aggregation).
  Budget in windows: take the prefix of `rank` until the summed window count (`frames per scenario = F-2`) reaches the budget.
- Frame of a window = last frame of each sliding 3-frame window = `sorted(rgb_front/*.jpg)[2:]` (F files -> F-2 windows, matches pool.json `windows`).
- `device='cuda:k'` works (we call `torch.cuda.set_device` because the official `VAE.reparameterize` uses `.cuda()`).

## Unchanged from official
`model.VAE(z_dim=32)` and `model.Discriminator(32)` (3-layer MLP 512-512-1, sigmoid), kaiming init, `solver.vae_loss` (MSE mean + beta * KLD summed over batch and
latent), the VAE step (labelled + unlabelled recon/KL + adversary_param * [BCE(D(mu_L),1)+BCE(D(mu_U),1)]), the D step (BCE(D(mu_L),1)+BCE(D(mu_U),0), VAE under no_grad),
the batch-resampling quirks between inner steps, `num_vae_steps=2`, `num_adv_steps=1`, Adam 5e-4 for VAE and D, batch 128, 100 epochs with
`iterations = num_labelled_images * epochs // batch_size`, `beta=1`, `adversary_param=1`, `z_dim=32`, inputs normalised to [-1,1] (cifar_transformer), the selection
rule of `sampler.AdversarySampler` (score = D(mu), lowest first), VAE/D re-initialised every round (new call = new models), and scoring with the VAE still in train mode
(BatchNorm batch statistics, shuffled batches) exactly as main.py/solver.py do (`score_bn='eval'` is available).

## Changes and why
1. **Resolution 32x32 (hard-coded).** `fc_mu = Linear(1024*2*2, z)` after four stride-2 convs and the decoder (4x4 -> 32x32) fix the input at 32x32 (the file's
   64x64 comments are stale). Frames are squashed (no crop, antialiased bilinear) to 32x32. Fine detail (small actors, far vehicles) is lost; this is what the official
   architecture can see.
2. **No task model.** The solver's task-model step is independent of VAE/D and selection never uses it (spec: "T never used for selection"), so it is dropped.
3. **Image = last frame of each window; unit = scenario.** The official selects images; we score every unlabelled frame, scenario score = mean of its frame scores
   (not in the paper). Labelled set = all frames of labelled scenarios; unlabelled pool = all frames of unlabelled scenarios (frame batches are not balanced per scenario,
   long scenarios contribute more frames to training).
4. Epoch accounting uses the labelled FRAME count; a pool with fewer than one batch of frames is sampled with replacement. `drop_last=True`-style cycling is replicated with numpy
   (own seeded RNG) instead of DataLoader+SubsetRandomSampler.
5. BCELoss targets are shaped (B,) with outputs `.view(-1)`; the official broadcasts (B,1) vs (B,), which for constant targets equals the same mean.
6. `torch.manual_seed(seed)` for reproducibility (official unseeded). `init.kaiming_normal` DeprecationWarning from the vendored model is left as is.

## Left open by paper/code (our defaults in brackets)
latent d is per-dataset in the paper (32 CIFAR / 64 Caltech,ImageNet / 128 BDD,Cityscapes) [32, the code default]; lambda2 1/10/25 per dataset [1, code default];
lr 5e-4 (paper Table) = code; beta=1; batch 64 (paper, cls) vs 128 (code) [128]; epochs 100 (table) vs 50 (text, segmentation) [100]; D depth ("5-layer" paper vs 3 linear in code) [code];
paper says Adam for the task net, code SGD (irrelevant here); image resolution for non-CIFAR data (not stated; ImageNet/BDD would not fit this architecture); how a
scenario/video is scored (ours: mean); max iterations (we expose `max_iters`, default none).

## Validation (CPU, `CUDA_VISIBLE_DEVICES=''`, results in `validation_vaal.json`)
- (a) Selection rule: the unmodified vendored `AdversarySampler.sample` and our `argsort(D)[:n]` on identical D(mu) outputs return the same set AND the same order: **PASS**.
- (b) Synthetic sanity: labelled = 96 warm-gradient frames; unlabelled pool = 48 gradient-like + 48 cold-checker frames (24 jpg scenarios x 8 windows through the real
  `cache_frames -> frame_scores -> rank_from_scores` path). After 300 iterations: mean D 0.645 (labelled-like) vs 0.592 (different); frame AUC 1.0; the official sampler picks 48/48
  frames from the different half; `rank` selects exactly the 6 different scenarios. **PASS, but with test-only hp** `beta=0.01, adversary_param=25, batch 16, 300 iters`.
  **Caveat (honest):** with the official defaults (beta=1, adversary_param=1) at this tiny scale (300-500 iterations) D stays near 0.5 and the direction is not reliable
  (AUC 0.69 train-BN / 0.15 eval-BN at 500 it, bs16; beta=0.01 alone and adversary_param=25 alone gave inverted AUC 0.0). The summed KLD (x beta=1) dominates the loss and
  keeps mu near 0 early; the official runs use thousands of iterations on 5-10k images. On the real pool (>=6k iterations per round) the defaults are used but
  this test does NOT show that defaults separate distributions; if real-round D(mu) is near-constant (std < ~0.01) lower beta / raise adversary_param (paper uses 10-25 for non-CIFAR).
- Real-frame smoke test: 60 real pool-train scenarios, 10 labelled, 5 iterations: runs end to end, returns 10 distinct unlabelled indices.

## Time (this machine, shared, load avg ~13-20)
- Cache all 4,314 scenarios: 22 s (once); cached reload ~ms/scenario.
- CPU training: ~1.5-2 s per iteration at batch 128 (2 VAE steps + 1 D step; 3 sampled pairs); the 24-core CPU is shared. Round 1 (10% = ~430 scenarios ~ 8k frames
  -> ~6,250 iterations) would be ~2.5 h on CPU. **GPU time not measured** (both GPUs busy); on an idle GPU this tiny 32x32 network should be minutes, to be measured when a GPU is free.
  Scoring ~80k frames is a few forward passes (~1 min CPU).
- Test suite (tiny data, 300 iters bs16): ~2.5 min CPU.
