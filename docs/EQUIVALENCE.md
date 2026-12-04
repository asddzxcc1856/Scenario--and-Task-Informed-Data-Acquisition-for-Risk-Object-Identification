# Are the three training hosts equivalent? (s25 = RTX A5000, s15 = RTX 4090, HPC cp14 = RTX 4090)

Checked 2026-12-04. Everything below compares the HPC / s15 copies with the s25 originals.

| Item | Result |
|---|---|
| Code (`train.py`, `vjrisk/*.py`, `configs/*.yaml`, `third_party/`) | SHA-256 identical on the HPC. `vjrisk/data.py` differs only in the host-default path of `Deterministic_Base_Model` (normalised comparison identical) |
| Pretrained encoder `vjepa2_1_vitb_dist_vitG_384.pt` | SHA-256 identical (848a77c3...) |
| Training data (4,314 scenarios, rgb_front + boxes + risk_interval_H8_new + risk_id.json) | HPC: tarball SHA-256 identical (d37b824f...); s15: SHA-256 over all 270,519 files identical (50d822af...) |
| Python environment | HPC: tarball of the s25 `vjepa` env, SHA-256 identical (288b5b8a...) |
| Data order | **fixed**: `os.listdir` order depends on the filesystem, so `RiskWindows` now lists scenarios in sorted order on every host. Runs made before 2026-12-04 (stage-1 models, convergence study) used the host's own order |
| Loss curve, same job on s25 and s15 (S10 set, 300 updates, seed 0) | tracks step by step: max abs difference 0.017 over 15 logged steps (losses 0.20-1.01); GPU numerics (bf16, different cards) are the only remaining difference |
| Loss curve on cp14 (same 300-update task, seed 0) | max difference to s15 0.008 and to s25 0.014 over 15 logged steps (loss range 0.20-1.01); cp14 and s15 are both RTX 4090 and track each other closest. Passed 2026-12-04 |

Not identical bit for bit: results of the same job on different cards differ by GPU rounding, so a difference of about 0.01 Risk-IoU between hosts is expected noise (compare the seed-to-seed spread before reading anything into it). Evaluation always runs on s25.
