# Phase 3 v2: Steps A and B report (2026-12-15)

## Step A: held-out (unseen) corruption validation, supervisor's script

Command: `py -3.11 -X utf8 src/eval_unseen_corruptions_v2.py --model mobilenet_v3_large --seed 42` (defaults: batch 16, workers 0).
Syntax and import check passed. The run finished without errors in **2146 s (35.8 min)**.
Deterministic sample check: PASS (3 validation images x 15 conditions, max abs diff 0.0).
Output: `results/phase3_v2/unseen_validation/mobilenet_v3_large_seed42/` (heldout_metrics.csv, heldout_summary.csv,
heldout_per_image_predictions.csv, heldout_eval_manifest.json).

From `heldout_summary.csv` (validation split only, 15 conditions = 3 held-out families x 5 severities):

| Strategy | Mean held-out acc | Mean held-out Macro-F1 | Worst condition acc |
|---|---|---|---|
| clean | 69.98 | 68.19 | 23.35 |
| augmix | 78.41 | 76.49 | 35.47 |
| mixed_corruption | 90.88 | 87.72 | 66.25 |

## Step B: one complete ConvNeXt-Tiny + AugMix optimizer step with activation checkpointing

Script: `src/verify_convnext_checkpoint_step.py`. Full output: `results/phase3_v2/convnext_augmix_checkpoint_step_test/step_test.json`.
Setting exactly as in training: pretrained ConvNeXt-Tiny, seed 42, 32 images = 96 AugMix views, CE + 12 x JSD,
stochastic depth on (18 layers, p 0.0 to 0.1), grad clip 1.0, Adam lr 0.001, cuDNN deterministic.

**First attempt, stage-level checkpointing (as in the reference, 8 `features` stages): CUDA OOM in `loss.backward()`**
(tried to allocate 442 MiB; PyTorch held 4.38 GiB allocated + 0.58 GiB reserved on the 6 GiB GPU). No output was written.

**Second attempt, block-level checkpointing (each of the 18 CNBlocks separately; `use_reentrant=False`,
`preserve_rng_state=True` unchanged; stem and downsampling layers not checkpointed): fits.**
This is recorded in each run's config as `activation_checkpointing = features_non_reentrant_rng_preserved` and
`activation_checkpointing_granularity = per_cnblock (18 CNBlocks; stem and downsampling layers not checkpointed)`.

| Quantity | Value |
|---|---|
| Peak GPU memory, allocated / reserved | 2.547 / 3.660 GiB (GPU 5.997 GiB) |
| Loss total / CE / JSD | 3.9009 / 3.8121 / 0.007402 |
| Gradient norm before clipping | 10.688 |
| Step time (forward + backward + clip + Adam), first call incl. warm-up | 2.045 s |
| Forward + backward, repeated full batch | 1.719 s |
| NaN / inf | none |

Checkpointing on vs off, same batch and same initial weights (without checkpointing the 96-view batch does not fit,
so the "off" side runs as 4 chunks of 8 images; CE and JSD are per-image means, so the chunk mean equals the full-batch loss):

| Comparison | Loss abs diff | Grad-norm rel diff | Grad rel L2 diff | Bitwise identical |
|---|---|---|---|---|
| E1, stochastic depth off: ckpt on (full batch) vs ckpt off (4 x 8) | 6.0e-08 | 2.4e-05 | 2.3e-04 | no (float summation order) |
| E2, stochastic depth on, same RNG: ckpt on (4 x 8) vs ckpt off (4 x 8) | 0 | 0 | 0 | yes |

Tolerances for "nearly identical": loss rel < 1e-4, grad-norm rel < 1e-3, grad rel L2 < 1e-2. Result: **PASS**.

Conditions for Step C (all met): full 32-image step fits (no OOM); loss and gradients finite; checkpointing on/off consistent.
Estimated training time per run: about 1.7 s/batch x 981 batches x 5 epochs, roughly 2.3 h (estimate, not measured).
