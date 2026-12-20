# Correction note: activation checkpointing records (Phase 3 v2)

DRAFT, 2026-12-19. The original files are unchanged; this note says how to read them.

## Summary

- The five ConvNeXt-Tiny + AugMix runs (seeds 42-46) were trained **with** activation checkpointing, **per CNBlock**
  (18 blocks; the stem and the downsampling layers were not checkpointed). The other 40 runs did not use it.
- The authoritative records are the run configs, `results/phase3_v2/runs/*/config.json`.
- `training_settings.*.gradient_checkpointing = null` in the 15 held-out manifests does **not** mean "off". The field
  carries no information and should be ignored.

## ConvNeXt-Tiny + AugMix runs: values in config.json

| Run | activation_checkpointing | activation_checkpointing_granularity | Peak GPU memory, allocated / reserved (GiB) | Training start |
|---|---|---|---|---|
| `convnext_tiny_augmix_seed42` | `features_non_reentrant_rng_preserved` | `per_cnblock (18 CNBlocks; stem and downsampling layers not checkpointed)` | 2.655 / 3.318 | 2026-12-15 15:08:45 |
| `convnext_tiny_augmix_seed43` | `features_non_reentrant_rng_preserved` | `per_cnblock (18 CNBlocks; stem and downsampling layers not checkpointed)` | 2.655 / 3.318 | 2026-12-15 21:17:42 |
| `convnext_tiny_augmix_seed44` | `features_non_reentrant_rng_preserved` | `per_cnblock (18 CNBlocks; stem and downsampling layers not checkpointed)` | 2.655 / 3.318 | 2026-12-15 23:52:58 |
| `convnext_tiny_augmix_seed45` | `features_non_reentrant_rng_preserved` | `per_cnblock (18 CNBlocks; stem and downsampling layers not checkpointed)` | 2.655 / 3.318 | 2026-12-16 02:36:01 |
| `convnext_tiny_augmix_seed46` | `features_non_reentrant_rng_preserved` | `per_cnblock (18 CNBlocks; stem and downsampling layers not checkpointed)` | 2.655 / 3.318 | 2026-12-16 05:11:32 |

SHA-256 of `model_weights.pth`, computed again for this note; each equals the value in the held-out manifest of the same seed:

| Run | SHA-256 |
|---|---|
| `convnext_tiny_augmix_seed42` | `0563d21fae56fc2d4c866ced2f5e9cfe0c6153a1c9d5209af0dc471161df3275` |
| `convnext_tiny_augmix_seed43` | `6eacd5766db59fabee15c0e69089d0c46bced9260ea73804621f0791a57cfa68` |
| `convnext_tiny_augmix_seed44` | `7960b5bc1b49d85095bf6f30a3bcfb7cfb0a30d9e612d53523e2f40342cd240f` |
| `convnext_tiny_augmix_seed45` | `bf23932a79bca44879ba8c92e0003031bfe8bda306a35f2ff62491558c591a1a` |
| `convnext_tiny_augmix_seed46` | `517ffbea5b109a2baae264c7aee2d08bd9f483e879229585602b55214ad73613` |

## Why the manifests contain null

`src/eval_unseen_corruptions_v2.py`, line 266, copies the training settings with `configs[s].get(k)` for a list of keys
that includes `"gradient_checkpointing"`. `src/train_phase3.py` writes the setting as `"activation_checkpointing"` (lines 230-231),
and no run config has a key called `gradient_checkpointing`. `dict.get` returns `None` for a missing key without an error, and JSON
stores it as `null`. All 45 entries (15 manifests x 3 strategies) are therefore null, including the five checkpointed runs.
The evaluated weights and the metrics are not affected: the value is only copied into the manifest, and checkpointing is inactive in evaluation.

## Status of each record

| Record | Status | Comment |
|---|---|---|
| `runs/convnext_tiny_augmix_seed42..46/config.json` | Correct | Read both fields together, see "Stage-level or block-level" |
| `runs/*/config.json`, other 40 runs | Incomplete | Fields absent, not `false`. These runs were trained 7-11 Dec, before the fields and the checkpointing code were added (first used 15 Dec), so absent means "not used" |
| `unseen_validation/*/heldout_eval_manifest.json` (15) | Wrong field name | `gradient_checkpointing: null` everywhere; misleading for the 5 ConvNeXt-Tiny AugMix entries |
| `validation_evaluation/*/eval_config.json` (19) | Incomplete | Checkpointing not mentioned |
| `validation_evaluation/*/effective_settings_comparison.csv` (19) | Incomplete | No checkpointing column, so the 5 `convnext_tiny_seed4x_3strategies` tables do not show that AugMix was trained with it |
| `convnext_augmix_checkpoint_step_test/step_test.json` | Correct | Same tag and granularity as the run configs |
| `step_ab_report.md` | Correct, one imprecise sentence | "recorded in each run's config" holds for the five ConvNeXt-Tiny + AugMix runs only |
| `README.md` | Incomplete | Checkpointing not mentioned ("checkpoint" there means saved weights) |

## Stage-level or block-level

- The supervisor's reference helper checkpoints each of the 8 `model.features` stages. With 96 views this ran out of memory in the backward pass on the 6 GB GPU (Step B, first attempt).
- All five final runs use block-level checkpointing: each of the 18 CNBlocks separately, with the same `use_reentrant=False` and `preserve_rng_state=True`.
- The tag `features_non_reentrant_rng_preserved` is the one proposed in the stage-level reference and was kept unchanged.
  On its own it can be read as stage-level. `activation_checkpointing_granularity` gives the actual setting.
- No record states that a final run was stage-level.

## Suggested wording for the report

> ConvNeXt-Tiny with AugMix was trained with activation checkpointing applied to each of the 18 ConvNeXt blocks
> (non-reentrant, RNG state preserved) because the 96-view batch did not fit in 6 GB of GPU memory. No other run used it.
> Batch size, loss, optimizer and number of steps were unchanged. In the one-step test, checkpointing on and off gave identical
> loss and gradients when both were run in the same 4 chunks of 8 images with stochastic depth on.
