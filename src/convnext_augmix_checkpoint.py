"""Activation checkpointing for ConvNeXt-Tiny + AugMix (Phase 3 v2).

Adapted from the supervisor's reference (docs: convnext_augmix_checkpoint_reference.py). Approved ONLY for
ConvNeXt-Tiny + AugMix, where the 3-view batch (32 images = 96 views) does not fit in 6 GB otherwise.
It changes memory use and speed, not the computation: checkpointed modules are recomputed in the backward pass
(use_reentrant=False) and the RNG state is restored first (preserve_rng_state=True), so stochastic-depth draws are
identical in the forward and in the recomputation. Loss, optimizer, batch size and steps are unchanged.

Granularity: the reference checkpointed each of the 8 `model.features` stages. With 96 views the backward pass of
the 9-block stage still ran out of memory on the 6 GB GPU (one-step test, 15 Dec), so each ConvNeXt block (CNBlock,
18 in total) is checkpointed separately; the stem and the 3 downsampling layers run normally.
"""
import numpy as np

if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "int_"):
    np.int_ = np.int64

from torch import nn
from torch.utils.checkpoint import checkpoint
from torchvision.models.convnext import CNBlock

ACTIVATION_CHECKPOINTING_TAG = "features_non_reentrant_rng_preserved"
ACTIVATION_CHECKPOINTING_GRANULARITY = "per_cnblock (18 CNBlocks; stem and downsampling layers not checkpointed)"


def uses_activation_checkpointing(model_name, strategy):
    """The only gated branch: ConvNeXt-Tiny trained with AugMix."""
    return model_name == "convnext_tiny" and strategy == "augmix"


def _ckpt(module, x):
    return checkpoint(module, x, use_reentrant=False, preserve_rng_state=True)


def forward_convnext_augmix(model, images, *, checkpoint_enabled=False):
    if not checkpoint_enabled or not model.training:
        return model(images)
    # torchvision ConvNeXt: model.features -> model.avgpool -> model.classifier
    x = images
    n_ckpt = 0
    for feature_stage in model.features:
        if isinstance(feature_stage, nn.Sequential) and all(isinstance(b, CNBlock) for b in feature_stage):
            for block in feature_stage:
                x = _ckpt(block, x)
                n_ckpt += 1
        else:
            x = feature_stage(x)
    if n_ckpt != 18:
        raise RuntimeError(f"Expected 18 ConvNeXt-Tiny blocks to checkpoint, found {n_ckpt}")
    return model.classifier(model.avgpool(x))
