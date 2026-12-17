"""One complete ConvNeXt-Tiny + AugMix optimizer step (32 images = 96 views) with activation checkpointing,
plus a checkpointing-on vs checkpointing-off consistency check on the same batch. No training run is created.

Real step (exactly as in training): pretrained ConvNeXt-Tiny, seed 42, batch 32 x 3 AugMix views, CE + 12 * JSD,
stochastic depth on, grad clip 1.0, Adam lr 0.001, checkpointing on. Logs peak GPU memory, CE/JSD/total loss,
gradient norm and step time.

Consistency (the full 96-view batch does not fit without checkpointing, so the "off" side runs in 4 chunks of
8 images; CE and JSD are per-image means, so the mean of the chunk losses equals the full-batch loss):
  E1 stochastic depth off: checkpointing on, full batch  vs  checkpointing off, 4 chunks  -> equal up to float rounding
  E2 stochastic depth on : checkpointing on, 4 chunks    vs  checkpointing off, 4 chunks  (same RNG) -> identical

Usage: py -3.11 src/verify_convnext_checkpoint_step.py
Output: results/phase3_v2/convnext_augmix_checkpoint_step_test/ (refuses to run if it exists)
"""
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "int_"):
    np.int_ = np.int64

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.ops import StochasticDepth

from convnext_augmix_checkpoint import ACTIVATION_CHECKPOINTING_GRANULARITY, ACTIVATION_CHECKPOINTING_TAG
from phase3_data import (
    BASE_DIR, NUM_CLASSES, AugMixGTSRBSubset, configure_cudnn_determinism, create_model, get_data,
    get_run_environment, set_seed,
)
from train_phase3 import compute_augmix_loss

OUT_DIR = os.path.join(BASE_DIR, "results", "phase3_v2", "convnext_augmix_checkpoint_step_test")
SEED, BATCH, CHUNKS, LR, GRAD_CLIP, JSD_WEIGHT = 42, 32, 4, 0.001, 1.0, 12.0
RNG_SEED_FOR_STEP = 1234
# "Nearly identical" thresholds for E1 (only float summation order differs)
TOL_LOSS_REL, TOL_GNORM_REL, TOL_GRAD_REL_L2 = 1e-4, 1e-3, 1e-2


def gib(x):
    return round(x / 2**30, 3)


def set_stochastic_depth(model, on, original):
    for m, p in zip([m for m in model.modules() if isinstance(m, StochasticDepth)], original):
        m.p = p if on else 0.0


def forward_backward(model, views, labels, criterion, device, ckpt, chunks):
    """Accumulates d(mean loss) over `chunks` equal image chunks; returns loss parts as Python floats."""
    n = labels.size(0) // chunks
    tot = ce = jsd = 0.0
    for c in range(chunks):
        sl = slice(c * n, (c + 1) * n)
        loss, ce_v, jsd_v = compute_augmix_loss(model, [v[sl] for v in views], labels[sl], criterion,
                                                JSD_WEIGHT, device, checkpoint_enabled=ckpt)
        (loss / chunks).backward()
        tot += loss.item() / chunks
        ce += ce_v / chunks
        jsd += jsd_v / chunks
    return {"loss": tot, "ce": ce, "jsd": jsd}


def flat_grads(model):
    return torch.cat([p.grad.detach().reshape(-1).double().cpu() for p in model.parameters() if p.grad is not None])


def run_variant(model, init_state, sd_orig, views, labels, criterion, device, ckpt, chunks, sd_on):
    model.load_state_dict(init_state)
    model.train()
    set_stochastic_depth(model, sd_on, sd_orig)
    model.zero_grad(set_to_none=True)
    torch.manual_seed(RNG_SEED_FOR_STEP)
    torch.cuda.manual_seed_all(RNG_SEED_FOR_STEP)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    parts = forward_backward(model, views, labels, criterion, device, ckpt, chunks)
    torch.cuda.synchronize()
    parts["fwd_bwd_sec"] = round(time.perf_counter() - t0, 3)
    parts["peak_allocated_gib"] = gib(torch.cuda.max_memory_allocated())
    g = flat_grads(model)
    parts["grad_norm"] = g.norm().item()
    parts["finite"] = bool(np.isfinite(parts["loss"]) and torch.isfinite(g).all().item())
    return parts, g


def compare(a, ga, b, gb):
    diff = (ga - gb)
    return {
        "loss_abs_diff": abs(a["loss"] - b["loss"]),
        "loss_rel_diff": abs(a["loss"] - b["loss"]) / max(abs(b["loss"]), 1e-12),
        "ce_abs_diff": abs(a["ce"] - b["ce"]),
        "jsd_abs_diff": abs(a["jsd"] - b["jsd"]),
        "grad_norm_rel_diff": abs(a["grad_norm"] - b["grad_norm"]) / max(b["grad_norm"], 1e-12),
        "grad_rel_l2_diff": (diff.norm() / max(gb.norm().item(), 1e-12)).item(),
        "grad_max_abs_diff": diff.abs().max().item(),
        "bitwise_identical": bool(torch.equal(ga, gb) and a["loss"] == b["loss"]),
    }


def main():
    if not torch.cuda.is_available():
        sys.exit("[ABORT] CUDA is required for this test.")
    if os.path.exists(OUT_DIR):
        sys.exit(f"[ABORT] {OUT_DIR} already exists; refusing to overwrite.")
    device = torch.device("cuda")
    set_seed(SEED)
    cudnn_flags = configure_cudnn_determinism()

    full, train_idx, _, split_info = get_data("v2", split_seed=42)
    ds = AugMixGTSRBSubset(full, train_idx, severity=3, mixture_width=3, chain_depth=-1, alpha=1.0, all_ops=False)
    gen = torch.Generator()
    gen.manual_seed(SEED)
    views, labels = next(iter(DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=0, generator=gen)))
    assert len(views) == 3 and labels.size(0) == BATCH
    n_views = sum(v.size(0) for v in views)

    model = create_model("convnext_tiny", num_classes=NUM_CLASSES, pretrained=True).to(device)
    init_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sd_orig = [m.p for m in model.modules() if isinstance(m, StochasticDepth)]
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    result = {"created_at": datetime.now().isoformat(timespec="seconds"), "images": BATCH, "views": n_views,
              "activation_checkpointing": ACTIVATION_CHECKPOINTING_TAG,
              "activation_checkpointing_granularity": ACTIVATION_CHECKPOINTING_GRANULARITY, "split_sha256": split_info["split_sha256"],
              "batch_source": "first shuffled AugMix training batch, DataLoader generator seed 42, num_workers 0",
              "stochastic_depth_prob_range": [min(sd_orig), max(sd_orig)], "stochastic_depth_layers": len(sd_orig),
              **cudnn_flags}

    # ---- 1) the real optimizer step (as in training) ----
    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    loss, ce_v, jsd_v = compute_augmix_loss(model, views, labels, criterion, JSD_WEIGHT, device, checkpoint_enabled=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP).item()
    optimizer.step()
    torch.cuda.synchronize()
    step_sec = time.perf_counter() - t0
    params_finite = all(torch.isfinite(p).all().item() for p in model.parameters())
    result["real_step"] = {
        "loss_total": loss.item(), "loss_ce": ce_v, "loss_jsd": jsd_v, "jsd_weight": JSD_WEIGHT,
        "grad_norm_before_clip": grad_norm, "grad_clip": GRAD_CLIP,
        "step_time_sec_incl_warmup": round(step_sec, 3),
        "peak_gpu_allocated_gib": gib(torch.cuda.max_memory_allocated()),
        "peak_gpu_reserved_gib": gib(torch.cuda.max_memory_reserved()),
        "gpu_total_gib": gib(torch.cuda.get_device_properties(0).total_memory),
        "finite": bool(np.isfinite(loss.item()) and np.isfinite(grad_norm) and params_finite),
        "optimizer": "Adam", "lr": LR,
    }
    print("real step:", json.dumps(result["real_step"], indent=1))
    del loss, optimizer
    torch.cuda.empty_cache()

    # ---- 2) consistency on the same batch, same initial weights ----
    v = lambda **kw: run_variant(model, init_state, sd_orig, views, labels, criterion, device, **kw)
    e1_on, g1_on = v(ckpt=True, chunks=1, sd_on=False)
    e1_off, g1_off = v(ckpt=False, chunks=CHUNKS, sd_on=False)
    e1 = compare(e1_on, g1_on, e1_off, g1_off)
    del g1_on, g1_off
    e2_on, g2_on = v(ckpt=True, chunks=CHUNKS, sd_on=True)
    e2_off, g2_off = v(ckpt=False, chunks=CHUNKS, sd_on=True)
    e2 = compare(e2_on, g2_on, e2_off, g2_off)
    # repeat of the timed full-batch step without first-call warm-up (stochastic depth on, as in training)
    e3, _ = v(ckpt=True, chunks=1, sd_on=True)
    result["consistency"] = {
        "E1_stochastic_depth_off": {"ckpt_on_full_batch": e1_on, "ckpt_off_4x8_images": e1_off, "diff": e1},
        "E2_stochastic_depth_on_same_rng": {"ckpt_on_4x8_images": e2_on, "ckpt_off_4x8_images": e2_off, "diff": e2},
        "repeat_full_batch_ckpt_on_fwd_bwd": e3,
    }
    checks = {
        "fits_full_batch_no_oom": True,
        "finite": result["real_step"]["finite"] and all(x["finite"] for x in (e1_on, e1_off, e2_on, e2_off, e3)),
        "E1_nearly_identical": e1["loss_rel_diff"] < TOL_LOSS_REL and e1["grad_norm_rel_diff"] < TOL_GNORM_REL
                               and e1["grad_rel_l2_diff"] < TOL_GRAD_REL_L2,
        "E2_nearly_identical": e2["loss_rel_diff"] < TOL_LOSS_REL and e2["grad_norm_rel_diff"] < TOL_GNORM_REL
                               and e2["grad_rel_l2_diff"] < TOL_GRAD_REL_L2,
        "tolerances": {"loss_rel": TOL_LOSS_REL, "grad_norm_rel": TOL_GNORM_REL, "grad_rel_l2": TOL_GRAD_REL_L2},
    }
    checks["PASS"] = all(checks[k] for k in ("fits_full_batch_no_oom", "finite", "E1_nearly_identical", "E2_nearly_identical"))
    result["checks"] = checks
    result["environment"] = get_run_environment()

    os.makedirs(OUT_DIR)
    with open(os.path.join(OUT_DIR, "step_test.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("E1:", json.dumps(e1), "\nE2:", json.dumps(e2), "\nchecks:", json.dumps(checks))
    print("PASS" if checks["PASS"] else "FAIL", "->", os.path.relpath(OUT_DIR, BASE_DIR))
    sys.exit(0 if checks["PASS"] else 2)


if __name__ == "__main__":
    main()
