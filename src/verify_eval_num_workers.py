"""Checks that the validation evaluation does not depend on the DataLoader's num_workers.

The corrupted validation images are seeded per image (seed_offset + local index + N * condition_id), so the worker
count should not change the pixels or the predictions. This test builds the same datasets as eval_phase3_val.py
(full v2 validation split, so the seed formula is unchanged), takes a fixed subset of images, and compares
num_workers=0 with num_workers=4 (the setting used by all evaluations so far):
  - input tensors bitwise, per image and condition
  - logits and predicted labels of one trained checkpoint (default: convnext_tiny_augmix_seed42), bitwise
No result folder of the project is changed; the report goes to a new folder.

Usage: py -3.11 src/verify_eval_num_workers.py [--run convnext_tiny_augmix_seed42] [--n-images 512]
Output: results/phase3_v2/num_workers_check/num_workers_check.json (refuses to run if the folder exists)
"""
import argparse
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
from torch.utils.data import DataLoader, Subset

from phase3_data import (
    BASE_DIR, CORRUPTIONS, NUM_CLASSES, CorruptedValGTSRB, configure_cudnn_determinism, create_model, get_data,
    get_run_environment, set_seed,
)

BATCH_SIZE = 64  # as in eval_phase3_val.py
RUNS = os.path.join(BASE_DIR, "results", "phase3_v2", "runs")
OUT_DIR = os.path.join(BASE_DIR, "results", "phase3_v2", "num_workers_check")
CONDITIONS = [(None, 0)] + [(c, s) for c in CORRUPTIONS for s in (3, 5)]


def run(model, ds, workers, device):
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=workers)
    xs, logits = [], []
    with torch.no_grad():
        for images, _labels, _ids in loader:
            xs.append(images.clone())
            logits.append(model(images.to(device)).float().cpu())
    return torch.cat(xs), torch.cat(logits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="convnext_tiny_augmix_seed42")
    ap.add_argument("--n-images", type=int, default=512)
    args = ap.parse_args()
    if os.path.exists(OUT_DIR):
        sys.exit(f"[ABORT] {OUT_DIR} already exists; refusing to overwrite.")
    run_dir = os.path.join(RUNS, args.run)
    cfg = json.load(open(os.path.join(run_dir, "config.json"), encoding="utf-8"))

    set_seed(42)
    cudnn_flags = configure_cudnn_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full, _, val_indices, split_info = get_data("v2", split_seed=42)
    step = max(1, len(val_indices) // args.n_images)
    local = list(range(0, len(val_indices), step))[: args.n_images]

    model = create_model(cfg["model"], num_classes=NUM_CLASSES, pretrained=False)
    model.load_state_dict(torch.load(os.path.join(run_dir, "model_weights.pth"), map_location="cpu", weights_only=True))
    model.to(device).eval()

    results, t0 = [], time.time()
    for c_name, sev in CONDITIONS:
        ds = Subset(CorruptedValGTSRB(full, val_indices, corruption_name=c_name, severity=max(sev, 1)), local)
        x0, l0 = run(model, ds, 0, device)
        x4, l4 = run(model, ds, 4, device)
        r = {
            "condition": "clean" if c_name is None else f"{c_name}_s{sev}",
            "images": len(local),
            "inputs_bitwise_equal": bool(torch.equal(x0, x4)),
            "inputs_max_abs_diff": (x0 - x4).abs().max().item(),
            "logits_bitwise_equal": bool(torch.equal(l0, l4)),
            "logits_max_abs_diff": (l0 - l4).abs().max().item(),
            "predictions_equal": bool(torch.equal(l0.argmax(1), l4.argmax(1))),
        }
        results.append(r)
        print(json.dumps(r))
    passed = all(r["inputs_bitwise_equal"] and r["predictions_equal"] for r in results)
    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"), "checkpoint": args.run,
        "compared": "num_workers 0 vs 4", "batch_size": BATCH_SIZE, "images_per_condition": len(local),
        "image_selection": f"every {step}th image of the v2 validation split (local index), first {len(local)}",
        "conditions": [r["condition"] for r in results], "split_sha256": split_info["split_sha256"],
        "runtime_sec": round(time.time() - t0, 1), "results": results, "PASS": passed, **cudnn_flags,
        "environment": get_run_environment(),
    }
    os.makedirs(OUT_DIR)
    with open(os.path.join(OUT_DIR, "num_workers_check.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("PASS" if passed else "FAIL", "->", os.path.relpath(OUT_DIR, BASE_DIR))
    sys.exit(0 if passed else 2)


if __name__ == "__main__":
    main()
