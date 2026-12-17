"""Evaluate held-out corruption families for GTSRB Phase 3 v2.

Place in: <project>/src/eval_unseen_corruptions_v2.py
Requires existing project src/phase3_data.py and completed v2 run checkpoints.

HARD BOUNDARIES:
  - Validation split ONLY; never access the official test split.
  - Training corruptions remain gaussian_noise/motion_blur/fog/brightness.
  - Held-out families: jpeg_compression/defocus_blur/snow (5 severities).
  - Original run folders and published results are never overwritten.
  - All strategies receive identical deterministic corrupted pixels.

Invocation from repository root:
  python src/eval_unseen_corruptions_v2.py --model mobilenet_v3_large --seed 42
"""

import argparse
import csv
import hashlib
import json
import os
import random
from collections import defaultdict
from datetime import datetime

import numpy as np

# imagecorruptions 1.1.2 uses these removed NumPy names on some NumPy versions.
if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "int_"):
    np.int_ = np.int64

import torch
from PIL import Image
from imagecorruptions import corrupt, get_corruption_names
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from phase3_data import (
    BASE_DIR, CORRUPTIONS as TRAIN_CORRUPTIONS, NUM_CLASSES,
    create_model, configure_cudnn_determinism,
    get_base_transforms, get_data, get_run_environment,
    set_seed, sha256_of_file,
)

HELD_OUT = ("jpeg_compression", "defocus_blur", "snow")
SEVERITIES = (1, 2, 3, 4, 5)
STRATEGIES = ("clean", "augmix", "mixed_corruption")
SPLIT_SEED = 42
CORRUPTION_SEED_BASE = 1_000_003  # independent from seen-corruption seed base 42
DEFAULT_RUNS_DIR = os.path.join(BASE_DIR, "results", "phase3_v2", "runs")
DEFAULT_OUTPUT_ROOT = os.path.join(BASE_DIR, "results", "phase3_v2", "unseen_validation")

assert len(set(HELD_OUT)) == len(HELD_OUT)
assert set(HELD_OUT).isdisjoint(TRAIN_CORRUPTIONS), "Held-out corruption is also in training!"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rel(path):
    return os.path.relpath(path, BASE_DIR).replace("\\", "/")


class HeldOutValDataset(Dataset):
    """Deterministic per-image corruption without changing the train/val split."""

    def __init__(self, base_dataset, val_indices, corruption, severity):
        if corruption not in HELD_OUT or severity not in SEVERITIES:
            raise ValueError("Unsupported held-out corruption/severity")
        self.base_dataset = base_dataset
        self.val_indices = val_indices
        self.corruption = corruption
        self.severity = severity
        self.resize, self.to_tensor_norm = get_base_transforms()
        self.condition_id = len(SEVERITIES) * HELD_OUT.index(corruption) + severity - 1

    def __len__(self):
        return len(self.val_indices)

    def __getitem__(self, local_idx):
        orig_idx = self.val_indices[local_idx]
        pil_image, label = self.base_dataset[orig_idx]
        arr = np.asarray(self.resize(pil_image).convert("RGB"), dtype=np.uint8)

        # Original index, not DataLoader iteration order, determines every random draw.
        image_seed = CORRUPTION_SEED_BASE + orig_idx + len(self.base_dataset) * self.condition_id
        prior_rng_state = np.random.get_state()
        try:
            np.random.seed(image_seed)
            altered = corrupt(arr, corruption_name=self.corruption, severity=self.severity)
        finally:
            np.random.set_state(prior_rng_state)

        altered = np.asarray(altered, dtype=np.uint8)
        return self.to_tensor_norm(Image.fromarray(altered).convert("RGB")), label, orig_idx


def validate_environment():
    available = set(get_corruption_names("all"))
    missing = set(HELD_OUT) - available
    if missing:
        raise RuntimeError(f"Missing imagecorruptions implementations: {sorted(missing)}")
    if set(HELD_OUT) & set(TRAIN_CORRUPTIONS):
        raise RuntimeError("Held-out types were accidentally added to the training list")
    print("Training corruptions (unchanged):", list(TRAIN_CORRUPTIONS))
    print("HELD-OUT only:", list(HELD_OUT))


def verify_runs(model_name, seed, split_info, runs_root):
    configs = {}
    ckpts = {}
    ref_keys = (
        "model", "seed", "data_version", "split_sha256", "split_seed",
        "train_samples", "val_samples", "epochs", "batch_size", "optimizer",
        "lr", "grad_clip_norm", "num_workers", "cudnn_deterministic",
        "cudnn_benchmark",
    )
    for strat in STRATEGIES:
        run_path = os.path.join(runs_root, f"{model_name}_{strat}_seed{seed}")
        config_path = os.path.join(run_path, "config.json")
        weights_path = os.path.join(run_path, "model_weights.pth")
        if not os.path.isfile(config_path) or not os.path.isfile(weights_path):
            raise FileNotFoundError(f"Incomplete {strat} run at {run_path}")
        config = load_json(config_path)
        if config.get("model") != model_name or config.get("seed") != seed:
            raise RuntimeError(f"Wrong model or seed in {config_path}")
        if config.get("data_version") != "v2" or config.get("split_sha256") != split_info["split_sha256"]:
            raise RuntimeError(f"Wrong dataset/split in {config_path}")
        if strat == "mixed_corruption":
            if set(config.get("mixed_corruptions") or []) != set(TRAIN_CORRUPTIONS):
                raise RuntimeError("Mixed-training corruption families differ from frozen protocol")
        if strat == "augmix" and config.get("loss") != "CrossEntropy + JSD":
            raise RuntimeError("AugMix JSD training was not recorded")
        configs[strat] = config
        ckpts[strat] = weights_path

    for key in ref_keys:
        vals = {st: configs[st].get(key) for st in STRATEGIES}
        if len({json.dumps(v, sort_keys=True) for v in vals.values()}) != 1:
            raise RuntimeError(f"Noncomparable shared setting {key}: {vals}")
    return configs, ckpts


def smoke_test_determinism(base, val_indices):
    # Covers all 15 named held-out conditions; no need to run trained models.
    sample_local_indices = [0, min(25, len(val_indices)-1), len(val_indices)-1]
    max_diff = 0.0
    for c in HELD_OUT:
        for sev in SEVERITIES:
            ds = HeldOutValDataset(base, val_indices, c, sev)
            for i in sample_local_indices:
                a, la, ia = ds[i]
                _ = np.random.random_sample(10)
                b, lb, ib = ds[i]
                if not torch.equal(a, b) or la != lb or ia != ib:
                    raise RuntimeError(f"Non-reproducible pixels: {c}, severity {sev}, index {i}")
                max_diff = max(max_diff, (a - b).abs().max().item())
    print(f"PASS deterministic sample check: 3 validation images x 15 conditions; max abs diff {max_diff}")


def evaluate_one(model, device, loader, pred_writer, model_name, seed, strat, corruption, severity, base):
    y_true, y_pred = [], []
    with torch.inference_mode():
        for images, labels, orig_idxs in tqdm(loader, desc=f"{model_name} {seed} {strat} {corruption}:{severity}", leave=False):
            preds = model(images.to(device)).argmax(dim=1).cpu().tolist()
            true_list = labels.tolist()
            idx_list = orig_idxs.tolist()
            for orig_idx, label, pred in zip(idx_list, true_list, preds):
                fname = os.path.basename(base._samples[orig_idx][0])
                track_id = f"{label}_{fname.split('_')[0]}"
                pred_writer.writerow([model_name, seed, strat, corruption, severity, orig_idx, track_id, label, pred])
            y_true.extend(true_list)
            y_pred.extend(preds)
    return {
        "Model": model_name,
        "Seed": seed,
        "Strategy": strat,
        "Corruption": corruption,
        "Severity": severity,
        "Accuracy": round(accuracy_score(y_true, y_pred) * 100, 4),
        "Macro-F1": round(f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0) * 100, 4),
        "N": len(y_true),
    }


def main():
    cli = argparse.ArgumentParser(description="Phase 3 v2: held-out corruption validation, never test")
    cli.add_argument("--model", required=True, choices=("resnet18", "mobilenet_v3_large", "convnext_tiny"))
    cli.add_argument("--seed", type=int, required=True, choices=(42, 43, 44, 45, 46))
    cli.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    cli.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    cli.add_argument("--batch-size", type=int, default=16)
    cli.add_argument("--num-workers", type=int, default=0)
    args = cli.parse_args()

    if args.batch_size <= 0 or args.num_workers < 0:
        cli.error("batch size must be positive and num-workers nonnegative")
    validate_environment()
    set_seed(42)  # evaluation corruption samples are independent of training seed
    configure_cudnn_determinism()

    base, _, val_indices, split_info = get_data("v2", split_seed=SPLIT_SEED)
    if len(base) != 39209 or len(val_indices) != 7830:
        raise RuntimeError("Dataset size/split mismatch; abort rather than silently altering protocol")
    configs, ckpts = verify_runs(args.model, args.seed, split_info, args.runs_dir)
    smoke_test_determinism(base, val_indices)

    output_dir = os.path.join(args.output_root, f"{args.model}_seed{args.seed}")
    if os.path.exists(output_dir):
        raise FileExistsError(f"Results already exist, refusing to overwrite: {output_dir}")
    os.makedirs(output_dir)

    out_preds = os.path.join(output_dir, "heldout_per_image_predictions.csv")
    rows = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(out_preds, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["Model", "Seed", "Strategy", "Corruption", "Severity", "Orig_Train_Idx", "Track_ID", "True_Label", "Predicted_Label"])
        for strat in STRATEGIES:
            print("Loading", args.model, strat, "seed", args.seed, rel(ckpts[strat]))
            model = create_model(args.model, num_classes=NUM_CLASSES, pretrained=False)
            model.load_state_dict(torch.load(ckpts[strat], map_location="cpu", weights_only=True))
            model.to(device).eval()
            for corruption in HELD_OUT:
                for sev in SEVERITIES:
                    ds = HeldOutValDataset(base, val_indices, corruption, sev)
                    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
                    rows.append(evaluate_one(model, device, loader, writer, args.model, args.seed, strat, corruption, sev, base))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    import pandas as pd
    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(output_dir, "heldout_metrics.csv"), index=False)
    summary = metrics.groupby(["Model", "Seed", "Strategy"], as_index=False).agg(
        Mean_HeldOut_Acc=("Accuracy", "mean"),
        Mean_HeldOut_Macro_F1=("Macro-F1", "mean"),
        Min_Condition_Acc=("Accuracy", "min"),
    )
    summary.to_csv(os.path.join(output_dir, "heldout_summary.csv"), index=False)
    manifest = {
        "status": "validation_only",
        "created_at": datetime.now().isoformat(),
        "model": args.model, "training_seed": args.seed,
        "split_seed": SPLIT_SEED,
        "split_file": split_info["split_file"],
        "split_sha256": split_info["split_sha256"],
        "train_corruptions_unchanged": list(TRAIN_CORRUPTIONS),
        "held_out_corruptions": list(HELD_OUT),
        "severities": list(SEVERITIES),
        "evaluation_seed_base": CORRUPTION_SEED_BASE,
        "evaluation_seed_formula": "1000003 + Orig_Train_Idx + 39209 * (5 * heldout_corruption_index + severity - 1)",
        "image_preprocessing": "224x224 resize; uint8 RGB corruption; ToTensor; ImageNet normalization",
        "macro_f1": "mean of 43 per-class F1 values, labels 0..42, zero_division=0",
        "evaluation_batch_size": args.batch_size,
        "evaluation_workers": args.num_workers,
        "N_val": len(val_indices),
        "checkpoints": {s: {"path": rel(p), "sha256": sha256_of_file(p)} for s, p in ckpts.items()},
        "config_paths": {s: rel(os.path.join(args.runs_dir, f"{args.model}_{s}_seed{args.seed}", "config.json")) for s in STRATEGIES},
        "training_settings": {s: {k: configs[s].get(k) for k in ("epochs", "batch_size", "lr", "grad_clip_norm", "num_workers", "gradient_checkpointing")} for s in STRATEGIES},
        "provenance": get_run_environment(),
    }
    with open(os.path.join(output_dir, "heldout_eval_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(summary.to_string(index=False))
    print("Saved validation-only results under", rel(output_dir))


if __name__ == "__main__":
    main()
