"""Final evaluation of the 45 Phase 3 v2 checkpoints: clean + 7 corruptions x 5 severities (36 conditions).

  --split val   same code path on the fixed validation split (never reads the official test set)
  --split test  official GTSRB test set (12,630 images); needs BOTH --official-test and --advisor-approved

Nothing is re-implemented: images, corruptions, seeds and metrics come from the validation code.
  clean + seen corruptions : phase3_data.CorruptedValGTSRB                (as in eval_phase3_val.py)
  held-out corruptions     : eval_unseen_corruptions_v2.HeldOutValDataset (as in the held-out validation)
  predictions, Macro-F1    : eval_phase3_val.evaluate_models_on_loader / macro_f1 (labels 0..42, zero_division=0)

One folder per checkpoint. Files are written to .tmp_<run>/ first, results.json last, then the folder is renamed.
A finished checkpoint is skipped on the next start; existing results are never overwritten.

  py -3.11 src/eval_test_official_v2.py --split val --val-subset 256 --runs resnet18_clean_seed42
  py -3.11 src/eval_test_official_v2.py --split test --official-test --advisor-approved
"""
import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime

import numpy as np

# imagecorruptions 1.1.2 uses these removed NumPy names.
if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "int_"):
    np.int_ = np.int64

_PROJECT = os.path.normcase(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
_TEST_AUTH_ENV = "GTSRB_OFFICIAL_TEST_AUTHORISED"  # set by main() only, after both flags; inherited by workers


def _block_official_test(event, args):
    """Refuses to open or list the project's official test files unless main() has authorised it."""
    if event not in ("open", "os.listdir", "os.scandir") or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
    if path.startswith(_PROJECT) and "final_test" in path and os.environ.get(_TEST_AUTH_ENV) != "1":
        raise PermissionError(f"Official test set is locked (--official-test --advisor-approved): {path}")


sys.addaudithook(_block_official_test)  # module level, so DataLoader worker processes install it too

import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, Subset

import eval_phase3_val as seen_eval
import eval_unseen_corruptions_v2 as heldout_eval
from convnext_augmix_checkpoint import (
    ACTIVATION_CHECKPOINTING_GRANULARITY,
    ACTIVATION_CHECKPOINTING_TAG,
    uses_activation_checkpointing,
)
from phase3_data import (
    BASE_DIR,
    CORRUPTIONS,
    NUM_CLASSES,
    SEVERITIES,
    CorruptedValGTSRB,
    configure_cudnn_determinism,
    create_model,
    get_data,
    get_run_environment,
    is_inside,
    set_seed,
    sha256_of_file,
)

EVAL_DIR = os.path.join(BASE_DIR, "results", "phase3_v2", "test_evaluation")
CONFIG_PATH = os.path.join(EVAL_DIR, "test_eval_config.json")
VAL_BLOCK = 16  # --val-subset takes blocks of 16 consecutive images

# (group, corruption, severity) in evaluation order
CONDITIONS = (
    [("clean", "clean", 0)]
    + [("seen", c, s) for c in CORRUPTIONS for s in SEVERITIES]
    + [("heldout", c, s) for c in heldout_eval.HELD_OUT for s in heldout_eval.SEVERITIES]
)
SOURCE_FILES = ("eval_test_official_v2.py", "phase3_data.py", "eval_phase3_val.py", "eval_unseen_corruptions_v2.py")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rel(path):
    return os.path.relpath(path, BASE_DIR).replace("\\", "/")


def check_protocol(config):
    """The config file documents the protocol; stop if it no longer matches the code."""
    documented = [(c["group"], c["corruption"], c["severity"]) for c in config["conditions"]]
    if documented != CONDITIONS or len(CONDITIONS) != 36:
        raise RuntimeError("Conditions in the config file differ from the code")
    if config["seeds"]["seen_offset"] != 42 or config["seeds"]["heldout_base"] != heldout_eval.CORRUPTION_SEED_BASE:
        raise RuntimeError("Seed constants in the config file differ from the code")
    if len(config["checkpoints"]) != 45:
        raise RuntimeError("The config file must list exactly 45 checkpoints")


def checkpointing_record(run_config):
    """Reads the field names that train_phase3.py really writes (not 'gradient_checkpointing')."""
    recorded = "activation_checkpointing" in run_config
    value = run_config.get("activation_checkpointing")
    granularity = run_config.get("activation_checkpointing_granularity")
    if uses_activation_checkpointing(run_config["model"], run_config["strategy"]):
        if value != ACTIVATION_CHECKPOINTING_TAG or granularity != ACTIVATION_CHECKPOINTING_GRANULARITY:
            raise RuntimeError(f"Unexpected activation checkpointing record: {value!r}, {granularity!r}")
    elif value:
        raise RuntimeError(f"Activation checkpointing recorded for an unexpected run: {value!r}")
    return {
        "field_present_in_run_config": recorded,
        "activation_checkpointing": value,
        "activation_checkpointing_granularity": granularity,
        "used": bool(value),
    }


def verify_run(entry, split_sha256):
    """Checks one run folder against the config file. Returns (weights path, run config, checkpoint sha256)."""
    run_dir = os.path.join(BASE_DIR, *entry["path"].split("/")[:-1])
    weights = os.path.join(run_dir, "model_weights.pth")
    for name in ("config.json", "metrics.json", "history.json", "model_weights.pth"):
        if not os.path.isfile(os.path.join(run_dir, name)):
            raise FileNotFoundError(f"Incomplete run, missing {name}: {run_dir}")
    run_config = load_json(os.path.join(run_dir, "config.json"))
    expected = {"model": entry["model"], "strategy": entry["strategy"], "seed": entry["seed"], "epochs": 5,
                "data_version": "v2", "split_sha256": split_sha256}
    wrong = {k: run_config.get(k) for k, v in expected.items() if run_config.get(k) != v}
    if wrong or load_json(os.path.join(run_dir, "history.json"))[-1]["epoch"] != 5:
        raise RuntimeError(f"{entry['run']}: not the expected final epoch-5 run {wrong}")
    checkpointing_record(run_config)
    digest = sha256_of_file(weights)
    if digest != entry["sha256"]:
        raise RuntimeError(f"{entry['run']}: checkpoint SHA-256 {digest} != {entry['sha256']} in the config file")
    return weights, run_config, digest


def load_test_base(data_dir, expected_n):
    """Official test set through the same torchvision class as the approved Phase 2 evaluation."""
    from torchvision.datasets import GTSRB

    base = GTSRB(root=data_dir, split="test", download=False)
    if len(base) != expected_n:
        raise RuntimeError(f"Expected {expected_n} test images, found {len(base)}")
    return base


def subset_positions(n_total, n_subset):
    """Evenly spaced blocks of 16 consecutive positions; positions refer to the full split."""
    n_blocks = n_subset // VAL_BLOCK
    starts = np.linspace(0, n_total // VAL_BLOCK - 1, n_blocks).round().astype(int) * VAL_BLOCK
    return [int(s) + i for s in starts for i in range(VAL_BLOCK)]


def make_dataset(base, indices, group, corruption, severity, positions=None):
    """Always builds the dataset on the FULL split, so a subset keeps every image's original seed."""
    if group == "heldout":
        ds = heldout_eval.HeldOutValDataset(base, indices, corruption, severity)
    elif group == "seen":
        ds = CorruptedValGTSRB(base, indices, corruption_name=corruption, severity=severity)
    else:
        ds = CorruptedValGTSRB(base, indices, corruption_name=None)
    return ds if positions is None else Subset(ds, positions)


class TimedLoader:
    """Passes batches through and records when the first one arrives (worker start-up) and when the last is used."""

    def __init__(self, loader):
        self.loader = loader

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        start = time.perf_counter()
        self.first_batch_sec = None
        for batch in self.loader:
            if self.first_batch_sec is None:
                self.first_batch_sec = time.perf_counter() - start
            yield batch
        self.total_sec = time.perf_counter() - start


def finished_ok(out_dir, settings):
    """True: finished with the same settings, skip. False: not there. Anything else stops the script."""
    if not os.path.exists(out_dir):
        return False
    results = os.path.join(out_dir, "results.json")
    if not os.path.isfile(results):
        raise FileExistsError(f"Folder exists without results.json, refusing to overwrite: {out_dir}")
    done = load_json(results)["settings"]
    # num_workers does not change the inputs (seeded per image), so it may differ between sessions.
    diff = {k: (done.get(k), v) for k, v in settings.items() if k != "num_workers" and done.get(k) != v}
    if diff:
        raise FileExistsError(f"Finished with different settings, refusing to overwrite: {out_dir} {diff}")
    return True


def evaluate_checkpoint(entry, weights, run_config, base, indices, positions, settings, provenance, out_dir):
    tmp_dir = os.path.join(os.path.dirname(out_dir), f".tmp_{entry['run']}")
    if os.path.exists(tmp_dir):
        print(f"[WARNING] Unfinished folder from an interrupted run, deleting and starting over: {rel(tmp_dir)}")
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir)

    model = create_model(entry["model"], num_classes=NUM_CLASSES, pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.to(seen_eval.DEVICE).eval()

    ids = {"Model": entry["model"], "Strategy": entry["strategy"], "Seed": entry["seed"]}
    files = [os.path.basename(path) for path, _ in base._samples]
    rows, timing = [], []
    started = time.time()
    pred_path = os.path.join(tmp_dir, "per_image_predictions.csv")
    for n, (group, corruption, severity) in enumerate(CONDITIONS, 1):
        loader = TimedLoader(DataLoader(
            make_dataset(base, indices, group, corruption, severity, positions),
            batch_size=settings["batch_size"], shuffle=False, num_workers=settings["num_workers"],
        ))
        preds, labels, image_ids = seen_eval.evaluate_models_on_loader({"model": model}, loader)
        preds = preds["model"]
        if len(preds) != settings["n_images"]:
            raise RuntimeError(f"{corruption}:{severity}: {len(preds)} predictions, expected {settings['n_images']}")
        acc = round(accuracy_score(labels, preds) * 100, 4)
        f1 = round(seen_eval.macro_f1(labels, preds, False) * 100, 4)
        rows.append({**ids, "Group": group, "Corruption": corruption, "Severity": severity,
                     "Accuracy": acc, "Macro-F1": f1, "N": len(labels)})
        timing.append({"corruption": corruption, "severity": severity, "seconds": round(loader.total_sec, 3),
                       "first_batch_seconds": round(loader.first_batch_sec, 3)})
        pd.DataFrame({
            **ids, "Corruption": corruption, "Severity": severity, "Image_Index": [int(i) for i in image_ids],
            "Image_File": [files[int(i)] for i in image_ids],
            "True_Label": [int(v) for v in labels], "Predicted_Label": [int(v) for v in preds],
        }).to_csv(pred_path, mode="a", header=(n == 1), index=False, lineterminator="\n")
        print(f"  [{n:2}/36] {corruption}:{severity} acc {acc:.2f} F1 {f1:.2f} ({loader.total_sec:.1f} s)", flush=True)
    del model
    torch.cuda.empty_cache()

    pd.DataFrame(rows).to_csv(os.path.join(tmp_dir, "condition_metrics.csv"), index=False, lineterminator="\n")
    results = {
        "status": "complete",
        "run": entry["run"], "model": entry["model"], "strategy": entry["strategy"], "training_seed": entry["seed"],
        "checkpoint": {"path": entry["path"], "sha256": settings["checkpoint_sha256"], "epoch": 5,
                       "selection": "none (final epoch)"},
        "training_activation_checkpointing": checkpointing_record(run_config),
        "settings": settings,
        "n_conditions": len(rows),
        "evaluation_seconds": round(time.time() - started, 1),
        "timing": timing,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        **provenance,
    }
    with open(os.path.join(tmp_dir, "results.json"), "w", encoding="utf-8") as f:  # always last
        json.dump(results, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.rename(tmp_dir, out_dir)  # fails if out_dir appeared meanwhile


def write_combined_table(out_root, entries):
    """All 45 checkpoints in one CSV; only when every one is finished, never overwritten."""
    target = os.path.join(out_root, "all_condition_metrics.csv")
    parts = [os.path.join(out_root, e["run"], "condition_metrics.csv") for e in entries]
    if os.path.exists(target) or not all(os.path.isfile(p) for p in parts):
        return
    pd.concat([pd.read_csv(p) for p in parts]).to_csv(target + ".tmp", index=False, lineterminator="\n")
    os.rename(target + ".tmp", target)
    print(f"Combined table: {rel(target)}")


def parse_args():
    cli = argparse.ArgumentParser(description="Phase 3 v2 final evaluation (36 conditions per checkpoint)")
    cli.add_argument("--split", required=True, choices=("val", "test"))
    cli.add_argument("--official-test", action="store_true", help="Required with --split test")
    cli.add_argument("--advisor-approved", action="store_true", help="Required with --split test")
    cli.add_argument("--runs", nargs="+", help="Run folder names; default: all 45 from the config file")
    cli.add_argument("--val-subset", type=int, help=f"Validation images to use, a multiple of {VAL_BLOCK} (val only)")
    cli.add_argument("--batch-size", type=int, default=16)
    cli.add_argument("--num-workers", type=int, default=0)
    cli.add_argument("--output-root", help="Must be inside results/phase3_v2/test_evaluation/")
    args = cli.parse_args()
    if args.split == "test" and not (args.official_test and args.advisor_approved):
        cli.error("the official test set needs both --official-test and --advisor-approved; nothing was read")
    if args.split == "val" and (args.official_test or args.advisor_approved):
        cli.error("--official-test/--advisor-approved only go with --split test")
    if args.val_subset is not None and (args.split == "test" or args.val_subset <= 0 or args.val_subset % VAL_BLOCK):
        cli.error(f"--val-subset is for --split val and must be a positive multiple of {VAL_BLOCK}")
    if args.batch_size <= 0 or args.num_workers < 0:
        cli.error("batch size must be positive and num-workers nonnegative")
    default_name = "official_test" if args.split == "test" else "validation_check"
    args.output_root = os.path.abspath(args.output_root or os.path.join(EVAL_DIR, default_name))
    if not is_inside(args.output_root, EVAL_DIR) or args.output_root == os.path.abspath(EVAL_DIR):
        cli.error(f"--output-root must be a folder inside {rel(EVAL_DIR)}")
    return args


def main():
    args = parse_args()
    config = load_json(CONFIG_PATH)
    check_protocol(config)
    entries = config["checkpoints"]
    if args.runs:
        unknown = set(args.runs) - {e["run"] for e in entries}
        if unknown:
            sys.exit(f"[ABORT] Not among the 45 runs: {sorted(unknown)}")
        entries = [e for e in entries if e["run"] in args.runs]
    if not torch.cuda.is_available():
        sys.exit("[ABORT] CUDA is not available")

    set_seed(42)
    cudnn_flags = configure_cudnn_determinism()
    heldout_eval.validate_environment()

    print(f"Checking {len(entries)} checkpoints (files, settings, SHA-256)...")
    verified = {e["run"]: verify_run(e, config["split_sha256"]) for e in entries}

    if args.split == "test":
        os.environ[_TEST_AUTH_ENV] = "1"
        test_cfg = config["test_set"]
        base = load_test_base(os.path.join(BASE_DIR, test_cfg["torchvision_root"]), test_cfg["n_images"])
        indices = list(range(len(base)))
        data_info = {"test_labels_sha256": sha256_of_file(os.path.join(BASE_DIR, test_cfg["labels_csv"]))}
    else:
        base, _, indices, data_info = get_data("v2")
        if len(base) != 39209 or len(indices) != 7830 or data_info["split_sha256"] != config["split_sha256"]:
            sys.exit("[ABORT] Validation split does not match the fixed v2 split")
    positions = subset_positions(len(indices), args.val_subset) if args.val_subset else None

    provenance = {
        "protocol_config": {"path": rel(CONFIG_PATH), "sha256": sha256_of_file(CONFIG_PATH)},
        "source_sha256": {f"src/{n}": sha256_of_file(os.path.join(BASE_DIR, "src", n)) for n in SOURCE_FILES},
        "data": data_info,
        "environment": {**cudnn_flags, **get_run_environment(), "device": torch.cuda.get_device_name(0)},
    }
    os.makedirs(args.output_root, exist_ok=True)
    print(f"Split {args.split}: {len(positions or indices)} images x {len(CONDITIONS)} conditions | "
          f"batch {args.batch_size}, workers {args.num_workers} | {rel(args.output_root)}")
    for i, entry in enumerate(entries, 1):
        weights, run_config, digest = verified[entry["run"]]
        settings = {
            "split": args.split, "n_split": len(indices), "n_images": len(positions or indices),
            "val_subset": args.val_subset, "batch_size": args.batch_size, "num_workers": args.num_workers,
            "checkpoint_sha256": digest,
        }
        out_dir = os.path.join(args.output_root, entry["run"])
        if finished_ok(out_dir, settings):
            print(f"[{i}/{len(entries)}] {entry['run']}: already finished, skipped")
            continue
        print(f"[{i}/{len(entries)}] {entry['run']}", flush=True)
        evaluate_checkpoint(entry, weights, run_config, base, indices, positions, settings, provenance, out_dir)
    write_combined_table(args.output_root, config["checkpoints"])
    print("DONE")


if __name__ == "__main__":
    main()
