import argparse
import json
import os
import sys
import time

import numpy as np

if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "int_"):
    np.int_ = np.int64

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from phase3_data import (
    BASE_DIR,
    CORRUPTIONS,
    DATA_VERSIONS,
    NUM_CLASSES,
    PILOT_V1_DIR,
    SEVERITIES,
    CorruptedValGTSRB,
    configure_cudnn_determinism,
    create_model,
    get_data,
    get_run_environment,
    is_inside,
    set_seed,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
F1_LABELS = list(range(NUM_CLASSES))

ALL_STRATEGIES = ["clean", "augmix", "mixed_corruption"]
STRATEGY_STYLE = {
    "clean": {"label": "Clean", "color": "#d62728", "marker": "o"},
    "augmix": {"label": "AugMix + JSD", "color": "#1f77b4", "marker": "s"},
    "mixed_corruption": {"label": "Mixed-Corruption", "color": "#2ca02c", "marker": "^"},
}

# Settings that must be identical across the compared strategies.
SHARED_CONFIG_KEYS = [
    "model",
    "seed",
    "data_version",
    "split_sha256",
    "split_seed",
    "train_samples",
    "val_samples",
    "epochs",
    "batch_size",
    "optimizer",
    "lr",
    "grad_clip_norm",
    "num_workers",
    "cudnn_deterministic",
    "cudnn_benchmark",
]


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def rel(path):
    return os.path.relpath(path, BASE_DIR).replace("\\", "/")


def run_config_value(cfg, key):
    # v1 pilot configs predate these keys; their meaning for v1 is fixed.
    v1_defaults = {"data_version": "v1", "split_sha256": None, "cudnn_deterministic": None, "cudnn_benchmark": None}
    if key in cfg:
        return cfg[key]
    return v1_defaults.get(key)


def verify_effective_settings(run_dirs, data_version, split_info):
    """Returns the settings table; exits before anything is written if settings differ."""
    rows = []
    configs = {}
    for strat_key, run_dir in run_dirs.items():
        cfg_path = os.path.join(run_dir, "config.json")
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(f"Missing config.json for {strat_key}: {cfg_path}")
        cfg = load_json(cfg_path)
        configs[strat_key] = cfg
        rows.append({
            "Strategy": strat_key,
            "Model": cfg.get("model"),
            "Seed": cfg.get("seed"),
            "Data_Version": run_config_value(cfg, "data_version"),
            "Split_SHA256": run_config_value(cfg, "split_sha256"),
            "Split_Seed": cfg.get("split_seed"),
            "Train_Samples": cfg.get("train_samples"),
            "Val_Samples": cfg.get("val_samples"),
            "Epochs": cfg.get("epochs"),
            "Batch_Size": cfg.get("batch_size"),
            "Optimizer": cfg.get("optimizer"),
            "LR": cfg.get("lr"),
            "Grad_Clip_Norm": cfg.get("grad_clip_norm"),
            "Num_Workers": cfg.get("num_workers"),
            "Cudnn_Deterministic": run_config_value(cfg, "cudnn_deterministic"),
            "Cudnn_Benchmark": run_config_value(cfg, "cudnn_benchmark"),
            "Loss": cfg.get("loss"),
            "JSD_Weight": cfg.get("jsd_weight"),
            "Clean_Prob": cfg.get("clean_prob"),
        })

    df_settings = pd.DataFrame(rows)

    print("\n" + "-" * 75)
    print("EFFECTIVE SETTINGS CONSISTENCY CHECK")
    print("-" * 75)
    print(df_settings.to_string(index=False))

    problems = []
    for key in SHARED_CONFIG_KEYS:
        vals = {strat: run_config_value(configs[strat], key) for strat in configs}
        if len(set(json.dumps(v) for v in vals.values())) > 1:
            problems.append(f"{key} differs: {vals}")
    for strat, cfg in configs.items():
        if run_config_value(cfg, "data_version") != data_version:
            problems.append(f"{strat}: trained on data {run_config_value(cfg, 'data_version')}, evaluating {data_version}")
        if run_config_value(cfg, "split_sha256") != split_info["split_sha256"]:
            problems.append(f"{strat}: split hash {run_config_value(cfg, 'split_sha256')} != current {split_info['split_sha256']}")

    if problems:
        print("\n[ERROR] Settings are not identical across strategies:")
        for p in problems:
            print(f"  - {p}")
        sys.exit("[ABORT] Effective settings check failed; nothing evaluated.")
    print("\n[OK] Shared training settings match across: " + ", ".join(configs))
    print("-" * 75)
    return df_settings


def evaluate_models_on_loader(models_dict, loader):
    preds_by_strategy = {k: [] for k in models_dict}
    all_labels = []
    all_orig_indices = []

    with torch.no_grad():
        for images, labels, orig_indices in tqdm(loader, leave=False):
            images = images.to(DEVICE)
            all_labels.extend(labels.numpy())
            all_orig_indices.extend(orig_indices.numpy())
            for strategy, model in models_dict.items():
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                preds_by_strategy[strategy].extend(preds.cpu().numpy())

    return preds_by_strategy, all_labels, all_orig_indices


def macro_f1(labels, preds, legacy_f1):
    if legacy_f1:
        # v1 pilot definition: sklearn default label set (union of y_true and y_pred).
        return f1_score(labels, preds, average="macro")
    return f1_score(labels, preds, average="macro", labels=F1_LABELS, zero_division=0)


def plot_validation_comparison(df_clean, df_corr, strategies, title, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, c_name in enumerate(CORRUPTIONS):
        ax = axes[i]
        sub = df_corr[df_corr["Corruption"] == c_name]

        for strat_key in strategies:
            style = STRATEGY_STYLE[strat_key]
            s_data = sub[sub["Strategy"] == strat_key].sort_values("Severity")
            ax.plot(
                s_data["Severity"],
                s_data["Accuracy"],
                marker=style["marker"],
                linewidth=2.5,
                markersize=7,
                color=style["color"],
                label=style["label"],
            )
            clean_val = df_clean.loc[df_clean["Strategy"] == strat_key, "Accuracy"].values[0]
            ax.axhline(y=clean_val, color=style["color"], linestyle="--", alpha=0.35, linewidth=1.5)

        ax.set_title(f"{c_name.replace('_', ' ').title()} (Validation)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Corruption Severity Level", fontsize=11)
        ax.set_ylabel("Validation Accuracy (%)", fontsize=11)
        ax.set_xticks(SEVERITIES)
        ax.set_ylim(0, 105)
        ax.grid(True, linestyle=":", alpha=0.6)
        if i == 0:
            ax.legend(loc="lower left", fontsize=9)

    plt.suptitle(f"{title}\n(Dashed lines = Clean Validation Accuracy)", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Comparison plot saved to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Phase 3 validation evaluation (clean + 4 corruptions x 5 severities)")
    parser.add_argument("--data-version", type=str, default="v2", choices=DATA_VERSIONS)
    parser.add_argument("--model", type=str, default="mobilenet_v3_large",
                        choices=["resnet18", "mobilenet_v3_large", "convnext_tiny"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strategies", nargs="+", default=ALL_STRATEGIES, choices=ALL_STRATEGIES)
    parser.add_argument("--runs-dir", type=str, default=None,
                        help="Folder holding <model>_<strategy>_seed<seed>/ runs. Default: results/phase3_v2/runs (v2), results/phase3_pilot (v1)")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Default for v2: results/phase3_v2/validation_evaluation/<model>_seed<seed>. Required for v1.")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="Corruptions are seeded per image, so worker count does not change the inputs.")
    parser.add_argument("--legacy-f1", action="store_true",
                        help="v1 pilot Macro-F1 definition (sklearn default labels). Only for the v1 regression test.")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.runs_dir is None:
        args.runs_dir = (os.path.join(BASE_DIR, "results", "phase3_v2", "runs")
                         if args.data_version == "v2" else PILOT_V1_DIR)
    if args.out_dir is None:
        if args.data_version == "v1":
            sys.exit("[ABORT] --out-dir is required for v1 (results/phase3_pilot is read-only).")
        args.out_dir = os.path.join(BASE_DIR, "results", "phase3_v2", "validation_evaluation",
                                    f"{args.model}_seed{args.seed}")
    eval_dir = os.path.abspath(args.out_dir)
    if is_inside(eval_dir, PILOT_V1_DIR):
        sys.exit(f"[ABORT] {eval_dir} is inside the v1 pilot folder; v1 results are read-only.")
    if os.path.exists(eval_dir):
        sys.exit(f"[ABORT] Output folder already exists: {eval_dir}. Remove or rename it explicitly before re-running.")

    run_dirs = {
        s: os.path.join(args.runs_dir, f"{args.model}_{s}_seed{args.seed}") for s in args.strategies
    }
    for s, d in run_dirs.items():
        for fname in ("config.json", "metrics.json", "model_weights.pth"):
            if not os.path.isfile(os.path.join(d, fname)):
                sys.exit(f"[ABORT] Missing {fname} for {s}: {d}")

    set_seed(42)
    cudnn_flags = configure_cudnn_determinism()
    start_all = time.time()

    print(f"\n{'='*75}")
    print(f"PHASE 3 VALIDATION EVALUATION: {args.model}, seed {args.seed}, data {args.data_version}")
    print(f"Device: {DEVICE} | Strategies: {', '.join(args.strategies)}")
    print(f"{'='*75}")

    full_train_data, _, val_indices, split_info = get_data(args.data_version)

    df_settings = verify_effective_settings(run_dirs, args.data_version, split_info)
    os.makedirs(eval_dir)
    df_settings.to_csv(os.path.join(eval_dir, "effective_settings_comparison.csv"), index=False)
    print(f"Validation set size: {len(val_indices)} images")

    models_dict = {}
    train_times = {}
    rel_checkpoints = {}
    for strat_key, run_dir in run_dirs.items():
        weights_path = os.path.join(run_dir, "model_weights.pth")
        model = create_model(args.model, num_classes=NUM_CLASSES, pretrained=False)
        model.load_state_dict(torch.load(weights_path, map_location=DEVICE, weights_only=True))
        model.to(DEVICE)
        model.eval()
        models_dict[strat_key] = model
        train_times[strat_key] = load_json(os.path.join(run_dir, "metrics.json")).get("Training_Time_Sec")
        rel_checkpoints[strat_key] = rel(weights_path)
        print(f"Loaded [{strat_key}] from {rel_checkpoints[strat_key]}")

    loader_kwargs = {"batch_size": BATCH_SIZE, "shuffle": False, "num_workers": args.num_workers}

    clean_rows = []
    corr_rows = []
    per_strategy_preds = {k: [] for k in run_dirs}

    def record(c_name, sev, labels, preds_map, orig_ids):
        for strat_key in run_dirs:
            acc = round(accuracy_score(labels, preds_map[strat_key]) * 100, 2)
            f1 = round(macro_f1(labels, preds_map[strat_key], args.legacy_f1) * 100, 2)
            for img_id, t_lbl, p_lbl in zip(orig_ids, labels, preds_map[strat_key]):
                per_strategy_preds[strat_key].append({
                    "Corruption": c_name,
                    "Severity": sev,
                    "Orig_Train_Idx": img_id,
                    "True_Label": t_lbl,
                    "Predicted_Label": p_lbl,
                })
            yield strat_key, acc, f1

    print("\nEvaluating on CLEAN validation set...")
    clean_dataset = CorruptedValGTSRB(full_train_data, val_indices, corruption_name=None)
    preds_map, labels, orig_ids = evaluate_models_on_loader(models_dict, DataLoader(clean_dataset, **loader_kwargs))
    for strat_key, acc, f1 in record("clean", 0, labels, preds_map, orig_ids):
        clean_rows.append({
            "Model": args.model,
            "Strategy": strat_key,
            "Checkpoint": rel_checkpoints[strat_key],
            "Training_Time_Sec": train_times[strat_key],
            "Accuracy": acc,
            "Macro-F1": f1,
        })
        print(f"  [{strat_key:18}] Clean Val Acc: {acc:6.2f}% | Macro-F1: {f1:6.2f}%")

    print("\nEvaluating on CORRUPTED validation sets (4 corruptions x 5 severities)...")
    for c_name in CORRUPTIONS:
        for sev in SEVERITIES:
            print(f"  Condition: {c_name} (Severity {sev})")
            ds = CorruptedValGTSRB(full_train_data, val_indices, corruption_name=c_name, severity=sev)
            preds_map, labels, orig_ids = evaluate_models_on_loader(models_dict, DataLoader(ds, **loader_kwargs))
            for strat_key, acc, f1 in record(c_name, sev, labels, preds_map, orig_ids):
                corr_rows.append({
                    "Model": args.model,
                    "Strategy": strat_key,
                    "Checkpoint": rel_checkpoints[strat_key],
                    "Corruption": c_name,
                    "Severity": sev,
                    "Accuracy": acc,
                    "Macro-F1": f1,
                })

    df_clean = pd.DataFrame(clean_rows)
    df_corr = pd.DataFrame(corr_rows)

    df_clean.to_csv(os.path.join(eval_dir, "val_clean_metrics.csv"), index=False)
    df_corr.to_csv(os.path.join(eval_dir, "val_corruption_metrics.csv"), index=False)
    for strat_key, rows in per_strategy_preds.items():
        pd.DataFrame(rows).to_csv(os.path.join(eval_dir, f"val_predictions_{strat_key}.csv"), index=False)

    summary_rows = []
    for strat_key in run_dirs:
        c_row = df_clean[df_clean["Strategy"] == strat_key].iloc[0]
        s_corr = df_corr[df_corr["Strategy"] == strat_key]

        def avg(corr, col):
            return round(s_corr[s_corr["Corruption"] == corr][col].mean(), 2)

        summary_rows.append({
            "Strategy": strat_key,
            "Training_Time_Sec": c_row["Training_Time_Sec"],
            "Clean_Val_Acc": c_row["Accuracy"],
            "Clean_Val_Macro_F1": c_row["Macro-F1"],
            "Gaussian_Noise_Avg_Acc": avg("gaussian_noise", "Accuracy"),
            "Gaussian_Noise_Avg_F1": avg("gaussian_noise", "Macro-F1"),
            "Motion_Blur_Avg_Acc": avg("motion_blur", "Accuracy"),
            "Fog_Avg_Acc": avg("fog", "Accuracy"),
            "Fog_Avg_F1": avg("fog", "Macro-F1"),
            "Brightness_Avg_Acc": avg("brightness", "Accuracy"),
            "mCA_Val": round(s_corr["Accuracy"].mean(), 2),
            "Mean_Corruption_Macro_F1_Val": round(s_corr["Macro-F1"].mean(), 2),
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(eval_dir, "val_summary_comparison.csv"), index=False)

    plot_validation_comparison(
        df_clean, df_corr, list(run_dirs),
        f"Phase 3 {args.data_version} ({args.model}, Seed {args.seed}): Validation Robustness Comparison",
        os.path.join(eval_dir, "val_comparison_plots.png"),
    )

    eval_config = {
        "model": args.model,
        "seed": args.seed,
        "strategies": list(run_dirs),
        "runs_dir": rel(args.runs_dir),
        "checkpoints": rel_checkpoints,
        "val_samples": len(val_indices),
        "corruptions": CORRUPTIONS,
        "severities": SEVERITIES,
        "corruption_seed_formula": "42 + idx + N * (5 * corruption_index + severity - 1), N = val size",
        "macro_f1_labels": "sklearn default (legacy v1)" if args.legacy_f1 else f"fixed 0..{NUM_CLASSES - 1}",
        "eval_batch_size": BATCH_SIZE,
        "eval_num_workers": args.num_workers,
        "eval_time_min": round((time.time() - start_all) / 60, 2),
        **split_info,
        **cudnn_flags,
        **get_run_environment(),
    }
    with open(os.path.join(eval_dir, "eval_config.json"), "w") as f:
        json.dump(eval_config, f, indent=4)

    print("\n" + "=" * 75)
    print("VALIDATION SUMMARY")
    print("=" * 75)
    print(df_summary.to_string(index=False))
    print("=" * 75)
    print(f"Total validation evaluation time: {eval_config['eval_time_min']:.2f} min")
    print(f"All outputs saved to: {eval_dir}\n")


if __name__ == "__main__":
    main()
