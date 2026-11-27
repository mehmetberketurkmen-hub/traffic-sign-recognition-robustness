import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from phase3_data import (
    CORRUPTIONS,
    NUM_CLASSES,
    SEVERITIES,
    CorruptedValGTSRB,
    create_model,
    get_train_val_indices,
    set_seed,
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PILOT_DIR = os.path.join(RESULTS_DIR, "phase3_pilot")
EVAL_DIR = os.path.join(PILOT_DIR, "validation_evaluation")
os.makedirs(EVAL_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64

STRATEGIES = {
    "clean_baseline": {
        "weights": os.path.join(RESULTS_DIR, "mobilenet_v3_large_20261024_002430", "model_weights.pth"),
        "metrics": os.path.join(RESULTS_DIR, "mobilenet_v3_large_20261024_002430", "metrics.json"),
        "label": "Clean Baseline (Phase 1)",
        "color": "#d62728",
        "marker": "o",
    },
    "augmix": {
        "weights": os.path.join(PILOT_DIR, "mobilenet_v3_large_augmix_seed42", "model_weights.pth"),
        "metrics": os.path.join(PILOT_DIR, "mobilenet_v3_large_augmix_seed42", "metrics.json"),
        "label": "AugMix + JSD (Seed 42)",
        "color": "#1f77b4",
        "marker": "s",
    },
    "mixed_corruption": {
        "weights": os.path.join(PILOT_DIR, "mobilenet_v3_large_mixed_corruption_seed42", "model_weights.pth"),
        "metrics": os.path.join(PILOT_DIR, "mobilenet_v3_large_mixed_corruption_seed42", "metrics.json"),
        "label": "Mixed-Corruption (Seed 42)",
        "color": "#2ca02c",
        "marker": "^",
    },
}


def load_training_time(metrics_path):
    if not os.path.exists(metrics_path):
        return None
    with open(metrics_path, "r") as f:
        data = json.load(f)
    return data.get("Training_Time_Sec", data.get("Training Time (sec)"))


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


def plot_validation_comparison(df_clean, df_corr, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    titles = {
        "gaussian_noise": "Gaussian Noise (Validation)",
        "motion_blur": "Motion Blur (Validation)",
        "fog": "Fog (Validation)",
        "brightness": "Brightness (Validation)",
    }

    for i, c_name in enumerate(CORRUPTIONS):
        ax = axes[i]
        sub = df_corr[df_corr["Corruption"] == c_name]

        for strat_key, meta in STRATEGIES.items():
            s_data = sub[sub["Strategy"] == strat_key].sort_values("Severity")
            ax.plot(
                s_data["Severity"],
                s_data["Accuracy"],
                marker=meta["marker"],
                linewidth=2.5,
                markersize=7,
                color=meta["color"],
                label=meta["label"],
            )
            clean_val = df_clean.loc[df_clean["Strategy"] == strat_key, "Accuracy"].values[0]
            ax.axhline(
                y=clean_val,
                color=meta["color"],
                linestyle="--",
                alpha=0.35,
                linewidth=1.5,
            )

        ax.set_title(titles[c_name], fontsize=13, fontweight="bold")
        ax.set_xlabel("Corruption Severity Level", fontsize=11)
        ax.set_ylabel("Validation Accuracy (%)", fontsize=11)
        ax.set_xticks(SEVERITIES)
        ax.set_ylim(0, 105)
        ax.grid(True, linestyle=":", alpha=0.6)
        if i == 0:
            ax.legend(loc="lower left", fontsize=9)

    plt.suptitle(
        "Phase 3 Pilot (MobileNetV3-Large): Validation Robustness Comparison\n(Dashed lines = Clean Validation Accuracy)",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Comparison plot saved to: {output_path}")


def main():
    set_seed(42)
    start_all = time.time()

    print(f"\n{'='*65}")
    print("PHASE 3 PILOT: VALIDATION SET EVALUATION (MobileNetV3-Large)")
    print(f"Device: {DEVICE}")
    print(f"{'='*65}")

    full_train_data, _, val_indices = get_train_val_indices(DATA_DIR, split_seed=42)
    print(f"Validation set size: {len(val_indices)} images (Phase 1 exact split)")

    models_dict = {}
    train_times = {}
    rel_checkpoints = {}

    for strat_key, meta in STRATEGIES.items():
        if not os.path.exists(meta["weights"]):
            raise FileNotFoundError(f"Missing checkpoint for {strat_key}: {meta['weights']}")
        model = create_model("mobilenet_v3_large", num_classes=NUM_CLASSES, pretrained=False)
        model.load_state_dict(torch.load(meta["weights"], map_location=DEVICE, weights_only=True))
        model.to(DEVICE)
        model.eval()
        models_dict[strat_key] = model
        train_times[strat_key] = load_training_time(meta["metrics"])
        rel_checkpoints[strat_key] = os.path.relpath(meta["weights"], BASE_DIR).replace("\\", "/")
        print(f"Loaded [{strat_key}] from {rel_checkpoints[strat_key]}")

    clean_rows = []
    corr_rows = []
    per_strategy_preds = {k: [] for k in STRATEGIES}

    # 1. Clean Validation Evaluation
    print("\nEvaluating on CLEAN validation set...")
    clean_dataset = CorruptedValGTSRB(full_train_data, val_indices, corruption_name=None)
    clean_loader = DataLoader(clean_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    preds_map, labels, orig_ids = evaluate_models_on_loader(models_dict, clean_loader)

    for strat_key in STRATEGIES:
        acc = round(accuracy_score(labels, preds_map[strat_key]) * 100, 2)
        f1 = round(f1_score(labels, preds_map[strat_key], average="macro") * 100, 2)
        clean_rows.append({
            "Model": "mobilenet_v3_large",
            "Strategy": strat_key,
            "Checkpoint": rel_checkpoints[strat_key],
            "Training_Time_Sec": train_times[strat_key],
            "Accuracy": acc,
            "Macro-F1": f1,
        })
        print(f"  [{strat_key:18}] Clean Val Acc: {acc:6.2f}% | Macro-F1: {f1:6.2f}%")

        for img_id, t_lbl, p_lbl in zip(orig_ids, labels, preds_map[strat_key]):
            per_strategy_preds[strat_key].append({
                "Corruption": "clean",
                "Severity": 0,
                "Orig_Train_Idx": img_id,
                "True_Label": t_lbl,
                "Predicted_Label": p_lbl,
            })

    # 2. Corrupted Validation Evaluation (Single-pass across all 3 models!)
    print("\nEvaluating on CORRUPTED validation sets (4 corruptions x 5 severities)...")
    for c_name in CORRUPTIONS:
        for sev in SEVERITIES:
            print(f"  Condition: {c_name} (Severity {sev})")
            ds = CorruptedValGTSRB(
                full_train_data, val_indices, corruption_name=c_name, severity=sev
            )
            loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
            preds_map, labels, orig_ids = evaluate_models_on_loader(models_dict, loader)

            for strat_key in STRATEGIES:
                acc = round(accuracy_score(labels, preds_map[strat_key]) * 100, 2)
                f1 = round(f1_score(labels, preds_map[strat_key], average="macro") * 100, 2)
                corr_rows.append({
                    "Model": "mobilenet_v3_large",
                    "Strategy": strat_key,
                    "Checkpoint": rel_checkpoints[strat_key],
                    "Corruption": c_name,
                    "Severity": sev,
                    "Accuracy": acc,
                    "Macro-F1": f1,
                })
                for img_id, t_lbl, p_lbl in zip(orig_ids, labels, preds_map[strat_key]):
                    per_strategy_preds[strat_key].append({
                        "Corruption": c_name,
                        "Severity": sev,
                        "Orig_Train_Idx": img_id,
                        "True_Label": t_lbl,
                        "Predicted_Label": p_lbl,
                    })

    df_clean = pd.DataFrame(clean_rows)
    df_corr = pd.DataFrame(corr_rows)

    df_clean.to_csv(os.path.join(EVAL_DIR, "val_clean_metrics.csv"), index=False)
    df_corr.to_csv(os.path.join(EVAL_DIR, "val_corruption_metrics.csv"), index=False)

    for strat_key, rows in per_strategy_preds.items():
        pd.DataFrame(rows).to_csv(
            os.path.join(EVAL_DIR, f"val_predictions_{strat_key}.csv"), index=False
        )

    # 3. Build Summary Comparison Table
    summary_rows = []
    for strat_key in STRATEGIES:
        c_row = df_clean[df_clean["Strategy"] == strat_key].iloc[0]
        s_corr = df_corr[df_corr["Strategy"] == strat_key]

        row = {
            "Strategy": strat_key,
            "Training_Time_Sec": c_row["Training_Time_Sec"],
            "Clean_Val_Acc": c_row["Accuracy"],
            "Clean_Val_Macro_F1": c_row["Macro-F1"],
            "Gaussian_Noise_Avg_Acc": round(s_corr[s_corr["Corruption"] == "gaussian_noise"]["Accuracy"].mean(), 2),
            "Gaussian_Noise_Avg_F1": round(s_corr[s_corr["Corruption"] == "gaussian_noise"]["Macro-F1"].mean(), 2),
            "Motion_Blur_Avg_Acc": round(s_corr[s_corr["Corruption"] == "motion_blur"]["Accuracy"].mean(), 2),
            "Fog_Avg_Acc": round(s_corr[s_corr["Corruption"] == "fog"]["Accuracy"].mean(), 2),
            "Fog_Avg_F1": round(s_corr[s_corr["Corruption"] == "fog"]["Macro-F1"].mean(), 2),
            "Brightness_Avg_Acc": round(s_corr[s_corr["Corruption"] == "brightness"]["Accuracy"].mean(), 2),
            "mCA_Val": round(s_corr["Accuracy"].mean(), 2),
            "Mean_Corruption_Macro_F1_Val": round(s_corr["Macro-F1"].mean(), 2),
        }
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(EVAL_DIR, "val_summary_comparison.csv"), index=False)

    plot_validation_comparison(
        df_clean, df_corr, os.path.join(EVAL_DIR, "val_comparison_plots.png")
    )

    print("\n" + "=" * 75)
    print("PHASE 3 PILOT SUMMARY (VALIDATION SET)")
    print("=" * 75)
    print(df_summary.to_string(index=False))
    print("=" * 75)
    print(f"Total validation evaluation time: {(time.time() - start_all)/60:.2f} min")
    print(f"All outputs saved to: {EVAL_DIR}\n")


if __name__ == "__main__":
    main()