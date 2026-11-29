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
    "clean": {
        "dir": os.path.join(PILOT_DIR, "mobilenet_v3_large_clean_seed42"),
        "label": "Clean (Phase 3, Seed 42)",
        "color": "#d62728",
        "marker": "o",
    },
    "augmix": {
        "dir": os.path.join(PILOT_DIR, "mobilenet_v3_large_augmix_seed42"),
        "label": "AugMix + JSD (Seed 42)",
        "color": "#1f77b4",
        "marker": "s",
    },
    "mixed_corruption": {
        "dir": os.path.join(PILOT_DIR, "mobilenet_v3_large_mixed_corruption_seed42"),
        "label": "Mixed-Corruption (Seed 42)",
        "color": "#2ca02c",
        "marker": "^",
    },
}

SHARED_CONFIG_KEYS = [
    "model",
    "seed",
    "split_seed",
    "train_samples",
    "val_samples",
    "epochs",
    "batch_size",
    "optimizer",
    "lr",
    "grad_clip_norm",
    "num_workers",
]


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def verify_and_save_effective_settings(eval_dir):
    rows = []
    configs = {}
    for strat_key, meta in STRATEGIES.items():
        cfg_path = os.path.join(meta["dir"], "config.json")
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(f"Missing config.json for {strat_key}: {cfg_path}")
        cfg = load_json(cfg_path)
        configs[strat_key] = cfg
        rows.append({
            "Strategy": strat_key,
            "Model": cfg.get("model"),
            "Seed": cfg.get("seed"),
            "Split_Seed": cfg.get("split_seed"),
            "Train_Samples": cfg.get("train_samples"),
            "Val_Samples": cfg.get("val_samples"),
            "Epochs": cfg.get("epochs"),
            "Batch_Size": cfg.get("batch_size"),
            "Optimizer": cfg.get("optimizer"),
            "LR": cfg.get("lr"),
            "Grad_Clip_Norm": cfg.get("grad_clip_norm"),
            "Num_Workers": cfg.get("num_workers"),
            "Loss": cfg.get("loss"),
            "JSD_Weight": cfg.get("jsd_weight"),
            "Clean_Prob": cfg.get("clean_prob"),
        })

    df_settings = pd.DataFrame(rows)
    settings_path = os.path.join(eval_dir, "effective_settings_comparison.csv")
    df_settings.to_csv(settings_path, index=False)

    mismatches = []
    for key in SHARED_CONFIG_KEYS:
        vals = {strat: configs[strat].get(key) for strat in STRATEGIES}
        if len(set(vals.values())) > 1:
            mismatches.append((key, vals))

    print("\n" + "-" * 75)
    print("EFFECTIVE SETTINGS CONSISTENCY CHECK")
    print("-" * 75)
    print(df_settings.to_string(index=False))
    if mismatches:
        print("\n[WARNING] Configuration mismatches detected:")
        for key, vals in mismatches:
            print(f"  - {key}: {vals}")
    else:
        print("\n[OK] All shared training settings match identically across clean, augmix, and mixed_corruption.")
    print("-" * 75)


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
        "Phase 3 Pilot (MobileNetV3-Large, Seed 42): Validation Robustness Comparison\n(Dashed lines = Clean Validation Accuracy)",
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

    print(f"\n{'='*75}")
    print("PHASE 3 PILOT (MATCHED SETTINGS): VALIDATION EVALUATION (MobileNetV3-Large)")
    print(f"Device: {DEVICE}")
    print(f"{'='*75}")

    verify_and_save_effective_settings(EVAL_DIR)

    full_train_data, _, val_indices = get_train_val_indices(DATA_DIR, split_seed=42)
    print(f"Validation set size: {len(val_indices)} images (Phase 1 exact split)")

    models_dict = {}
    train_times = {}
    rel_checkpoints = {}

    for strat_key, meta in STRATEGIES.items():
        weights_path = os.path.join(meta["dir"], "model_weights.pth")
        metrics_path = os.path.join(meta["dir"], "metrics.json")
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Missing checkpoint for {strat_key}: {weights_path}")

        model = create_model("mobilenet_v3_large", num_classes=NUM_CLASSES, pretrained=False)
        model.load_state_dict(torch.load(weights_path, map_location=DEVICE, weights_only=True))
        model.to(DEVICE)
        model.eval()

        models_dict[strat_key] = model
        metrics_data = load_json(metrics_path)
        train_times[strat_key] = metrics_data.get("Training_Time_Sec")
        rel_checkpoints[strat_key] = os.path.relpath(weights_path, BASE_DIR).replace("\\", "/")
        print(f"Loaded [{strat_key}] from {rel_checkpoints[strat_key]}")

    clean_rows = []
    corr_rows = []
    per_strategy_preds = {k: [] for k in STRATEGIES}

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
    print("PHASE 3 PILOT SUMMARY (MATCHED SETTINGS — VALIDATION SET)")
    print("=" * 75)
    print(df_summary.to_string(index=False))
    print("=" * 75)
    print(f"Total validation evaluation time: {(time.time() - start_all)/60:.2f} min")
    print(f"All outputs saved to: {EVAL_DIR}\n")


if __name__ == "__main__":
    main()