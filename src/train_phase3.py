import argparse
import json
import math
import os
import random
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
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from phase3_data import (
    CORRUPTIONS,
    NUM_CLASSES,
    SEVERITIES,
    AugMixGTSRBSubset,
    CleanGTSRBSubset,
    MixedCorruptionGTSRBSubset,
    BASE_DIR,
    DATA_VERSIONS,
    PILOT_V1_DIR,
    configure_cudnn_determinism,
    create_model,
    get_data,
    get_run_environment,
    is_inside,
    set_seed,
)
from convnext_augmix_checkpoint import (
    ACTIVATION_CHECKPOINTING_GRANULARITY,
    ACTIVATION_CHECKPOINTING_TAG,
    forward_convnext_augmix,
    uses_activation_checkpointing,
)

DEFAULT_OUT_DIR = os.path.join(BASE_DIR, "results", "phase3_v2", "runs")
F1_LABELS = list(range(NUM_CLASSES))


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def evaluate_clean_val(model, val_loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    infer_start = time.time()
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    infer_time = time.time() - infer_start

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", labels=F1_LABELS, zero_division=0)
    cm = confusion_matrix(all_labels, all_preds, labels=F1_LABELS)
    return acc, macro_f1, infer_time, cm


def compute_augmix_loss(model, views, labels, criterion, jsd_weight, device, checkpoint_enabled=False):
    clean_x, aug1_x, aug2_x = views
    images_all = torch.cat([clean_x, aug1_x, aug2_x], dim=0).to(device)
    labels = labels.to(device)

    if checkpoint_enabled:
        # Gated by the caller: ConvNeXt-Tiny + AugMix only (same computation, less activation memory).
        logits_all = forward_convnext_augmix(model, images_all, checkpoint_enabled=True)
    else:
        logits_all = model(images_all)
    logits_clean, logits_aug1, logits_aug2 = torch.split(logits_all, clean_x.size(0))

    ce_loss = criterion(logits_clean, labels)

    # Numerically stable JSD in log-space (avoids log(0) NaN in backward pass)
    log_p_clean = F.log_softmax(logits_clean, dim=1)
    log_p_aug1 = F.log_softmax(logits_aug1, dim=1)
    log_p_aug2 = F.log_softmax(logits_aug2, dim=1)

    p_clean = log_p_clean.exp()
    p_aug1 = log_p_aug1.exp()
    p_aug2 = log_p_aug2.exp()

    log_m = (
        torch.logsumexp(torch.stack([log_p_clean, log_p_aug1, log_p_aug2], dim=0), dim=0)
        - math.log(3.0)
    )

    kl_clean = (p_clean * (log_p_clean - log_m)).sum(dim=1).mean()
    kl_aug1 = (p_aug1 * (log_p_aug1 - log_m)).sum(dim=1).mean()
    kl_aug2 = (p_aug2 * (log_p_aug2 - log_m)).sum(dim=1).mean()
    jsd_loss = (kl_clean + kl_aug1 + kl_aug2) / 3.0

    total_loss = ce_loss + jsd_weight * jsd_loss
    return total_loss, ce_loss.item(), jsd_loss.item()


def prepare_save_dir(output_dir, run_name):
    """Refuses to write into the v1 pilot folder or into an existing run folder."""
    save_dir = os.path.join(os.path.abspath(output_dir), run_name)
    if is_inside(save_dir, PILOT_V1_DIR):
        sys.exit(f"[ABORT] {save_dir} is inside the v1 pilot folder {PILOT_V1_DIR}; v1 results are read-only.")
    if os.path.exists(save_dir):
        sys.exit(f"[ABORT] Output folder already exists: {save_dir}. Remove or rename it explicitly before re-running.")
    os.makedirs(save_dir)
    return save_dir


def train(args):
    if args.data_version == "v2" and args.split_seed != 42:
        sys.exit("[ABORT] v2 uses the fixed split file (created with split_seed=42); --split-seed cannot change it.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    cudnn_flags = configure_cudnn_determinism()

    run_name = f"{args.model}_{args.strategy}_seed{args.seed}"
    save_dir = prepare_save_dir(args.output_dir, run_name)

    print(f"\n{'='*60}")
    print(f"[PHASE 3 TRAINING] {run_name} (data {args.data_version})")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Save Dir: {save_dir}")
    print(f"{'='*60}")

    full_train_data, train_indices, val_indices, split_info = get_data(
        args.data_version, split_seed=args.split_seed
    )

    if args.strategy == "clean":
        train_dataset = CleanGTSRBSubset(full_train_data, train_indices)
    elif args.strategy == "augmix":
        train_dataset = AugMixGTSRBSubset(
            full_train_data,
            train_indices,
            severity=args.augmix_severity,
            mixture_width=args.augmix_width,
            chain_depth=args.augmix_depth,
            alpha=args.augmix_alpha,
            all_ops=False,
        )
    elif args.strategy == "mixed_corruption":
        train_dataset = MixedCorruptionGTSRBSubset(
            full_train_data,
            train_indices,
            clean_prob=args.clean_prob,
            corruptions=CORRUPTIONS,
            severities=SEVERITIES,
        )
    else:
        raise ValueError(f"Unknown strategy: {args.strategy}")

    val_dataset = CleanGTSRBSubset(full_train_data, val_indices)

    loader_gen = torch.Generator()
    loader_gen.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker if args.num_workers > 0 else None,
        persistent_workers=args.num_workers > 0,
        generator=loader_gen,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model = create_model(args.model, num_classes=NUM_CLASSES, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    use_ckpt = uses_activation_checkpointing(args.model, args.strategy)

    config = {
        "model": args.model,
        "strategy": args.strategy,
        "seed": args.seed,
        "data_version": split_info["data_version"],
        "data_root": split_info["data_root"],
        "split_file": split_info["split_file"],
        "split_sha256": split_info["split_sha256"],
        "split_seed": args.split_seed,
        "train_samples": len(train_indices),
        "val_samples": len(val_indices),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "optimizer": "Adam",
        "lr": args.lr,
        "grad_clip_norm": args.grad_clip if args.grad_clip > 0 else None,
        "loss": "CrossEntropy + JSD" if args.strategy == "augmix" else "CrossEntropy",
        "jsd_weight": args.jsd_weight if args.strategy == "augmix" else None,
        "augmix_severity": args.augmix_severity if args.strategy == "augmix" else None,
        "augmix_width": args.augmix_width if args.strategy == "augmix" else None,
        "augmix_depth": args.augmix_depth if args.strategy == "augmix" else None,
        "augmix_alpha": args.augmix_alpha if args.strategy == "augmix" else None,
        "augmix_all_ops": False if args.strategy == "augmix" else None,
        "clean_prob": args.clean_prob if args.strategy == "mixed_corruption" else None,
        "mixed_corruptions": CORRUPTIONS if args.strategy == "mixed_corruption" else None,
        "mixed_severities": SEVERITIES if args.strategy == "mixed_corruption" else None,
        "num_workers": args.num_workers,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cudnn_deterministic": cudnn_flags["cudnn_deterministic"],
        "cudnn_benchmark": cudnn_flags["cudnn_benchmark"],
        "macro_f1_labels": f"0..{NUM_CLASSES - 1} (fixed {NUM_CLASSES} labels)",
        "activation_checkpointing": ACTIVATION_CHECKPOINTING_TAG if use_ckpt else False,
        "activation_checkpointing_granularity": ACTIVATION_CHECKPOINTING_GRANULARITY if use_ckpt else None,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    config.update(get_run_environment())

    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4)

    history = []
    total_train_time = 0.0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        running_ce = 0.0
        running_jsd = 0.0

        epoch_start = time.time()
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{args.epochs}]", leave=False)
        for batch_data, labels in pbar:
            optimizer.zero_grad()

            if args.strategy == "augmix":
                loss, ce_val, jsd_val = compute_augmix_loss(
                    model, batch_data, labels, criterion, args.jsd_weight, device,
                    checkpoint_enabled=use_ckpt,
                )
                running_ce += ce_val
                running_jsd += jsd_val
            else:
                images = batch_data.to(device)
                labels = labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss detected at epoch {epoch + 1}: {loss.item()}")

            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            optimizer.step()
            running_loss += loss.item()

        epoch_train_time = time.time() - epoch_start
        total_train_time += epoch_train_time

        val_acc, val_f1, val_infer_time, conf_matrix = evaluate_clean_val(
            model, val_loader, device
        )

        epoch_log = {
            "epoch": epoch + 1,
            "train_loss": round(running_loss / len(train_loader), 4),
            "train_time_sec": round(epoch_train_time, 2),
            "clean_val_accuracy": round(val_acc * 100, 2),
            "clean_val_macro_f1": round(val_f1 * 100, 2),
        }
        if args.strategy == "augmix":
            epoch_log["train_ce_loss"] = round(running_ce / len(train_loader), 4)
            epoch_log["train_jsd_loss"] = round(running_jsd / len(train_loader), 4)

        history.append(epoch_log)
        print(
            f"Epoch [{epoch + 1}/{args.epochs}] | "
            f"Loss: {epoch_log['train_loss']:.4f} | "
            f"Clean Val Acc: {epoch_log['clean_val_accuracy']:.2f}% | "
            f"Clean Val F1: {epoch_log['clean_val_macro_f1']:.2f}% | "
            f"Time: {epoch_train_time:.1f}s"
        )

    final_metrics = {
        "Model": args.model,
        "Strategy": args.strategy,
        "Seed": args.seed,
        "Clean_Val_Accuracy": history[-1]["clean_val_accuracy"],
        "Clean_Val_Macro_F1": history[-1]["clean_val_macro_f1"],
        "Training_Time_Sec": round(total_train_time, 2),
        "Inference_Time_Sec": round(val_infer_time, 2),
    }

    # Resource use is added to config.json at the end (written again before metrics.json, which stays last).
    config["training_time_sec"] = final_metrics["Training_Time_Sec"]
    if torch.cuda.is_available():
        config["peak_gpu_memory_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        config["peak_gpu_memory_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)

    torch.save(model.state_dict(), os.path.join(save_dir, "model_weights.pth"))
    with open(os.path.join(save_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4)
    np.savetxt(os.path.join(save_dir, "clean_val_confusion_matrix.txt"), conf_matrix, fmt="%d")

    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=4)

    with open(os.path.join(save_dir, "metrics.json"), "w") as f:
        json.dump(final_metrics, f, indent=4)

    print(f"\nCompleted {run_name}!")
    print(f"Clean Val Acc: {final_metrics['Clean_Val_Accuracy']}% | Macro-F1: {final_metrics['Clean_Val_Macro_F1']}%")
    print(f"Total Training Time: {final_metrics['Training_Time_Sec']}s ({final_metrics['Training_Time_Sec']/60:.2f} min)")
    print(f"Saved to: {save_dir}\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Phase 3 Robustness Training")
    parser.add_argument(
        "--model",
        type=str,
        default="mobilenet_v3_large",
        choices=["resnet18", "mobilenet_v3_large", "convnext_tiny"],
    )
    parser.add_argument(
        "--strategy",
        type=str,
        required=True,
        choices=["clean", "augmix", "mixed_corruption"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-version", type=str, default="v2", choices=DATA_VERSIONS)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--jsd-weight", type=float, default=12.0)
    parser.add_argument("--augmix-severity", type=int, default=3)
    parser.add_argument("--augmix-width", type=int, default=3)
    parser.add_argument("--augmix-depth", type=int, default=-1)
    parser.add_argument("--augmix-alpha", type=float, default=1.0)
    parser.add_argument("--clean-prob", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)