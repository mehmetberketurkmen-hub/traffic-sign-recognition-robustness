"""Verifies the fixed Phase 3 v2 split (results/phase3_v2/split/split_v2.csv). Reads only; never regenerates the split.

Checks: split hash, 39,209 images and 43 classes, every class present in train and val, no track or file on both
sides, split <-> files on disk match exactly, every path inside data/gtsrb_official (no mixing with the 26,640-image
archive), class/track ids consistent with the folder and file names, recorded zip sha256.
The official test set is not read.

Outputs (results/phase3_v2/dataset_verification/): dataset_summary.json, class_distribution.csv, split_verification.json.
Exits with code 1 if any check fails.
"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "int_"):
    np.int_ = np.int64

import pandas as pd

from phase3_data import (
    BASE_DIR,
    DATA_DIR_V2,
    NUM_CLASSES,
    SPLIT_V2_CSV,
    SPLIT_V2_SHA256,
    V2_IMAGES_SUBDIR,
    is_inside,
    load_split_v2,
    read_split_csv,
    sha256_of_file,
)

EXPECTED_TOTAL = 39209
ZIP_NAME = "GTSRB_Final_Training_Images.zip"
OUT_DIR = os.path.join(BASE_DIR, "results", "phase3_v2", "dataset_verification")


def rel(path):
    return os.path.relpath(path, BASE_DIR).replace("\\", "/")


def main():
    if os.path.exists(OUT_DIR):
        sys.exit(f"[ABORT] Output folder already exists: {OUT_DIR}. Remove or rename it explicitly before re-running.")

    checks = []

    def check(name, ok, detail=None):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    # 1. Split hash (load_split_v2 raises on mismatch) and loading through the training code path.
    dataset, train_idx, val_idx, split_info = load_split_v2()
    with open(SPLIT_V2_SHA256) as f:
        recorded_hash = f.read().split()[0]
    check("split_sha256_matches_recorded", split_info["split_sha256"] == recorded_hash,
          {"file": split_info["split_sha256"], "recorded": recorded_hash})

    rows = read_split_csv(SPLIT_V2_CSV)
    df = pd.DataFrame(rows)
    df["class_id"] = df["class_id"].astype(int)

    # 2. Totals and classes.
    check("total_images_39209", len(df) == EXPECTED_TOTAL, len(df))
    check("loader_counts_match_file", len(dataset) == len(df) and len(train_idx) + len(val_idx) == len(df),
          {"dataset": len(dataset), "train": len(train_idx), "val": len(val_idx)})
    check("classes_0_to_42", sorted(df["class_id"].unique().tolist()) == list(range(NUM_CLASSES)),
          int(df["class_id"].nunique()))
    check("split_values_train_or_val", set(df["split"]) == {"train", "val"}, sorted(set(df["split"])))

    train_classes = set(df.loc[df["split"] == "train", "class_id"])
    val_classes = set(df.loc[df["split"] == "val", "class_id"])
    missing_train = sorted(set(range(NUM_CLASSES)) - train_classes)
    missing_val = sorted(set(range(NUM_CLASSES)) - val_classes)
    check("every_class_in_train", not missing_train, {"missing": missing_train})
    check("every_class_in_val", not missing_val, {"missing": missing_val})

    # 3. No leakage: tracks and files on one side only.
    sides_per_track = df.groupby("track_id")["split"].nunique()
    shared_tracks = sides_per_track[sides_per_track > 1].index.tolist()
    check("no_track_in_both_train_and_val", not shared_tracks, {"shared_tracks": shared_tracks[:20]})
    dup_files = df.loc[df["rel_path"].duplicated(), "rel_path"].tolist()
    check("no_duplicate_files", not dup_files, {"duplicates": dup_files[:20]})

    # 4. Class/track ids consistent with folder and file names.
    bad_ids = []
    for r in rows:
        folder, fname = r["rel_path"].split("/")
        if int(folder) != int(r["class_id"]) or r["track_id"] != f"{int(folder)}_{fname.split('_')[0]}":
            bad_ids.append(r["rel_path"])
    check("class_and_track_ids_match_paths", not bad_ids, {"mismatches": bad_ids[:20]})

    # 5. Split <-> disk, and every path inside the official data folder.
    images_dir = os.path.join(DATA_DIR_V2, V2_IMAGES_SUBDIR)
    on_disk = set()
    for class_dir in sorted(os.listdir(images_dir)):
        class_path = os.path.join(images_dir, class_dir)
        if os.path.isdir(class_path):
            on_disk.update(f"{class_dir}/{f}" for f in os.listdir(class_path) if f.endswith(".ppm"))
    in_split = set(df["rel_path"])
    not_on_disk = sorted(in_split - on_disk)
    not_in_split = sorted(on_disk - in_split)
    check("split_files_exist_on_disk", not not_on_disk, {"missing": not_on_disk[:20]})
    check("all_disk_images_in_split", not not_in_split, {"extra": not_in_split[:20]})
    outside = [p for p, _ in dataset._samples if not is_inside(p, images_dir)]
    check("all_paths_inside_gtsrb_official", not outside,
          {"images_dir": rel(images_dir), "outside": [rel(p) for p in outside[:20]]})

    # 6. Recorded archive hash.
    zip_path = os.path.join(DATA_DIR_V2, ZIP_NAME)
    zip_hash = sha256_of_file(zip_path) if os.path.isfile(zip_path) else None
    recorded_zip = None
    if os.path.isfile(zip_path + ".sha256"):
        with open(zip_path + ".sha256") as f:
            recorded_zip = f.read().split()[0]
    check("zip_sha256_matches_recorded", zip_hash is not None and zip_hash == recorded_zip,
          {"file": zip_hash, "recorded": recorded_zip})

    # Per-class distribution and realised ratios.
    class_rows = []
    for c in range(NUM_CLASSES):
        sub = df[df["class_id"] == c]
        tr, va = sub[sub["split"] == "train"], sub[sub["split"] == "val"]
        class_rows.append({
            "Class_ID": c,
            "Total_Images": len(sub),
            "Total_Tracks": sub["track_id"].nunique(),
            "Train_Images": len(tr),
            "Val_Images": len(va),
            "Train_Tracks": tr["track_id"].nunique(),
            "Val_Tracks": va["track_id"].nunique(),
            "Val_Image_Ratio_Pct": round(100 * len(va) / len(sub), 2),
            "Val_Track_Ratio_Pct": round(100 * va["track_id"].nunique() / sub["track_id"].nunique(), 2),
        })
    df_classes = pd.DataFrame(class_rows)

    n_train = int((df["split"] == "train").sum())
    n_val = int((df["split"] == "val").sum())
    images_per_track = Counter(Counter(df["track_id"]).values())
    lo = df_classes.loc[df_classes["Val_Image_Ratio_Pct"].idxmin()]
    hi = df_classes.loc[df_classes["Val_Image_Ratio_Pct"].idxmax()]

    all_passed = all(c["passed"] for c in checks)
    summary = {
        "data_version": "v2",
        "source_archive": ZIP_NAME,
        "source_url": "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/" + ZIP_NAME,
        "archive_sha256": zip_hash,
        "data_root": rel(DATA_DIR_V2),
        "split_file": split_info["split_file"],
        "split_sha256": split_info["split_sha256"],
        "split_method": ("class-stratified, track-level; per class sorted track ids shuffled with one "
                         "random.Random(42) (classes 0..42 in order); n_val = max(1, round(0.2 * n_tracks))"),
        "split_seed": 42,
        "num_classes": NUM_CLASSES,
        "full_train_total": len(df),
        "full_train_unique_tracks": int(df["track_id"].nunique()),
        "images_per_track_counts": {str(k): v for k, v in sorted(images_per_track.items())},
        "train_split_total": n_train,
        "val_split_total": n_val,
        "train_tracks": int(df.loc[df["split"] == "train", "track_id"].nunique()),
        "val_tracks": int(df.loc[df["split"] == "val", "track_id"].nunique()),
        "overall_train_image_ratio_pct": round(100 * n_train / len(df), 2),
        "overall_val_image_ratio_pct": round(100 * n_val / len(df), 2),
        "overall_val_track_ratio_pct": round(100 * df.loc[df["split"] == "val", "track_id"].nunique()
                                             / df["track_id"].nunique(), 2),
        "per_class_val_image_ratio_pct": {
            "min": float(df_classes["Val_Image_Ratio_Pct"].min()),
            "max": float(df_classes["Val_Image_Ratio_Pct"].max()),
            "mean": round(float(df_classes["Val_Image_Ratio_Pct"].mean()), 2),
            "min_class": int(lo["Class_ID"]),
            "max_class": int(hi["Class_ID"]),
        },
        "per_class": {str(r["Class_ID"]): {k: r[k] for k in (
            "Total_Tracks", "Train_Tracks", "Val_Tracks", "Train_Images", "Val_Images",
            "Val_Image_Ratio_Pct", "Val_Track_Ratio_Pct")} for r in class_rows},
        "min_class_images": int(df_classes["Total_Images"].min()),
        "max_class_images": int(df_classes["Total_Images"].max()),
        "official_test_set": "not read by this script",
        "all_checks_passed": all_passed,
    }

    os.makedirs(OUT_DIR)
    df_classes.to_csv(os.path.join(OUT_DIR, "class_distribution.csv"), index=False)
    with open(os.path.join(OUT_DIR, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=4, default=int)
    with open(os.path.join(OUT_DIR, "split_verification.json"), "w") as f:
        json.dump({"all_checks_passed": all_passed, "split_sha256": split_info["split_sha256"],
                   "checks": checks}, f, indent=4, default=int)

    print("\n" + "=" * 70)
    print("GTSRB v2 SPLIT VERIFICATION")
    print("=" * 70)
    for c in checks:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}")
    print("-" * 70)
    print(f"Images: {len(df)} | train {n_train} ({summary['overall_train_image_ratio_pct']}%) "
          f"| val {n_val} ({summary['overall_val_image_ratio_pct']}%)")
    print(f"Tracks: {summary['full_train_unique_tracks']} | train {summary['train_tracks']} | val {summary['val_tracks']}")
    print(f"Per-class val image ratio: min {lo['Val_Image_Ratio_Pct']}% (class {int(lo['Class_ID'])}), "
          f"max {hi['Val_Image_Ratio_Pct']}% (class {int(hi['Class_ID'])})")
    print(f"Saved to: {rel(OUT_DIR)}")
    print("=" * 70)
    if not all_passed:
        sys.exit("[FAIL] One or more checks failed; see split_verification.json")


if __name__ == "__main__":
    main()
