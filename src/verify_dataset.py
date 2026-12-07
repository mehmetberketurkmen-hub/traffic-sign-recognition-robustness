import inspect
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np

if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "int_"):
    np.int_ = np.int64

import pandas as pd
import torchvision
from torchvision.datasets import GTSRB

from phase3_data import NUM_CLASSES, get_train_val_indices

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "results", "phase3_pilot", "dataset_verification")
os.makedirs(OUT_DIR, exist_ok=True)


def get_torchvision_gtsrb_source():
    try:
        src = inspect.getsource(GTSRB.download)
        urls = re.findall(r"https?://[^\s'\"\\]+", src)
        zips = re.findall(r"[A-Za-z0-9_.-]+\.zip", src)
        return {
            "torchvision_version": torchvision.__version__,
            "dataset_class": "torchvision.datasets.GTSRB",
            "download_urls_in_source": sorted(set(urls)),
            "archive_names_in_source": sorted(set(zips)),
        }
    except Exception as e:
        return {
            "torchvision_version": torchvision.__version__,
            "dataset_class": "torchvision.datasets.GTSRB",
            "error": str(e),
        }


def main():
    full_train_data, train_indices, val_indices = get_train_val_indices(DATA_DIR, split_seed=42)
    test_data = GTSRB(root=DATA_DIR, split="test", download=False)

    full_train_counts = Counter()
    tracks_per_class = defaultdict(set)
    for path, target in full_train_data._samples:
        full_train_counts[target] += 1
        track_id = os.path.basename(path).split("_")[0]
        tracks_per_class[target].add(track_id)

    train_split_counts = Counter(full_train_data._samples[i][1] for i in train_indices)
    val_split_counts = Counter(full_train_data._samples[i][1] for i in val_indices)
    test_counts = Counter(target for _, target in test_data._samples)

    gtsrb_dir = os.path.join(DATA_DIR, "gtsrb")
    local_entries = sorted(os.listdir(gtsrb_dir)) if os.path.exists(gtsrb_dir) else []

    rows = []
    for cls_id in range(NUM_CLASSES):
        rows.append({
            "Class_ID": cls_id,
            "Full_Train_Images": full_train_counts[cls_id],
            "Full_Train_Tracks": len(tracks_per_class[cls_id]),
            "Train_Split_80pct": train_split_counts[cls_id],
            "Val_Split_20pct": val_split_counts[cls_id],
            "Official_Test_Images": test_counts[cls_id],
        })

    df_classes = pd.DataFrame(rows)
    csv_path = os.path.join(OUT_DIR, "class_distribution.csv")
    df_classes.to_csv(csv_path, index=False)

    summary = {
        "source_info": get_torchvision_gtsrb_source(),
        "local_gtsrb_dir_entries": local_entries,
        "num_classes": NUM_CLASSES,
        "split_seed": 42,
        "full_train_total": len(full_train_data),
        "full_train_unique_tracks": sum(len(v) for v in tracks_per_class.values()),
        "train_split_total": len(train_indices),
        "val_split_total": len(val_indices),
        "official_test_total": len(test_data),
        "min_class_full_train": int(df_classes["Full_Train_Images"].min()),
        "max_class_full_train": int(df_classes["Full_Train_Images"].max()),
        "note": (
            "torchvision.datasets.GTSRB downloads GTSRB-Training_fixed.zip (26,640 training images) "
            "instead of GTSRB_Final_Training_Images.zip (39,209 training images)."
        ),
    }

    json_path = os.path.join(OUT_DIR, "dataset_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=4)

    print("\n" + "=" * 70)
    print("GTSRB DATASET VERIFICATION REPORT")
    print("=" * 70)
    print(f"torchvision version : {summary['source_info']['torchvision_version']}")
    print(f"Source URLs         : {summary['source_info'].get('download_urls_in_source')}")
    print(f"Archive names       : {summary['source_info'].get('archive_names_in_source')}")
    print(f"Local data/gtsrb    : {local_entries}")
    print(f"Full Train Total    : {summary['full_train_total']} images ({summary['full_train_unique_tracks']} tracks)")
    print(f"  -> Train Split    : {summary['train_split_total']} images")
    print(f"  -> Val Split      : {summary['val_split_total']} images")
    print(f"Official Test Total : {summary['official_test_total']} images")
    print("-" * 70)
    print(df_classes.to_string(index=False))
    print("=" * 70)
    print(f"Saved summary to : {json_path}")
    print(f"Saved table to   : {csv_path}\n")


if __name__ == "__main__":
    main()