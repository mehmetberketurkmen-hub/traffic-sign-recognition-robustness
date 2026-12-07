"""Creates the fixed Phase 3 v2 train/val split ONCE (class-stratified, track-level 80/20).

Data: official GTSRB_Final_Training_Images.zip (39,209 images) in data/gtsrb_official/.
A track is (class_id, track_id); every image of a track goes to the same side.
Per class: sorted track ids are shuffled with one random.Random(42) (classes in order 0..42),
n_val = max(1, round(0.2 * n_tracks)) tracks go to val, the rest to train.

Output: results/phase3_v2/split/split_v2.csv (+ split_v2.sha256). The script refuses to run if the
split file already exists: all training and evaluation read this file, it is never regenerated.
"""
import csv
import io
import os
import random
import sys
from collections import defaultdict

import numpy as np

if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "int_"):
    np.int_ = np.int64

from phase3_data import (
    BASE_DIR,
    DATA_DIR_V2,
    NUM_CLASSES,
    SPLIT_V2_CSV,
    SPLIT_V2_SHA256,
    V2_IMAGES_SUBDIR,
    sha256_of_file,
)

SPLIT_SEED = 42
VAL_FRACTION = 0.2


def list_tracks(images_dir):
    """{class_id: {track_id: [rel_path, ...]}} from the folder layout 000CC/TTTTT_FFFFF.ppm."""
    tracks = defaultdict(lambda: defaultdict(list))
    for class_dir in sorted(os.listdir(images_dir)):
        class_path = os.path.join(images_dir, class_dir)
        if not os.path.isdir(class_path):
            continue
        class_id = int(class_dir)
        for fname in sorted(os.listdir(class_path)):
            if fname.endswith(".ppm"):
                track_id = fname.split("_")[0]
                tracks[class_id][track_id].append(f"{class_dir}/{fname}")
    return tracks


def main():
    if os.path.exists(SPLIT_V2_CSV) or os.path.exists(SPLIT_V2_SHA256):
        sys.exit(f"[ABORT] Split already exists: {SPLIT_V2_CSV}. The v2 split is created once and never regenerated.")

    images_dir = os.path.join(DATA_DIR_V2, V2_IMAGES_SUBDIR)
    if not os.path.isdir(images_dir):
        sys.exit(f"[ABORT] Official training images not found: {images_dir}")

    tracks = list_tracks(images_dir)
    if sorted(tracks) != list(range(NUM_CLASSES)):
        sys.exit(f"[ABORT] Expected classes 0..{NUM_CLASSES - 1}, found {sorted(tracks)}")

    rng = random.Random(SPLIT_SEED)
    rows = []
    for class_id in range(NUM_CLASSES):
        track_ids = sorted(tracks[class_id])
        rng.shuffle(track_ids)
        n_val = max(1, round(VAL_FRACTION * len(track_ids)))
        val_tracks = set(track_ids[:n_val])
        for track_id in sorted(tracks[class_id]):
            side = "val" if track_id in val_tracks else "train"
            for rel_path in tracks[class_id][track_id]:
                rows.append((rel_path, class_id, f"{class_id}_{track_id}", side))

    # Write with LF line endings; .gitattributes keeps Git from converting them, so the hash stays valid.
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["rel_path", "class_id", "track_id", "split"])
    writer.writerows(rows)

    os.makedirs(os.path.dirname(SPLIT_V2_CSV), exist_ok=True)
    with open(SPLIT_V2_CSV, "x", newline="", encoding="utf-8") as f:
        f.write(buf.getvalue())
    split_hash = sha256_of_file(SPLIT_V2_CSV)
    with open(SPLIT_V2_SHA256, "x", newline="\n") as f:
        f.write(f"{split_hash}  split_v2.csv\n")

    n_train = sum(1 for r in rows if r[3] == "train")
    n_val = len(rows) - n_train
    tr_tracks = {r[2] for r in rows if r[3] == "train"}
    va_tracks = {r[2] for r in rows if r[3] == "val"}
    print(f"Split written: {os.path.relpath(SPLIT_V2_CSV, BASE_DIR)}")
    print(f"sha256: {split_hash}")
    print(f"Images: total {len(rows)} | train {n_train} ({100 * n_train / len(rows):.2f}%) | val {n_val} ({100 * n_val / len(rows):.2f}%)")
    print(f"Tracks: total {len(tr_tracks) + len(va_tracks)} | train {len(tr_tracks)} | val {len(va_tracks)}")


if __name__ == "__main__":
    main()
