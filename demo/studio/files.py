"""Small helpers that need neither torch nor Streamlit."""
import hashlib
from collections import defaultdict

from . import config


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gallery_rows(split_rows):
    """Fixed rule, no model involved: first two validation tracks per class, last frame of each."""
    tracks = defaultdict(dict)
    for row in split_rows:
        if row["split"] != "val":
            continue
        track, frame = row["rel_path"].rsplit("/", 1)[1].split(".")[0].split("_")
        best = tracks[int(row["class_id"])].get(track)
        if best is None or int(frame) > best[0]:
            tracks[int(row["class_id"])][track] = (int(frame), row)
    return [tracks[c][t][1] for c in sorted(tracks) for t in sorted(tracks[c])[:config.GALLERY_TRACKS_PER_CLASS]]


def missing_assets():
    """Names of the files that tools/prepare_assets.py still has to collect."""
    needed = [config.ASSETS_MANIFEST, config.SPLIT_CSV, config.SPLIT_SHA256, config.TRAIN_IMAGES_DIR,
              config.SCENARIOS_JSON, *(config.RESULTS_DATA / name for name in config.RESULT_TABLES)]
    needed += [config.weights_path(a, s) for a in config.ARCHITECTURES for s in config.STRATEGIES]
    return [str(path) for path in needed if not path.exists()]
