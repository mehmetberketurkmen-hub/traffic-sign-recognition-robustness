"""Collects everything the demo needs into assets/ and results_data/, so that it can run offline and without the
thesis project folder. Standard library only. The project is read, never changed.

  python tools/prepare_assets.py [--project PATH]

assets/        seed-42 weights of the 9 models, the split file and the 83 gallery images (validation split only)
results_data/  small summary tables for the Results tab: means and standard deviations over five training seeds.
               From the official test evaluation only the metrics file is read, no image and no prediction file.
"""
import argparse
import csv
import json
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studio import config
from studio.files import gallery_rows, sha256

GROUPS = {"clean": "clean", "seen": "seen", "heldout": "unseen"}


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256(source)
    if not (target.is_file() and sha256(target) == digest):
        shutil.copyfile(source, target)
        if sha256(target) != digest:
            raise RuntimeError(f"Copy failed: {target}")
    return digest


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(name, header, rows):
    config.RESULTS_DATA.mkdir(exist_ok=True)
    with open(config.RESULTS_DATA / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print(f"results_data/{name}: {len(rows)} rows")


def copy_assets(phase3, images_dir):
    manifest = {}
    for architecture in config.ARCHITECTURES:
        for strategy in config.STRATEGIES:
            target = config.weights_path(architecture, strategy)
            source = phase3 / "runs" / target.parent.name / target.name
            manifest[target.relative_to(config.ASSETS_DIR).as_posix()] = copy(source, target)
    for target in (config.SPLIT_CSV, config.SPLIT_SHA256):
        manifest[target.relative_to(config.ASSETS_DIR).as_posix()] = copy(phase3 / "split" / target.name, target)
    for row in gallery_rows(read(config.SPLIT_CSV)):
        target = config.TRAIN_IMAGES_DIR / row["rel_path"]
        manifest[target.relative_to(config.ASSETS_DIR).as_posix()] = copy(images_dir / row["rel_path"], target)
    config.ASSETS_MANIFEST.write_text(json.dumps(manifest, indent=1), "utf-8")
    size = sum((config.ASSETS_DIR / name).stat().st_size for name in manifest)
    print(f"assets/: {len(manifest)} files, {size / 1e6:.0f} MB")


def spread(values):
    if len(values) != 5:
        raise RuntimeError(f"Expected five training seeds, found {len(values)}")
    return round(statistics.mean(values), 4), round(statistics.stdev(values), 4)


def seed_means(rows, *keys):
    """Averages the conditions inside each trained model first; the spread over the five seeds comes later."""
    cells = defaultdict(list)
    for row in rows:
        cells[tuple(row[k] for k in keys) + (row["Seed"],)].append((float(row["Accuracy"]), float(row["Macro-F1"])))
    result = defaultdict(list)
    for key, pairs in cells.items():
        result[key[:-1]].append((key[-1], *(statistics.mean(p[i] for p in pairs) for i in (0, 1))))
    return result


def write_results(phase3):
    test = read(phase3 / "test_evaluation" / "official_test" / "all_condition_metrics.csv")
    if len(test) != 45 * 36 or {r["N"] for r in test} != {"12630"}:
        raise RuntimeError("The official test metrics are not complete")
    for row in test:
        row["Group"] = GROUPS[row["Group"]]

    summary, by_seed = [], []
    for (model, strategy, group), seeds in seed_means(test, "Model", "Strategy", "Group").items():
        summary.append(("test", model, strategy, group, *spread([s[1] for s in seeds]), *spread([s[2] for s in seeds])))
        if group == "unseen":
            by_seed += [("test", model, strategy, s, round(a, 4), round(f, 4)) for s, a, f in seeds]

    columns = {"clean": ("Clean_Val_Acc", "Clean_Val_Macro_F1"), "seen": ("Seen_mCA", "Seen_Mean_Macro_F1"),
               "unseen": ("Unseen_Acc", "Unseen_Macro_F1")}
    for row in read(phase3 / "final_summary" / "summary_mean_std_5seeds.csv"):
        for group, names in columns.items():
            summary.append(("validation", row["Model"], row["Strategy"], group,
                            *(row[f"{name}_{part}"] for name in names for part in ("mean", "std"))))
    by_seed += [("validation", r["Model"], r["Strategy"], r["Seed"], round(float(r["Mean_HeldOut_Acc"]), 4),
                 round(float(r["Mean_HeldOut_Macro_F1"]), 4))
                for r in read(phase3 / "unseen_validation" / "heldout_summary_all_pairs.csv")]

    metrics = ("Accuracy_mean", "Accuracy_std", "Macro-F1_mean", "Macro-F1_std")
    write("summary.csv", ("Set", "Model", "Strategy", "Group", *metrics), summary)
    write("unseen_by_seed.csv", ("Set", "Model", "Strategy", "Seed", "Accuracy", "Macro-F1"), by_seed)
    for name, key in (("test_by_corruption.csv", "Corruption"), ("test_by_severity.csv", "Severity")):
        rows = [r for r in test if key == "Corruption" or r["Group"] != "clean"]
        write(name, ("Model", "Strategy", "Group", key, *metrics), [
            (*keys, *spread([s[1] for s in seeds]), *spread([s[2] for s in seeds]))
            for keys, seeds in seed_means(rows, "Model", "Strategy", "Group", key).items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=config.PROJECT_DIR)
    project = parser.parse_args().project.expanduser().resolve()
    phase3 = project / "results" / "phase3_v2"
    copy_assets(phase3, project / "data" / "gtsrb_official" / "GTSRB" / "Final_Training" / "Images")
    write_results(phase3)
