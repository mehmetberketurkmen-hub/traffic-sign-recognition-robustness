"""Compares the demo with the benchmark: source files, pixels and stored predictions. Writes nothing.

  .venv/Scripts/python.exe checks/check_fidelity.py [resnet18 | mobilenet_v3_large | convnext_tiny]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from studio import config, engine

import numpy as np
import pandas as pd
import torch

SAMPLE_CLASSES = (1, 14, 25, 38)  # one gallery image each
architecture = sys.argv[1] if len(sys.argv) > 1 else config.DEFAULT_ARCHITECTURE
if architecture == "convnext_tiny":  # slow on two threads, so a smaller sample
    SAMPLE_CLASSES = SAMPLE_CLASSES[:1]
print("architecture:", architecture)
CONDITIONS = [(None, 0)] + [(c, s) for c in engine.SEEN + engine.UNSEEN for s in engine.SEVERITIES]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

print("CUDA visible:", torch.cuda.is_available(), "| threads:", torch.get_num_threads())
for name in config.BENCHMARK_SHA256:
    same = engine.sha256(config.PROJECT_DIR / "src" / name) == engine.sha256(config.BENCHMARK_SRC / name)
    print(f"source {name}: {'identical to the project' if same else 'DIFFERENT'}")

models = engine.load_models(architecture)

run = f"{architecture}_seed{config.TRAINING_SEED}"
manifest = json.loads((config.HELDOUT_PREDICTIONS_DIR / run / "heldout_eval_manifest.json").read_text("utf-8"))
for strategy in config.STRATEGIES:
    same = engine.sha256(config.weights_path(architecture, strategy)) == manifest["checkpoints"][strategy]["sha256"]
    print(f"weights {strategy}: {'same file as in the benchmark' if same else 'DIFFERENT'}")

base, val_indices = engine.load_validation_split()
gallery = engine.build_gallery(base, val_indices)
assert all(val_indices[g.position] == g.base_index for g in gallery)
items = [next(g for g in gallery if g.class_id == c) for c in SAMPLE_CLASSES]
wanted = {g.base_index for g in items}
print(f"gallery: {len(gallery)} images, {len({g.class_id for g in gallery})} classes")

stored = {}
for strategy in config.STRATEGIES:
    path = config.SEEN_PREDICTIONS_DIR / run / f"val_predictions_{strategy}.csv"
    if not path.is_file():  # ConvNeXt AugMix was evaluated later, into its own folder
        path = config.SEEN_PREDICTIONS_DIR / f"{run}_3strategies" / path.name
    frame = pd.read_csv(path)
    frame["Strategy"] = strategy
    for r in frame[frame.Orig_Train_Idx.isin(wanted)].itertuples():
        stored[r.Strategy, r.Corruption, r.Severity, r.Orig_Train_Idx] = (r.True_Label, r.Predicted_Label)
frame = pd.read_csv(config.HELDOUT_PREDICTIONS_DIR / run / "heldout_per_image_predictions.csv")
for r in frame[frame.Orig_Train_Idx.isin(wanted)].itertuples():
    stored[r.Strategy, r.Corruption, r.Severity, r.Orig_Train_Idx] = (r.True_Label, r.Predicted_Label)

pixel_errors = compared = 0
differences = []
for item in items:
    for corruption, severity in CONDITIONS:
        pixels, tensor = engine.render(base, val_indices, item.position, corruption, severity or 1)
        # Untouched benchmark dataset, and its tensor turned back into pixels.
        reference = engine.make_dataset(base, val_indices, corruption, severity or 1)[item.position][0]
        restored = ((reference * STD + MEAN) * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
        if not torch.equal(tensor, reference) or not np.array_equal(pixels, restored):
            pixel_errors += 1
            print("PIXEL DIFFERENCE", item, corruption, severity)
        for strategy, prediction in engine.predict(models, tensor).items():
            label, expected = stored[strategy, corruption or "clean", severity, item.base_index]
            assert label == item.class_id
            compared += 1
            if expected != prediction.class_id:
                differences.append((item.base_index, strategy, corruption, severity, expected, prediction))

print(f"pixels: {len(items) * len(CONDITIONS)} images compared, {pixel_errors} different")
print(f"predictions: {compared} compared with the stored CSV values, {len(differences)} different")
for difference in differences:
    print("  ", difference)
sys.exit(1 if pixel_errors or differences else 0)
