"""CPU time of one image per model. Prints only.

  .venv/Scripts/python.exe tools/measure_speed.py
"""
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studio import config, engine

import torch

REPEATS = 10
base, val_indices = engine.load_validation_split()
item = engine.build_gallery(base, val_indices)[1]
_, tensor = engine.render(base, val_indices, item.position, None, 1)
batch = tensor.unsqueeze(0)
for architecture, label in config.ARCHITECTURES.items():
    models = engine.load_models(architecture)
    for strategy, model in models.items():
        times = []
        with torch.inference_mode():
            for _ in range(REPEATS + 2):
                start = time.perf_counter()
                model(batch)
                times.append((time.perf_counter() - start) * 1000)
        kept = times[2:]
        print(f"  {strategy}: median {statistics.median(kept):.0f} ms, min {min(kept):.0f}, max {max(kept):.0f}, "
              f"first pass {times[0]:.0f}")
