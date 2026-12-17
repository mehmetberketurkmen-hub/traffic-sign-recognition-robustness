# Traffic Sign Recognition Under Image Corruption

A benchmarking and robustness study evaluating convolutional neural network architectures (**ResNet-18**, **MobileNetV3-Large**, and **ConvNeXt-Tiny**) on the **German Traffic Sign Recognition Benchmark (GTSRB)** under common visual corruptions across five severity levels.

## Project Roadmap

- [x] **Phase 1 — Baseline Training:** Trained ResNet-18, MobileNetV3-Large, and ConvNeXt-Tiny on clean GTSRB images (43 classes, 224×224 input).
- [x] **Phase 2 — Reproducible Corruption Evaluation:** Built a deterministic corruption pipeline across 4 corruption types × 5 severity levels, verified cross-model input consistency, and analyzed failure modes.
- [ ] **Phase 3 — Robustness Training (Upcoming):** AugMix and mixed-corruption training, followed by five-seed experiments.

---

## Baseline Results (Phase 1 & Phase 2)

All models are evaluated on the GTSRB test set (12,630 images) using identical deterministically seeded corrupted inputs across **Gaussian Noise**, **Motion Blur**, **Fog**, and **Brightness** (severities 1–5).

### Summary Performance Table

| Model | Clean Acc (%) | Clean Macro-F1 (%) | Gaussian Noise Avg (%) | Motion Blur Avg (%) | Fog Avg (%) | Brightness Avg (%) | Mean Corruption Acc (mCA, %) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-18** | **96.56** | **94.74** | **84.78** | **94.00** | 58.64 | **93.63** | **82.76** |
| **ConvNeXt-Tiny** | 95.43 | 92.77 | 60.05 | 93.42 | **62.62** | 89.44 | 76.38 |
| **MobileNetV3-Large** | 92.81 | 88.31 | 16.07 | 88.24 | 47.49 | 89.37 | 60.29 |

*Per-corruption values represent the mean accuracy across severities 1 through 5. Full per-severity metrics and per-image predictions are available in [`results/phase2_evaluation/corruption_metrics.csv`](results/phase2_evaluation/corruption_metrics.csv) and [`results/phase2_evaluation/per_image_predictions.csv`](results/phase2_evaluation/per_image_predictions.csv).*

### Accuracy Degradation Across Severities

![Performance Plots](results/phase2_evaluation/performance_plots.png)

### Visual Corruption Examples

![Representative Corruption Examples](results/phase2_evaluation/representative_examples.png)

---

## Key Finding: MobileNetV3-Large Collapse Under Gaussian Noise

While all architectures degrade substantially under severe fog, **MobileNetV3-Large** exhibits a sharp collapse under Gaussian noise even at low severity:

| Severity | Accuracy (%) | Macro-F1 (%) | Observation |
| :---: | :---: | :---: | :--- |
| **Clean** | 92.81 | 88.31 | Baseline performance |
| **Severity 1** | 36.99 | 36.96 | Steep initial drop |
| **Severity 3** | 9.93 | 6.63 | Strong prediction drift toward Class 13 |
| **Severity 5** | 5.70 | 0.25 | Near-total collapse into Class 13 predictions |

| Severity 1 | Severity 3 | Severity 5 |
| :---: | :---: | :---: |
| ![Sev 1](results/phase2_evaluation/mobilenet_cm_noise_sev1.png) | ![Sev 3](results/phase2_evaluation/mobilenet_cm_noise_sev3.png) | ![Sev 5](results/phase2_evaluation/mobilenet_cm_noise_sev5.png) |

---

## Reproducibility & Fixed Checkpoints

To ensure fair comparison across architectures, every corrupted test image is generated deterministically inside `CorruptedGTSRB.__getitem__` using an isolated NumPy RNG state seeded by image index, corruption type, and severity level:

```python
condition_id = 5 * CORRUPTIONS.index(self.corruption_name) + self.severity - 1
image_seed = 42 + idx + len(self.base_dataset) * condition_id
```

All evaluation scripts (`test_clean.py`, `test_corruptions.py`, `analyze_mobilenet.py`) share the same `CorruptedGTSRB` class and explicitly load fixed model checkpoints (weights excluded from Git via `.gitignore`):

| Model | Fixed Checkpoint Path |
| :--- | :--- |
| `resnet18` | `results/resnet18_20261024_001719/model_weights.pth` |
| `mobilenet_v3_large` | `results/mobilenet_v3_large_20261024_002430/model_weights.pth` |
| `convnext_tiny` | `results/convnext_tiny_20261024_004706/model_weights.pth` |

Running `src/verify_reproducibility.py` confirms:
- **0.0 maximum pixel difference** when generating the same corrupted image twice across all corruptions and severities.
- **Identical input batches** delivered to all three model evaluation pipelines.

---

## Phase 3 v2 Result Files: Notes

- `results/phase3_v2/validation_evaluation/convnext_tiny_seed4x/` (seeds 42–46) are earlier ConvNeXt-Tiny evaluations made before the AugMix runs were available. They are superseded by the matching `convnext_tiny_seed4x_3strategies/` folders, which cover all three strategies.
- Large prediction files are not in the repository: `heldout_per_image_predictions.csv` (under `results/phase3_v2/unseen_validation/`) and `val_predictions_*.csv` (under `results/phase3_v2/validation_evaluation/`). They are stored on Google Drive: https://drive.google.com/drive/folders/1LdZVaek7vpnSEFJbWdhoCG0bzVIc_84n
  This folder holds the `.pth` weights of all 45 training runs (`model_weights_v2/`) and the per-image prediction files for the held-out (unseen) and validation evaluations (as zip archives). They are not on GitHub because of their size.

---

## Repository Structure

```text
├── src/
│   ├── download_data.py          # GTSRB dataset download utility
│   ├── dataset.py                # Dataset preparation helpers
│   ├── train.py                  # Phase 1 baseline training script
│   ├── test_clean.py             # Clean test set evaluation
│   ├── test_corruptions.py       # Shared CorruptedGTSRB & full Phase 2 evaluation
│   ├── analyze_mobilenet.py      # MobileNetV3 Gaussian-noise confusion matrix analysis
│   ├── verify_reproducibility.py # Pixel-level & cross-model input verification
│   └── plot_results.py           # Degradation curve plotter
├── results/
│   ├── phase2_evaluation/        # Metrics CSVs, per-image predictions, plots, confusion matrices
│   └── <model>_<timestamp>/      # Per-model Phase 1 training logs (metrics.json, confusion_matrix.txt)
├── requirements.txt
└── README.md
```

---

## Setup & Usage

```bash
pip install -r requirements.txt
```

Run the verification and Phase 2 evaluation pipeline:

```bash
python src/verify_reproducibility.py
python src/test_clean.py
python src/analyze_mobilenet.py
python src/test_corruptions.py
python src/plot_results.py
```