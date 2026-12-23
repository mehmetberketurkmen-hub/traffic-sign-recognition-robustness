# Traffic Sign Robustness Studio

Interactive demo of the GTSRB robustness benchmark. It applies a corruption to a traffic sign and shows, for the same
input, what three training strategies (Clean, AugMix, Mixed corruption) predict. It runs on the CPU and needs no
internet connection.

| Tab | Content |
| --- | --- |
| Studio | Any gallery or uploaded image, seven corruptions, severities 1 to 5, three architectures |
| Guided demo | The presentation in six steps: normal sign, corruption, comparison, unseen corruption, limitation, findings |
| Scenarios | Four prepared ResNet-18 examples, including one where all strategies fail |
| Results | Official test and validation results of all 45 trained models, mean and standard deviation over five seeds |

All predictions are computed live by the trained models of training seed 42. The gallery holds 83 validation images.
The demo contains no official test image; the Results tab only reads summary tables.

## Installation

Needs Python 3.11. In PowerShell, inside this folder:

    py -3.11 -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt

Then collect the model weights and gallery images. They are too large for GitHub (about 525 MB) and go into `assets/`:

    .venv\Scripts\python.exe tools\prepare_assets.py --project C:\path\to\traffic-sign-recognition-robustness

The project folder must contain the trained runs (`results/phase3_v2/runs`), the official training images
(`data/gtsrb_official`) and the test metrics. If you received a ready `assets` folder, copy it here and skip this step.

## Start

    .venv\Scripts\python.exe run_studio.py

The browser opens by itself at http://localhost:8501. Stop with Ctrl+C. On Windows, `Start_Studio.bat` does the same with a double click.

`run_studio.py` also switches off the browser's automatic page translation, by adding a "notranslate" mark to the
index.html of Streamlit inside this virtual environment.

Keys: the right and left arrow keys (or a presenter remote) change the step of the guided demo, F switches full screen.
Any key or click skips the opening animation; reloading the page plays it again.
The line on the corrupted image can be dragged to compare it with the original.

## Checks

    .venv\Scripts\python.exe checks\check_ui.py
    .venv\Scripts\python.exe checks\check_fidelity.py resnet18

- `check_ui.py` operates every control: all 83 images, all corruptions and severities, all architectures, uploads
  (including damaged files), scenarios and the guided demo.
- `check_fidelity.py` compares pixels and predictions with the stored benchmark results. It needs the project folder;
  set `TRAFFIC_SIGN_PROJECT` if the folder is not found.

## Files

- `studio/config.py`: paths and fixed settings
- `studio/style.css`, `studio/behaviour.js`: look, animations and presenter keys
- `studio/engine.py`: corruptions and predictions, using the benchmark's own dataset classes
- `benchmark_src/`: exact copies of two benchmark files; their SHA-256 is checked at every start
- `results_data/`: summary tables written by `tools/prepare_assets.py`
- `tools/find_scenarios.py`: searches the gallery and writes `scenarios/`
