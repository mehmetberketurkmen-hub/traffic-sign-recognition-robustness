"""Every path and fixed setting of the demo lives in this file."""
import os
from pathlib import Path

STUDIO_DIR = Path(__file__).resolve().parent.parent
BENCHMARK_SRC = STUDIO_DIR / "benchmark_src"  # byte-identical copies, see BENCHMARK_SHA256

# Everything the running demo reads. Written once by tools/prepare_assets.py.
ASSETS_DIR = STUDIO_DIR / "assets"
ASSETS_MANIFEST = ASSETS_DIR / "manifest.json"
TRAIN_DATA_ROOT = ASSETS_DIR / "gtsrb_official"  # only the 83 gallery images, all from the validation split
TRAIN_IMAGES_DIR = TRAIN_DATA_ROOT / "GTSRB" / "Final_Training" / "Images"
SPLIT_CSV = ASSETS_DIR / "split" / "split_v2.csv"
SPLIT_SHA256 = ASSETS_DIR / "split" / "split_v2.sha256"
RESULTS_DATA = STUDIO_DIR / "results_data"
RESULT_TABLES = ("summary.csv", "unseen_by_seed.csv", "test_by_corruption.csv", "test_by_severity.csv")
SCENARIOS_JSON = STUDIO_DIR / "scenarios" / "scenarios.json"  # written by tools/find_scenarios.py


def _find_project():
    """The thesis project. Only prepare_assets.py and check_fidelity.py read it; the running demo does not."""
    if os.environ.get("TRAFFIC_SIGN_PROJECT"):
        return Path(os.environ["TRAFFIC_SIGN_PROJECT"])
    if (STUDIO_DIR.parent / "src" / "phase3_data.py").is_file():  # demo folder inside a clone of the repository
        return STUDIO_DIR.parent
    return Path.home() / "OneDrive" / "Masaüstü" / "Bitirme_Projesi"


PROJECT_DIR = _find_project()
PHASE3 = PROJECT_DIR / "results" / "phase3_v2"
SEEN_PREDICTIONS_DIR = PHASE3 / "validation_evaluation"
HELDOUT_PREDICTIONS_DIR = PHASE3 / "unseen_validation"

BENCHMARK_SHA256 = {
    "phase3_data.py": "59e309490440c8a53484f10713f7936e22d9d708f7640c9cc2ce25660c31643e",
    "eval_unseen_corruptions_v2.py": "3d1b7360b4e2862f5784ec5f6b2709274f98695e18ab392b044972e24a8b91dd",
}

ARCHITECTURES = {
    "resnet18": "ResNet-18",
    "mobilenet_v3_large": "MobileNetV3-Large",
    "convnext_tiny": "ConvNeXt-Tiny",
}
DEFAULT_ARCHITECTURE = "resnet18"
SCENARIO_ARCHITECTURE = "resnet18"
TRAINING_SEED = 42
STRATEGIES = {
    "clean": ("Clean", "Trained on unmodified images only"),
    "augmix": ("AugMix", "Trained with AugMix augmentation"),
    "mixed_corruption": ("Mixed corruption", "Trained with the four seen corruptions"),
}

# What the Studio tab shows when the demo opens: Stop sign, track 00003 of the validation split, strong fog.
OPENING_IMAGE, OPENING_CORRUPTION, OPENING_SEVERITY = 22529, "fog", 5

EXPECTED_IMAGES = 39209
EXPECTED_VAL_IMAGES = 7830
GALLERY_TRACKS_PER_CLASS = 2

CPU_THREADS = 2
TOP_K = 3

MAX_UPLOAD_MB = 10  # keep equal to server.maxUploadSize in .streamlit/config.toml
MAX_UPLOAD_PIXELS = 40_000_000
MIN_UPLOAD_SIDE = 8
UPLOAD_TYPES = ["png", "jpg", "jpeg", "bmp", "ppm", "webp"]


def weights_path(architecture, strategy):
    return ASSETS_DIR / "runs" / f"{architecture}_{strategy}_seed{TRAINING_SEED}" / "model_weights.pth"
