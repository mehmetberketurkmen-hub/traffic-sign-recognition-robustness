"""Images, corruptions and predictions. No Streamlit here, so the checks can import it directly.

Corruptions are not re-implemented. Every image goes through the benchmark's own dataset classes:
  clean and seen corruptions : phase3_data.CorruptedValGTSRB
  unseen corruptions         : eval_unseen_corruptions_v2.HeldOutValDataset
"""
from . import config, runtime_env  # noqa: F401  (runtime_env must come before torch)

import importlib.machinery
import io
import sys
import threading
import types
import warnings
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from PIL import Image, ImageOps

from .files import sha256

for _name, _digest in config.BENCHMARK_SHA256.items():
    if sha256(config.BENCHMARK_SRC / _name) != _digest:
        raise RuntimeError(f"benchmark_src/{_name} differs from the benchmark version")
if str(config.BENCHMARK_SRC) not in sys.path:
    sys.path.insert(0, str(config.BENCHMARK_SRC))

from phase3_data import CORRUPTIONS, NUM_CLASSES, SEVERITIES, CorruptedValGTSRB, create_model, load_split_v2

# The evaluation file imports scikit-learn for its metrics. The demo uses only its dataset class, so an empty stand-in
# is given for the moment of the import. This saves several seconds at every start.
_metrics = types.ModuleType("sklearn.metrics")
_metrics.accuracy_score = _metrics.f1_score = None
_metrics.__spec__ = importlib.machinery.ModuleSpec("sklearn.metrics", None)
_sklearn = types.ModuleType("sklearn")
_sklearn.__spec__ = importlib.machinery.ModuleSpec("sklearn", None)
_saved = {name: sys.modules.get(name) for name in ("sklearn", "sklearn.metrics")}
sys.modules.update({"sklearn": _sklearn, "sklearn.metrics": _metrics})
try:
    from eval_unseen_corruptions_v2 import HELD_OUT, HeldOutValDataset
finally:
    for _name, _module in _saved.items():
        if _module is None:
            del sys.modules[_name]
        else:
            sys.modules[_name] = _module

SEEN = tuple(CORRUPTIONS)
UNSEEN = tuple(HELD_OUT)

# The benchmark code reseeds NumPy's global generator, so only one browser session may use it at a time.
_LOCK = threading.Lock()


class UploadError(ValueError):
    """The uploaded file cannot be used; the message is shown to the user."""


@dataclass(frozen=True)
class GalleryItem:
    base_index: int  # row in split_v2.csv, the benchmark's Orig_Train_Idx
    position: int  # position in the validation split, part of the seen-corruption seed
    class_id: int


@dataclass(frozen=True)
class Prediction:
    top: tuple  # ((class_id, confidence), ...) best first

    @property
    def class_id(self):
        return self.top[0][0]

    @property
    def confidence(self):
        return self.top[0][1]


@dataclass(frozen=True)
class Analysis:
    original: np.ndarray  # 224x224 RGB before corruption
    model_input: np.ndarray  # 224x224 RGB after corruption, before normalisation
    predictions: dict


class _PixelTap:
    """Wraps the dataset's own ToTensor + Normalize step and keeps the pixels that enter it."""

    def __init__(self, transform):
        self.transform = transform
        self.pixels = None

    def __call__(self, image):
        self.pixels = np.array(image)
        return self.transform(image)


def load_validation_split():
    base, _, val_indices, _ = load_split_v2(
        split_csv=str(config.SPLIT_CSV), data_root=str(config.TRAIN_DATA_ROOT),
        sha256_file=str(config.SPLIT_SHA256),
    )
    if len(base) != config.EXPECTED_IMAGES or len(val_indices) != config.EXPECTED_VAL_IMAGES:
        raise RuntimeError("The split does not match the fixed v2 validation split")
    return base, val_indices


def build_gallery(base, val_indices):
    """Fixed rule, no model involved: first two validation tracks per class, last frame of each."""
    tracks = defaultdict(dict)
    for position, base_index in enumerate(val_indices):
        path, class_id = base._samples[base_index]
        track, frame = path.replace("\\", "/").rsplit("/", 1)[1].split(".")[0].split("_")
        best = tracks[class_id].get(track)
        if best is None or int(frame) > best[0]:
            tracks[class_id][track] = (int(frame), GalleryItem(base_index, position, class_id))
    return [
        tracks[class_id][track][1]
        for class_id in sorted(tracks)
        for track in sorted(tracks[class_id])[:config.GALLERY_TRACKS_PER_CLASS]
    ]


def make_dataset(base, indices, corruption, severity):
    if corruption is None or corruption in SEEN:
        return CorruptedValGTSRB(base, indices, corruption_name=corruption, severity=severity)
    return HeldOutValDataset(base, indices, corruption, severity)


def render(base, indices, position, corruption, severity):
    """Returns (uint8 pixels, model input tensor) exactly as the benchmark dataset builds them."""
    dataset = make_dataset(base, indices, corruption, severity)
    tap = dataset.to_tensor_norm = _PixelTap(dataset.to_tensor_norm)
    with _LOCK:
        tensor = dataset[position][0]
    return tap.pixels, tensor


def load_models(architecture):
    """Returns {strategy: model} for one architecture. The models stay on the CPU."""
    models = {}
    for strategy in config.STRATEGIES:
        with torch.device("meta"):  # no memory and no random start values; every value comes from the file
            model = create_model(architecture, num_classes=NUM_CLASSES, pretrained=False)
        state = torch.load(config.weights_path(architecture, strategy), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True, assign=True)
        models[strategy] = model.eval()
    return models


_models = {}
_model_locks = {architecture: threading.Lock() for architecture in config.ARCHITECTURES}


def get_models(architecture):
    """Loaded once per process; a second caller waits for the first instead of loading again."""
    with _model_locks[architecture]:
        if architecture not in _models:
            _models[architecture] = load_models(architecture)
        return _models[architecture]


def preload(cases):
    """Background work at the start: the prepared cases first, then the other architectures, each run once,
    because the first run of a network is slower. cases: (architecture, base_index, corruption, severity)."""
    def work():
        for case in cases:
            analyse_gallery(*case)
        for architecture in config.ARCHITECTURES:
            predict(get_models(architecture), torch.zeros(3, 224, 224))

    threading.Thread(target=work, name="preload", daemon=True).start()


def predict(models, tensor):
    result = {}
    with torch.inference_mode():
        for strategy, model in models.items():
            best = model(tensor.unsqueeze(0)).softmax(dim=1)[0].topk(config.TOP_K)
            result[strategy] = Prediction(tuple(zip(best.indices.tolist(), best.values.tolist())))
    return result


def analyse(models, base, indices, position, corruption, severity):
    original, _ = render(base, indices, position, None, 1)
    pixels, tensor = render(base, indices, position, corruption, severity)
    return Analysis(original, pixels, predict(models, tensor))


@lru_cache(maxsize=1)
def validation():
    """(images, validation indices, gallery)"""
    base, val_indices = load_validation_split()
    return base, val_indices, build_gallery(base, val_indices)


def gallery_item(base_index):
    return next(g for g in validation()[2] if g.base_index == base_index)


@lru_cache(maxsize=256)
def analyse_gallery(architecture, base_index, corruption, severity):
    base, val_indices, _ = validation()
    return analyse(get_models(architecture), base, val_indices, gallery_item(base_index).position, corruption, severity)


def decode_upload(content):
    """Bytes -> PIL RGB image. Works in memory only; raises UploadError with a readable message."""
    if len(content) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise UploadError(f"The file is larger than {config.MAX_UPLOAD_MB} MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)  # own limit below
            image = Image.open(io.BytesIO(content), formats=("PNG", "JPEG", "BMP", "PPM", "WEBP"))
        width, height = image.size
        if width * height > config.MAX_UPLOAD_PIXELS:
            raise UploadError(f"The image is too large ({width} x {height} pixels).")
        if min(width, height) < config.MIN_UPLOAD_SIDE:
            raise UploadError(f"The image is too small ({width} x {height} pixels).")
        image = ImageOps.exif_transpose(image)
        if "A" in image.getbands() or "transparency" in image.info:  # transparent areas become white
            rgba = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
        return image.convert("RGB")
    except UploadError:
        raise
    except Exception as error:  # Pillow raises many different types for damaged files
        raise UploadError("This file could not be read as an image. It may be damaged or in another format.") from error


def analyse_upload(models, image, corruption, severity):
    """An upload is a one-image dataset, so the benchmark classes give it a fixed, repeatable seed:
    seen 42 + condition, unseen 1000003 + condition, condition = 5 * corruption index + severity - 1.
    """
    return analyse(models, [(image, -1)], [0], 0, corruption, severity)
