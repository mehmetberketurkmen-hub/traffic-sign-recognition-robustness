import csv
import hashlib
import os
import platform
import random
import subprocess
from collections import defaultdict

import numpy as np

if not hasattr(np, "float_"):
    np.float_ = np.float64
if not hasattr(np, "int_"):
    np.int_ = np.int64

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import models, transforms
from torchvision.datasets import GTSRB
from imagecorruptions import corrupt

CORRUPTIONS = ["gaussian_noise", "motion_blur", "fog", "brightness"]
SEVERITIES = [1, 2, 3, 4, 5]
NUM_CLASSES = 43

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# v1: torchvision GTSRB-Training_fixed.zip (26,640 images), in-code track split (Phase 3 pilot).
DATA_DIR_V1 = os.path.join(BASE_DIR, "data")
# v2: official GTSRB_Final_Training_Images.zip (39,209 images), kept in its own folder.
# The two training archives are never merged.
DATA_DIR_V2 = os.path.join(BASE_DIR, "data", "gtsrb_official")
V2_IMAGES_SUBDIR = os.path.join("GTSRB", "Final_Training", "Images")
SPLIT_V2_CSV = os.path.join(BASE_DIR, "results", "phase3_v2", "split", "split_v2.csv")
SPLIT_V2_SHA256 = os.path.join(BASE_DIR, "results", "phase3_v2", "split", "split_v2.sha256")
PILOT_V1_DIR = os.path.join(BASE_DIR, "results", "phase3_pilot")

DATA_VERSIONS = ["v1", "v2"]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_cudnn_determinism():
    """Phase 3 v2 protocol: fixed for every run (all 45 runs use the same flags)."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return {
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }


def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_inside(path, parent):
    path = os.path.normcase(os.path.abspath(path))
    parent = os.path.normcase(os.path.abspath(parent))
    return path == parent or path.startswith(parent + os.sep)


def get_run_environment():
    """Library versions and git state recorded in every config.json."""
    import importlib.metadata as md

    def ver(pkg):
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return None

    def git(*args):
        try:
            out = subprocess.run(
                ["git", *args], cwd=BASE_DIR, capture_output=True, text=True, check=True
            )
            return out.stdout.strip()
        except Exception:
            return None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": ver("torchvision"),
        "numpy_version": np.__version__,
        "imagecorruptions_version": ver("imagecorruptions"),
        "scikit_learn_version": ver("scikit-learn"),
        "pillow_version": ver("Pillow"),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "git_commit": git("rev-parse", "HEAD"),
        "git_tracked_changes": None if status is None else bool(status),
    }


def get_base_transforms():
    resize = transforms.Resize((224, 224))
    to_tensor_norm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return resize, to_tensor_norm


def get_train_val_indices(data_dir, split_seed=42):
    """Reproduces the exact track-level 80/20 split from Phase 1 (src/dataset.py)."""
    full_train_data = GTSRB(root=data_dir, split="train", download=False)

    track_dict = defaultdict(list)
    for idx, (path, target) in enumerate(full_train_data._samples):
        filename = os.path.basename(path)
        track_id = filename.split("_")[0]
        unique_track_id = f"{target}_{track_id}"
        track_dict[unique_track_id].append(idx)

    all_tracks = list(track_dict.values())
    rng = random.Random(split_seed)
    rng.shuffle(all_tracks)

    split_idx = int(len(all_tracks) * 0.8)
    train_indices = []
    val_indices = []

    for track_images in all_tracks[:split_idx]:
        train_indices.extend(track_images)
    for track_images in all_tracks[split_idx:]:
        val_indices.extend(track_images)

    return full_train_data, train_indices, val_indices


class OfficialGTSRBTrain(Dataset):
    """Official GTSRB training images (GTSRB_Final_Training_Images.zip), listed by the split file.

    samples: list of (relative_path, class_id). Paths are relative to the v2 Images folder,
    e.g. "00014/00003_00012.ppm". Returns (PIL RGB image, class_id) like torchvision's GTSRB.
    """

    def __init__(self, data_root, samples):
        self.images_dir = os.path.join(data_root, V2_IMAGES_SUBDIR)
        self._samples = [(os.path.join(self.images_dir, rel), label) for rel, label in samples]

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, idx):
        path, label = self._samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
        return img, label


def read_split_csv(split_csv):
    with open(split_csv, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    expected = {"rel_path", "class_id", "track_id", "split"}
    if not rows or not expected.issubset(rows[0].keys()):
        raise ValueError(f"Split file {split_csv} must have columns {sorted(expected)}")
    return rows


def load_split_v2(split_csv=SPLIT_V2_CSV, data_root=DATA_DIR_V2, sha256_file=SPLIT_V2_SHA256):
    """Reads the fixed v2 split file. The split is never recomputed here."""
    if not os.path.isfile(split_csv):
        raise FileNotFoundError(f"Split file not found: {split_csv} (run src/make_split_v2.py once)")

    split_hash = sha256_of_file(split_csv)
    if sha256_file and os.path.isfile(sha256_file):
        with open(sha256_file, "r") as f:
            recorded = f.read().split()[0].strip()
        if recorded != split_hash:
            raise RuntimeError(
                f"Split hash mismatch: {split_csv} is {split_hash}, {sha256_file} records {recorded}"
            )

    rows = read_split_csv(split_csv)
    samples = [(r["rel_path"], int(r["class_id"])) for r in rows]
    train_indices = [i for i, r in enumerate(rows) if r["split"] == "train"]
    val_indices = [i for i, r in enumerate(rows) if r["split"] == "val"]
    if len(train_indices) + len(val_indices) != len(rows):
        raise ValueError("Split file contains rows that are neither 'train' nor 'val'")

    dataset = OfficialGTSRBTrain(data_root, samples)
    split_info = {
        "data_version": "v2",
        "data_root": os.path.relpath(data_root, BASE_DIR).replace("\\", "/"),
        "split_file": os.path.relpath(split_csv, BASE_DIR).replace("\\", "/"),
        "split_sha256": split_hash,
    }
    return dataset, train_indices, val_indices, split_info


def get_data(data_version, split_seed=42):
    """Returns (base_dataset, train_indices, val_indices, split_info) for v1 or v2."""
    if data_version == "v1":
        dataset, train_indices, val_indices = get_train_val_indices(DATA_DIR_V1, split_seed=split_seed)
        split_info = {
            "data_version": "v1",
            "data_root": "data",
            "split_file": None,
            "split_sha256": None,
        }
        return dataset, train_indices, val_indices, split_info
    if data_version == "v2":
        return load_split_v2()
    raise ValueError(f"Unknown data version: {data_version}")


def create_model(model_name, num_classes=NUM_CLASSES, pretrained=True):
    if model_name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif model_name == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return model


class CleanGTSRBSubset(Dataset):
    def __init__(self, base_dataset, indices):
        self.base_dataset = base_dataset
        self.indices = indices
        self.resize, self.to_tensor_norm = get_base_transforms()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        orig_idx = self.indices[idx]
        img, label = self.base_dataset[orig_idx]
        img = self.resize(img)
        return self.to_tensor_norm(img), label


class AugMixGTSRBSubset(Dataset):
    """Returns (clean, aug1, aug2) views for standard AugMix + JSD consistency training."""

    def __init__(
        self,
        base_dataset,
        indices,
        severity=3,
        mixture_width=3,
        chain_depth=-1,
        alpha=1.0,
        all_ops=False,
    ):
        self.base_dataset = base_dataset
        self.indices = indices
        self.resize, self.to_tensor_norm = get_base_transforms()
        self.augmix = transforms.AugMix(
            severity=severity,
            mixture_width=mixture_width,
            chain_depth=chain_depth,
            alpha=alpha,
            all_ops=all_ops,
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        orig_idx = self.indices[idx]
        img, label = self.base_dataset[orig_idx]
        img = self.resize(img)

        clean_tensor = self.to_tensor_norm(img)
        aug1_tensor = self.to_tensor_norm(self.augmix(img))
        aug2_tensor = self.to_tensor_norm(self.augmix(img))

        return (clean_tensor, aug1_tensor, aug2_tensor), label


class MixedCorruptionGTSRBSubset(Dataset):
    """Randomly mixes clean images (prob=clean_prob) and corrupted images (prob=1-clean_prob)."""

    def __init__(
        self,
        base_dataset,
        indices,
        clean_prob=0.5,
        corruptions=None,
        severities=None,
    ):
        self.base_dataset = base_dataset
        self.indices = indices
        self.clean_prob = clean_prob
        self.corruptions = corruptions if corruptions is not None else CORRUPTIONS
        self.severities = severities if severities is not None else SEVERITIES
        self.resize, self.to_tensor_norm = get_base_transforms()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        orig_idx = self.indices[idx]
        img, label = self.base_dataset[orig_idx]
        img = self.resize(img)

        if random.random() >= self.clean_prob:
            c_name = random.choice(self.corruptions)
            sev = random.choice(self.severities)
            img_np = np.array(img)
            corrupted_np = corrupt(img_np, corruption_name=c_name, severity=sev)
            img = Image.fromarray(corrupted_np)

        return self.to_tensor_norm(img), label


class CorruptedValGTSRB(Dataset):
    """Deterministic validation dataset using the exact Phase 2 per-image seeding formula."""

    def __init__(self, base_dataset, indices, corruption_name=None, severity=1, seed_offset=42):
        self.base_dataset = base_dataset
        self.indices = indices
        self.corruption_name = corruption_name
        self.severity = severity
        self.seed_offset = seed_offset
        self.resize, self.to_tensor_norm = get_base_transforms()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        orig_idx = self.indices[idx]
        img, label = self.base_dataset[orig_idx]
        img = self.resize(img)

        if self.corruption_name is not None:
            img_np = np.array(img)
            condition_id = 5 * CORRUPTIONS.index(self.corruption_name) + self.severity - 1
            image_seed = self.seed_offset + idx + len(self.indices) * condition_id
            rng_state = np.random.get_state()
            try:
                np.random.seed(image_seed)
                corrupted_np = corrupt(
                    img_np,
                    corruption_name=self.corruption_name,
                    severity=self.severity,
                )
            finally:
                np.random.set_state(rng_state)
            img = Image.fromarray(corrupted_np)

        return self.to_tensor_norm(img), label, orig_idx