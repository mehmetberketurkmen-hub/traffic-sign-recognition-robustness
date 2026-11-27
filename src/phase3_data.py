import os
import random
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


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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