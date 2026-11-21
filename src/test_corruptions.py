import os
import random
import torch
import torch.nn as nn
import numpy as np

if not hasattr(np, 'float_'):
    np.float_ = np.float64
if not hasattr(np, 'int_'):
    np.int_ = np.int64

import pandas as pd
import matplotlib.pyplot as plt
from torchvision import models, transforms
from torchvision.datasets import GTSRB
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, f1_score
from imagecorruptions import corrupt
from tqdm import tqdm
from PIL import Image


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CORRUPTIONS = ['gaussian_noise', 'motion_blur', 'fog', 'brightness']
SEVERITIES = [1, 2, 3, 4, 5]
MODELS_TO_TEST = ['resnet18', 'mobilenet_v3_large', 'convnext_tiny']
NUM_CLASSES = 43
BATCH_SIZE = 64

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
PHASE2_DIR = os.path.join(RESULTS_DIR, 'phase2_evaluation')
os.makedirs(PHASE2_DIR, exist_ok=True)

MODEL_CHECKPOINTS = {
    'resnet18': os.path.join(RESULTS_DIR, 'resnet18_20261024_001719', 'model_weights.pth'),
    'mobilenet_v3_large': os.path.join(RESULTS_DIR, 'mobilenet_v3_large_20261024_002430', 'model_weights.pth'),
    'convnext_tiny': os.path.join(RESULTS_DIR, 'convnext_tiny_20261024_004706', 'model_weights.pth')
}


class CorruptedGTSRB(Dataset):
    def __init__(self, root, split='test', corruption_name=None, severity=1):
        self.base_dataset = GTSRB(root=root, split=split, download=False)
        self.corruption_name = corruption_name
        self.severity = severity

        self.resize = transforms.Resize((224, 224))
        self.to_tensor_norm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, label = self.base_dataset[idx]
        img = self.resize(img)

        if self.corruption_name:
            img_np = np.array(img)
            condition_id = (
                5 * CORRUPTIONS.index(self.corruption_name)
                + self.severity - 1
            )
            image_seed = (
                42 + idx + len(self.base_dataset) * condition_id
            )
            rng_state = np.random.get_state()
            try:
                np.random.seed(image_seed)
                corrupted_np = corrupt(
                    img_np,
                    corruption_name=self.corruption_name,
                    severity=self.severity
                )
            finally:
                np.random.set_state(rng_state)
            img = Image.fromarray(corrupted_np)

        img_tensor = self.to_tensor_norm(img)
        return img_tensor, label, idx


def create_model(model_name, num_classes):
    if model_name == 'resnet18':
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == 'mobilenet_v3_large':
        model = models.mobilenet_v3_large(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    elif model_name == 'convnext_tiny':
        model = models.convnext_tiny(weights=None)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    return model


def generate_visual_examples():
    print("\nGenerating visual examples of corruptions...")
    base_dataset = GTSRB(root=DATA_DIR, split='test', download=False)

    orig_img, _ = base_dataset[1000]
    orig_img = orig_img.resize((224, 224))
    orig_np = np.array(orig_img)

    fig, axes = plt.subplots(len(CORRUPTIONS), len(SEVERITIES) + 1, figsize=(15, 10))

    for i, c_name in enumerate(CORRUPTIONS):
        axes[i, 0].imshow(orig_np)
        axes[i, 0].set_title("Clean Image")
        axes[i, 0].axis('off')

        for j, sev in enumerate(SEVERITIES):
            condition_id = 5 * CORRUPTIONS.index(c_name) + sev - 1
            image_seed = 42 + 1000 + len(base_dataset) * condition_id
            rng_state = np.random.get_state()
            try:
                np.random.seed(image_seed)
                c_img = corrupt(orig_np, corruption_name=c_name, severity=sev)
            finally:
                np.random.set_state(rng_state)
            axes[i, j + 1].imshow(c_img)
            axes[i, j + 1].set_title(f"{c_name}\nSev: {sev}")
            axes[i, j + 1].axis('off')

    plt.tight_layout()
    plot_path = os.path.join(PHASE2_DIR, "representative_examples.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Visual examples saved to: {plot_path}")


def evaluate_all():
    all_results = []
    per_image_predictions = []

    print(f"\n{'='*50}\nSTARTING PHASE 2: CORRUPTION EVALUATION\n{'='*50}")

    for model_name in MODELS_TO_TEST:
        weight_path = MODEL_CHECKPOINTS[model_name]
        checkpoint_rel = os.path.relpath(weight_path, BASE_DIR).replace('\\', '/')
        print(f"\nLoading {model_name} from {checkpoint_rel}...")

        model = create_model(model_name, NUM_CLASSES)
        model.load_state_dict(torch.load(weight_path, map_location=DEVICE, weights_only=True))
        model.to(DEVICE)
        model.eval()

        for c_name in CORRUPTIONS:
            for sev in SEVERITIES:
                print(f"Testing [{model_name}] -> {c_name} (Severity {sev})")

                dataset = CorruptedGTSRB(root=DATA_DIR, split='test', corruption_name=c_name, severity=sev)
                loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

                all_preds = []
                all_labels = []
                all_indices = []

                with torch.no_grad():
                    for images, labels, indices in tqdm(loader, leave=False):
                        images, labels = images.to(DEVICE), labels.to(DEVICE)
                        outputs = model(images)
                        _, preds = torch.max(outputs, 1)

                        all_preds.extend(preds.cpu().numpy())
                        all_labels.extend(labels.cpu().numpy())
                        all_indices.extend(indices.numpy())

                acc = accuracy_score(all_labels, all_preds)
                macro_f1 = f1_score(all_labels, all_preds, average='macro')

                all_results.append({
                    "Model": model_name,
                    "Checkpoint": checkpoint_rel,
                    "Corruption": c_name,
                    "Severity": sev,
                    "Accuracy": round(acc * 100, 2),
                    "Macro-F1": round(macro_f1 * 100, 2)
                })

                for idx, t_label, p_label in zip(all_indices, all_labels, all_preds):
                    per_image_predictions.append({
                        "Model": model_name,
                        "Corruption": c_name,
                        "Severity": sev,
                        "Image_ID": idx,
                        "True_Label": t_label,
                        "Predicted_Label": p_label
                    })

    df_results = pd.DataFrame(all_results)
    df_results.to_csv(os.path.join(PHASE2_DIR, "corruption_metrics.csv"), index=False)

    df_preds = pd.DataFrame(per_image_predictions)
    df_preds.to_csv(os.path.join(PHASE2_DIR, "per_image_predictions.csv"), index=False)

    print(f"\nAll evaluations complete! Results saved to {PHASE2_DIR}")
    return df_results


if __name__ == "__main__":
    generate_visual_examples()
    evaluate_all()