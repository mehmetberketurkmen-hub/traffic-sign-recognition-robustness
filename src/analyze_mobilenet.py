import os
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, accuracy_score
from test_corruptions import (
    CorruptedGTSRB,
    MODEL_CHECKPOINTS,
    create_model,
    BASE_DIR,
    DATA_DIR,
    PHASE2_DIR,
    DEVICE,
    BATCH_SIZE,
    NUM_CLASSES
)


def main():
    weight_path = MODEL_CHECKPOINTS['mobilenet_v3_large']
    checkpoint_rel = os.path.relpath(weight_path, BASE_DIR).replace('\\', '/')
    print(f"Loading mobilenet_v3_large from {checkpoint_rel}")

    model = create_model('mobilenet_v3_large', NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(weight_path, map_location=DEVICE, weights_only=True))
    model.eval()

    severities = [1, 3, 5]

    for sev in severities:
        print(f"\nEvaluating MobileNetV3 - Gaussian Noise Severity {sev}")

        test_dataset = CorruptedGTSRB(
            root=DATA_DIR,
            split='test',
            corruption_name='gaussian_noise',
            severity=sev
        )
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        all_preds = []
        all_labels = []
        all_indices = []

        with torch.no_grad():
            for images, labels, indices in test_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_indices.extend(indices.numpy())

        acc = accuracy_score(all_labels, all_preds) * 100
        top_classes = Counter(all_preds).most_common(5)
        print(f"Accuracy: {acc:.2f}%")
        print(f"Top 5 predicted classes for Severity {sev}: {top_classes}")

        df_preds = pd.DataFrame({
            'Image_ID': all_indices,
            'True_Label': all_labels,
            'Predicted_Label': all_preds
        })
        preds_save_path = os.path.join(PHASE2_DIR, f'mobilenet_predictions_sev{sev}.csv')
        df_preds.to_csv(preds_save_path, index=False)

        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(14, 10))
        sns.heatmap(cm, cmap='Oranges', xticklabels=False, yticklabels=False)
        plt.title(f'MobileNetV3 Confusion Matrix - Gaussian Noise Severity {sev}')
        plt.xlabel('Predicted Class')
        plt.ylabel('True Class')
        plt.tight_layout()

        save_path = os.path.join(PHASE2_DIR, f'mobilenet_cm_noise_sev{sev}.png')
        plt.savefig(save_path, dpi=300)
        plt.close()

    print("\nMobileNetV3 analysis complete.")


if __name__ == "__main__":
    main()