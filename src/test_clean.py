import os
import torch
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from test_corruptions import (
    CorruptedGTSRB,
    MODEL_CHECKPOINTS,
    MODELS_TO_TEST,
    create_model,
    BASE_DIR,
    DATA_DIR,
    PHASE2_DIR,
    DEVICE,
    BATCH_SIZE,
    NUM_CLASSES
)


def main():
    test_dataset = CorruptedGTSRB(root=DATA_DIR, split='test', corruption_name=None)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    results = []

    for model_name in MODELS_TO_TEST:
        weight_path = MODEL_CHECKPOINTS[model_name]
        checkpoint_rel = os.path.relpath(weight_path, BASE_DIR).replace('\\', '/')
        print(f"Testing {model_name} from {checkpoint_rel}")

        model = create_model(model_name, NUM_CLASSES).to(DEVICE)
        model.load_state_dict(torch.load(weight_path, map_location=DEVICE, weights_only=True))
        model.eval()

        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels, _ in test_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='macro')
        results.append({
            'Model': model_name,
            'Checkpoint': checkpoint_rel,
            'Clean_Accuracy': round(acc * 100, 2),
            'Clean_Macro_F1': round(f1 * 100, 2)
        })

    df_results = pd.DataFrame(results)
    save_path = os.path.join(PHASE2_DIR, 'clean_test_metrics.csv')
    df_results.to_csv(save_path, index=False)
    print("\nClean test results:")
    print(df_results.to_string(index=False))


if __name__ == "__main__":
    main()