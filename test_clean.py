import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
import pandas as pd
import os

PROJECT_DIR = r"C:\Users\Berke\OneDrive\Masaüstü\Bitirme_Projesi"
DATA_DIR = os.path.join(PROJECT_DIR, "data")
BATCH_SIZE = 64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_model(model_name, num_classes=43):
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

def find_weight_file(base_dir, model_name):
    search_name = 'mobilenet' if model_name == 'mobilenet_v3_large' else model_name.split('_')[0]
    for root, dirs, files in os.walk(base_dir):
        if search_name in os.path.basename(root) and 'model_weights.pth' in files:
            return os.path.join(root, 'model_weights.pth')
    raise FileNotFoundError(f"Could not find model_weights.pth for {model_name}")

def main():
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_dataset = datasets.GTSRB(root=DATA_DIR, split='test', transform=transform, download=True)
    
    torch.manual_seed(42)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    models_to_test = ['resnet18', 'mobilenet_v3_large', 'convnext_tiny']
    results = []

    for model_name in models_to_test:
        model = get_model(model_name).to(DEVICE)
        weight_path = find_weight_file(os.path.join(PROJECT_DIR, 'results'), model_name)
        model.load_state_dict(torch.load(weight_path, map_location=DEVICE, weights_only=True))
        model.eval()

        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='macro')
        results.append({'Model': model_name, 'Clean_Accuracy': acc, 'Clean_Macro_F1': f1})

    df_results = pd.DataFrame(results)
    results_dir = os.path.join(PROJECT_DIR, 'results', 'phase2_evaluation')
    os.makedirs(results_dir, exist_ok=True)
    
    save_path = os.path.join(results_dir, 'clean_test_metrics.csv')
    df_results.to_csv(save_path, index=False)

if __name__ == "__main__":
    main()