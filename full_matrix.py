import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, ConcatDataset
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Setup Paths & Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEIGHTS_PATH = "backend/app/ml/weights/quality_mobilenetv3_best.pth"

# Folders to combine for the full dataset evaluation
# (If all your images are already in one folder, replace this list with ["dataset/quality/master_dataset"])
SPLIT_DIRS = [
    "dataset/quality/split/train",
    "dataset/quality/split/validation",
    "dataset/quality/split/test"
]

# 2. Preprocessing (Resize + ImageNet Normalization)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load and combine all existing splits
loaded_datasets = []
class_names = None

for split_dir in SPLIT_DIRS:
    if os.path.exists(split_dir):
        ds = datasets.ImageFolder(root=split_dir, transform=transform)
        loaded_datasets.append(ds)
        if class_names is None:
            class_names = ds.classes
        print(f"Loaded {len(ds)} images from '{split_dir}'")
    else:
        print(f"Warning: '{split_dir}' not found, skipping.")

if not loaded_datasets:
    raise FileNotFoundError("No dataset folders were found. Check your SPLIT_DIRS paths.")

full_dataset = ConcatDataset(loaded_datasets)
total_images = len(full_dataset)
dataloader = DataLoader(full_dataset, batch_size=32, shuffle=False)

# 3. Load Your Best MobileNetV3-Large Model
print(f"\nLoading MobileNetV3-Large weights from '{WEIGHTS_PATH}' on {device}...")
model = models.mobilenet_v3_large(weights=None)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(class_names))
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
model.to(device)
model.eval()

# 4. Generate Predictions for All Images
all_preds = []
all_labels = []

print(f"Evaluating all {total_images} images (Full Dataset - Backup Matrix)...")
with torch.no_grad():
    for images, labels in dataloader:
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

# 5. Print Metrics
acc = accuracy_score(all_labels, all_preds) * 100
print(f"\nFull Dataset Accuracy ({total_images} images): {acc:.2f}%")
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

# 6. Plot and Save the Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_names,
    yticklabels=class_names
)
plt.title(f'Full Dataset Confusion Matrix ({total_images} Images | Acc: {acc:.2f}%)')
plt.xlabel('Predicted Quality')
plt.ylabel('Actual Quality')
plt.tight_layout()

output_file = 'full_confusion_matrix.png'
plt.savefig(output_file, dpi=300)
print(f"Success! Saved '{output_file}' in your project folder.")