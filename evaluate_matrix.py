import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Device Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # use GPU if available, else use the CPU
print(f"Running final test evaluation on device: {device}")

# 2. Test Transforms (No augmentation — exact ImageNet normalization matching training)
test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) 
])

# 3. Point Strictly to the Untouched Test Set
TEST_DIR = os.path.join("dataset", "quality", "split", "test")
print(f"Loading unseen test images from: {TEST_DIR}")

test_dataset = datasets.ImageFolder(root=TEST_DIR, transform=test_transforms)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
classes = test_dataset.classes
print(f"Detected classes ({len(classes)}): {classes}")
print(f"Total unseen test images: {len(test_dataset)}")

# 4. Rebuild MobileNetV3 Large Architecture to be used for inference on the unseen test set
model = models.mobilenet_v3_large(weights=None)
num_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(num_features, len(classes))

# 5. Load Your Saved Best Weights from Step 1
weights_path = os.path.join("backend", "app", "ml", "weights", "quality_mobilenetv3_best.pth")
if not os.path.exists(weights_path):
    print(f"Error: Weights file not found at {weights_path}")
    sys.exit(1)

model.load_state_dict(torch.load(weights_path, map_location=device))
model.to(device)
model.eval()

# 6. Run Inference on Unseen Test Images
all_preds = []
all_labels = []

print("Evaluating unseen test images with MobileNetV3 Large...")
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

# 7. Print Overall Test Accuracy & Classification Report
test_acc = accuracy_score(all_labels, all_preds) * 100

print("\n" + "=" * 55)
print(f"  FINAL UNSEEN TEST SET ACCURACY: {test_acc:.2f}%")
print("=" * 55)
print("              CLASSIFICATION REPORT")
print("=" * 55)
print(classification_report(all_labels, all_preds, target_names=classes, digits=4))

# 8. Generate and Save Confusion Matrix Plot
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(7, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes,
    cbar=False,
    annot_kws={"size": 14}
)
plt.xlabel("Predicted Label", fontsize=12, fontweight="bold")
plt.ylabel("True Label", fontsize=12, fontweight="bold")
plt.title(f"Guso Quality Classification - Unseen Test Set\n(Accuracy: {test_acc:.2f}%, N={len(test_dataset)})", fontsize=13, fontweight="bold", pad=15)
plt.tight_layout()

output_path = "test_confusion_matrix.png"
plt.savefig(output_path, dpi=300)
print(f"\n[+] Unseen test confusion matrix saved to: {output_path}")

plt.show()