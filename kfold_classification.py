import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset, ConcatDataset
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt

# 1. Reproducibility & Device Setup
SEED = 42 # 42 in the seed ensures reproducibility across runs
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running 5-Fold Cross-Validation on device: {device}")

# 2. Dataset Paths (Strictly Train + Validation ONLY — Test remains untouched)
BASE_DIR = os.path.join("dataset", "quality", "split")
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "validation")

# 3. Transforms (Matching Step 1: Augmentation for train folds ONLY)
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=30),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Build two identically ordered pools so train folds get augmentation and val folds stay clean
train_part_aug = datasets.ImageFolder(root=TRAIN_DIR, transform=train_transforms)
val_part_aug = datasets.ImageFolder(root=VAL_DIR, transform=train_transforms)
assert train_part_aug.classes == val_part_aug.classes, "Class folders in train and validation do not match!"

# Build clean pools for validation folds (no augmentation)
train_part_clean = datasets.ImageFolder(root=TRAIN_DIR, transform=val_transforms)
val_part_clean = datasets.ImageFolder(root=VAL_DIR, transform=val_transforms)

# Combine the augmented and clean datasets into a single pool for cross-validation
aug_pool = ConcatDataset([train_part_aug, val_part_aug])
clean_pool = ConcatDataset([train_part_clean, val_part_clean])

# 3. Prepare Labels for Stratified K-Fold - this is where splitting is done based on the original labels, not the augmented ones
all_labels = np.array(train_part_aug.targets + val_part_aug.targets)
num_classes = len(train_part_aug.classes)

print(f"Class mapping: {train_part_aug.class_to_idx}")
print(f"Total Train+Val pool size: {len(all_labels)} images (Test set excluded)")

# 4. Cross-Validation & Early Stopping Settings
K_FOLDS = 5
MAX_EPOCHS = 25
PATIENCE = 5
MIN_DELTA = 0.001
BATCH_SIZE = 16 # set to 16 to stabilize BatchNorm layers on RTX 2050 (we drop to 8 if it hits out-of-memory)

skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
# Helper function to get a fresh MobileNetV3-Large model for each fold
def get_fresh_model():
    weights = models.MobileNet_V3_Large_Weights.DEFAULT
    model = models.mobilenet_v3_large(weights=weights)
    num_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(num_features, num_classes)
    return model.to(device)

fold_summaries = []

# 5. Stratified 5-Fold Training Loop - The outer loop
for fold, (train_ids, val_ids) in enumerate(skf.split(np.zeros(len(all_labels)), all_labels)):
    print("\n" + "=" * 55)
    print(f"  FOLD {fold + 1}/{K_FOLDS} | Train: {len(train_ids)} images | Val: {len(val_ids)} images")
    print("=" * 55)

    train_sub = Subset(aug_pool, train_ids)
    val_sub = Subset(clean_pool, val_ids)

    train_loader = DataLoader(train_sub, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_sub, batch_size=BATCH_SIZE, shuffle=False)

    model = get_fresh_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    epochs_no_improve = 0

    # The inner loop for training and validation for each fold
    for epoch in range(MAX_EPOCHS):
        # --- Training Phase ---
        model.train()
        train_loss_sum = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * images.size(0)

        train_loss = train_loss_sum / len(train_sub)

        # --- Validation Phase ---
        model.eval()
        val_loss_sum = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss_sum += loss.item() * images.size(0)

                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_loss = val_loss_sum / len(val_sub)
        val_acc = 100.0 * correct / total

        # --- Early Stopping Check ---
        # It's like a break, then proceed to the next fold if no improvement for 5 consecutive epochs
        if val_loss < best_val_loss - MIN_DELTA:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch + 1
            epochs_no_improve = 0
            status = "-> New Best"
        else:
            epochs_no_improve += 1
            status = f"-> No improvement ({epochs_no_improve}/{PATIENCE})"

        print(
            f"Epoch [{epoch+1:02d}/{MAX_EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% {status}"
        )

        if epochs_no_improve >= PATIENCE:
            print(f"[Early Stopping] Fold {fold + 1} stopped at Epoch {epoch + 1} (Best Epoch: {best_epoch})")
            break

    fold_summaries.append({
        "fold": fold + 1,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc
    })
    print(f">>> Fold {fold + 1} Result: Best Epoch {best_epoch} | Val Loss: {best_val_loss:.4f} | Val Acc: {best_val_acc:.2f}%")

# 6. Final Cross-Validation Summary
accs = [f["best_val_acc"] for f in fold_summaries]
losses = [f["best_val_loss"] for f in fold_summaries]
mean_acc = np.mean(accs)
std_acc = np.std(accs)
mean_loss = np.mean(losses)

print("\n" + "=" * 55)
print("      FINAL 5-FOLD CROSS-VALIDATION RESULTS")
print("=" * 55)
for f in fold_summaries:
    print(
        f"Fold {f['fold']} | Best Epoch: {f['best_epoch']:02d} | "
        f"Best Val Loss: {f['best_val_loss']:.4f} | Best Val Acc: {f['best_val_acc']:.2f}%"
    )
print("-" * 55)
print(f"Mean Validation Accuracy: {mean_acc:.2f}% ± {std_acc:.2f}%")
print(f"Mean Validation Loss:     {mean_loss:.4f}")
print("=" * 55)

# 7. Save Bar Chart for Your Thesis Documentation
folds_labels = [f"Fold {f['fold']}" for f in fold_summaries]

plt.figure(figsize=(8, 5))
bars = plt.bar(folds_labels, accs, color="#2B6CB0", width=0.55, edgecolor="black", alpha=0.9)
plt.axhline(mean_acc, color="red", linestyle="--", linewidth=1.5, label=f"Mean: {mean_acc:.2f}% (±{std_acc:.2f}%)")

for bar, acc in zip(bars, accs):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.4,
        f"{acc:.2f}%",
        ha="center",
        va="bottom",
        fontweight="bold"
    )

plt.ylim(max(0, min(accs) - 5), 102)
plt.ylabel("Validation Accuracy (%)", fontweight="bold")
plt.title("5-Fold Stratified Cross-Validation Results (MobileNetV3 Large)", fontweight="bold", pad=12)
plt.legend(loc="lower right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

chart_path = "kfold_results.png"
plt.savefig(chart_path, dpi=300)
print(f"\n[+] Cross-validation chart saved to: {chart_path}")