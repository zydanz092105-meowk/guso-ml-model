import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# 1. Reproducibility & Device Setup
torch.manual_seed(42) # set to 42 for reproducibility
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on device: {device}")

# 2. Dataset Paths (Strictly Train & Validation — Test remains untouched) - folders should be structured as dataset/quality/split/train/class_x and dataset/quality/split/validation/class_x
BASE_DIR = os.path.join("dataset", "quality", "split")
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "validation")

# 3. Transforms (Augmentation on Train ONLY; ImageNet normalization on both)
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=30),
    transforms.ColorJitter(brightness=0.2, contrast=0.2), 
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) # ImageNet normalization
])
# Validation transforms (no augmentation, just resizing and normalization)
val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
# Load Datasets
train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=train_transforms)
val_dataset = datasets.ImageFolder(root=VAL_DIR, transform=val_transforms)

print(f"Class mapping: {train_dataset.class_to_idx}")
print(f"Training images: {len(train_dataset)} | Validation images: {len(val_dataset)}")

# Batch size 16 stabilizes BatchNorm layers on RTX 2050 (drop to 8 if it hits out-of-memory)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# 4. Load Pre-trained MobileNetV3 Large & Modify Classifier
print("Loading pre-trained MobileNetV3 Large weights...")
weights = models.MobileNet_V3_Large_Weights.DEFAULT
model = models.mobilenet_v3_large(weights=weights)

num_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(num_features, len(train_dataset.classes))
model = model.to(device)

# 5. Loss Function & Optimizer
criterion = nn.CrossEntropyLoss() # cross-entropy loss for multi-class classification
optimizer = optim.Adam(model.parameters(), lr=0.0005, weight_decay=1e-4) # Adam optimizer with weight decay for regularization

# 6. Training & Early Stopping Configuration
MAX_EPOCHS = 30
PATIENCE = 5          # Stop if validation loss does not improve for 5 consecutive epochs
MIN_DELTA = 0.001     # Minimum drop in validation loss to count as an improvement

# This means that if the validation loss does not decrease by at least 0.001 for 5 consecutive epochs, training will stop early.
best_val_loss = float("inf")
best_val_acc = 0.0
best_epoch = 0
epochs_no_improve = 0
# save_dir = os.path.join("weights")
save_dir = os.path.join("backend", "app", "ml", "weights")
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, "quality_mobilenetv3_best.pth")

# History lists for plotting paper-ready curves
history = {
    "train_loss": [],
    "val_loss": [],
    "train_acc": [],
    "val_acc": []
}

print(f"\nStarting training (Max Epochs: {MAX_EPOCHS}, Early Stopping Patience: {PATIENCE})...\n")

for epoch in range(MAX_EPOCHS):
    # --- Training Phase ---
    model.train() # Set model to training mode (enables dropout, batchnorm updates, etc.)
    train_running_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()

    train_loss = train_running_loss / len(train_dataset)
    train_acc = 100.0 * train_correct / train_total

    # --- Validation Phase ---
    model.eval() # Set model to evaluation mode (disables dropout, batchnorm updates, etc.)
    val_running_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():    # Disable gradient calculation for validation to save memory and computations
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()
    # Calculate average validation loss and accuracy
    val_loss = val_running_loss / len(val_dataset)
    val_acc = 100.0 * val_correct / val_total

    # Record metrics
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    # --- Early Stopping Check ---
    if val_loss < best_val_loss - MIN_DELTA:
        best_val_loss = val_loss # Update best validation loss
        best_val_acc = val_acc # Update best validation accuracy
        best_epoch = epoch + 1 # Update best epoch (1-indexed for readability)
        epochs_no_improve = 0
        torch.save(model.state_dict(), save_path) # save the best model weights based on validation loss
        status = f"-> Saved Best Model (Val Loss: {best_val_loss:.4f})"
    else: # Otherwise No improvement and proceed to next epoch
        epochs_no_improve += 1 # Increment counter for early stopping until it reaches 5 and stops training
        status = f"-> No improvement ({epochs_no_improve}/{PATIENCE})"

    print(
        f"Epoch [{epoch+1:02d}/{MAX_EPOCHS}] | "
        f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
        f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% {status}"
    )

    if epochs_no_improve >= PATIENCE:
        print(f"\n[EARLY STOPPING TRIGGERED] Stopped at Epoch {epoch+1}. Best model was at Epoch {best_epoch}.")
        break

print("\n" + "=" * 55)
print(f"Training Complete!")
print(f"Best Epoch:               {best_epoch}")
print(f"Best Validation Loss:     {best_val_loss:.4f}")
print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
print(f"Best Weights Saved To:    {save_path}")
print("=" * 55)

# 7. Save Training & Validation Curves 
epochs_ran = range(1, len(history["train_loss"]) + 1)

plt.figure(figsize=(12, 5))

# Loss Curve
plt.subplot(1, 2, 1)
plt.plot(epochs_ran, history["train_loss"], label="Train Loss", marker="o")
plt.plot(epochs_ran, history["val_loss"], label="Validation Loss", marker="o")
plt.axvline(x=best_epoch, color="red", linestyle="--", label=f"Best Epoch ({best_epoch})")
plt.title("Training vs. Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, alpha=0.3)

# Accuracy Curve
plt.subplot(1, 2, 2)
plt.plot(epochs_ran, history["train_acc"], label="Train Accuracy", marker="o")
plt.plot(epochs_ran, history["val_acc"], label="Validation Accuracy", marker="o")
plt.axvline(x=best_epoch, color="red", linestyle="--", label=f"Best Epoch ({best_epoch})")
plt.title("Training vs. Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
curve_output = "training_curves.png"
plt.savefig(curve_output, dpi=300)
print(f"[+] Training & Early Stopping curves saved to: {curve_output}")