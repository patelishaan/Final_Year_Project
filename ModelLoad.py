# ================================================================
# model_load.py  —  Full Evaluation of Trained DR Model  v2
# ================================================================

import os
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, classification_report,
                              cohen_kappa_score, roc_auc_score)
from sklearn.preprocessing import label_binarize
import seaborn as sns
import matplotlib.pyplot as plt
import timm

from albumentations import Compose, Resize, Normalize, CLAHE
from albumentations.pytorch import ToTensorV2

# ================================================================
# 1.  CONFIG  —  must match training settings
# ================================================================
DATA_DIR      = r"D:\messidor 2 images\messidor-2\messidor-2\preprocess"
CSV_FILE      = r"D:\messidor 2 images\messidor_data.csv"
MODEL_WEIGHTS = "dr_model_v2_best.pth"

BACKBONE      = "efficientnet"   # "efficientnet" or "retfound"
NUM_CLASSES   = 5
IMAGE_SIZE    = 380
BATCH_SIZE    = 16
DROPOUT_HEAD  = 0.4

CLASS_NAMES   = ["Grade 0 (None)",
                 "Grade 1 (Mild)",
                 "Grade 2 (Moderate)",
                 "Grade 3 (Severe)",
                 "Grade 4 (Proliferative)"]

# ================================================================
# 2.  DATA  (same val split as training — random_state=42 is key)
# ================================================================
df = pd.read_csv(CSV_FILE)
_, val_df = train_test_split(df, test_size=0.2, stratify=df["diagnosis"],
                             random_state=42)
val_df = val_df.reset_index(drop=True)
print(f"Validation samples: {len(val_df)}")

# ================================================================
# 3.  TRANSFORMS
# ================================================================
val_transform = Compose([
    Resize(IMAGE_SIZE, IMAGE_SIZE),
    CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0),
    Normalize(),
    ToTensorV2(),
])

# ================================================================
# 4.  DATASET
# ================================================================
class DRDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df        = df.reset_index(drop=True)
        self.img_dir   = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row      = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["id_code"])
        img      = cv2.imread(img_path)
        img      = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            img = self.transform(image=img)["image"]
        label = torch.tensor(int(row["diagnosis"]), dtype=torch.long)
        return img, label

val_dataset = DRDataset(val_df, DATA_DIR, val_transform)
val_loader  = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                         shuffle=False, num_workers=4, pin_memory=True)

# ================================================================
# 5.  MODEL  (must match training definition exactly)
# ================================================================
class EfficientNetB4DR(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=DROPOUT_HEAD):
        super().__init__()
        self.backbone = timm.create_model(
            "tf_efficientnet_b4.ns_jft_in1k",
            pretrained=False,
            num_classes=0,
            drop_rate=dropout,
        )
        in_features = self.backbone.num_features
        self.head = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.SiLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.backbone(x)
        return self.head(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model  = EfficientNetB4DR(NUM_CLASSES).to(device)
model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))
model.eval()
print(f"Model loaded on: {device}")

# ================================================================
# 6.  INFERENCE
# ================================================================
all_preds, all_labels, all_probs = [], [], []

with torch.no_grad():
    for imgs, labels in val_loader:
        imgs   = imgs.to(device)
        logits = model(imgs)
        probs  = F.softmax(logits, dim=1)
        preds  = logits.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

all_probs = np.array(all_probs)
print("Inference complete.")

# ================================================================
# 7.  METRICS
# ================================================================
qwk = cohen_kappa_score(all_labels, all_preds, weights="quadratic")
acc = np.mean(np.array(all_preds) == np.array(all_labels))

# Multi-class AUC (One-vs-Rest)
labels_bin = label_binarize(all_labels, classes=list(range(NUM_CLASSES)))
auc = roc_auc_score(labels_bin, all_probs, multi_class="ovr", average="macro")

print(f"\n{'='*50}")
print(f"  Accuracy              : {acc:.4f}")
print(f"  Quadratic Weighted Kappa (QWK): {qwk:.4f}")
print(f"  Macro AUC (OvR)       : {auc:.4f}")
print(f"{'='*50}\n")

print("Classification Report:")
print(classification_report(all_labels, all_preds,
      target_names=CLASS_NAMES, digits=3))

# ================================================================
# 8.  CONFUSION MATRIX
# ================================================================
cm = confusion_matrix(all_labels, all_preds)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Raw counts
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[0])
axes[0].set_title("Confusion Matrix (Counts)", fontsize=13)
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("True")
axes[0].tick_params(axis="x", rotation=30)

# Row-normalised (recall per class)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[1])
axes[1].set_title("Confusion Matrix (Row-Normalised / Recall)", fontsize=13)
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("True")
axes[1].tick_params(axis="x", rotation=30)

plt.suptitle(f"DR Model Evaluation  |  QWK={qwk:.3f}  ACC={acc:.3f}  AUC={auc:.3f}",
             fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()
print("Confusion matrix saved to confusion_matrix.png")