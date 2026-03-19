# ================================================================
# ModelLoad.py  —  Final Evaluation with Test Time Augmentation
# Dataset  : APTOS 2019 test set  (never seen during training)
# Model    : dr_model_v3_merged_best.pth
# ================================================================

import os
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (cohen_kappa_score, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.preprocessing import label_binarize
import seaborn as sns
import matplotlib.pyplot as plt
import timm
from tqdm import tqdm

from albumentations import (
    Compose, Resize, Normalize,
    HorizontalFlip, VerticalFlip, Transpose,
    RandomBrightnessContrast, CLAHE,
)
from albumentations.pytorch import ToTensorV2

# ================================================================
# CONFIG
# ================================================================
MODEL_WEIGHTS   = "dr_model_v3_merged_best.pth"
APTOS_TEST_CSV  = r"D:\APTOS2019\test.csv"
APTOS_TEST_DIR  = r"D:\APTOS2019\test_images\test_images"

NUM_CLASSES     = 5
IMAGE_SIZE      = 380
BATCH_SIZE      = 16
DROPOUT_HEAD    = 0.4
TTA_STEPS       = 8        # number of augmented views per image
                            # higher = more accurate but slower
                            # 8 is a good balance

CLASS_NAMES     = [
    "Grade 0 — No DR",
    "Grade 1 — Mild",
    "Grade 2 — Moderate",
    "Grade 3 — Severe",
    "Grade 4 — Proliferative DR",
]

# ================================================================
# MODEL  —  must match training definition exactly
# ================================================================
class OrdinalModel(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=DROPOUT_HEAD):
        super().__init__()
        self.backbone = timm.create_model(
            "tf_efficientnet_b4.ns_jft_in1k",
            pretrained=False,   # loading our own weights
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
            nn.Linear(512, num_classes - 1),
        )

    def forward(self, x):
        return self.head(self.backbone(x))


# ================================================================
# DATASET
# ================================================================
class TestDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df        = df.reset_index(drop=True)
        self.img_dir   = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row      = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["id_code"] + ".png")
        img      = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            img = self.transform(image=img)["image"]
        label = torch.tensor(int(row["diagnosis"]), dtype=torch.long)
        return img, label


# ================================================================
# TTA TRANSFORMS
# Each entry is one augmented "view" of the image.
# View 0 is always the clean baseline (no augmentation).
# Views 1-7 add geometric and intensity variations.
# ================================================================
def get_tta_transforms():
    base = [
        Resize(IMAGE_SIZE, IMAGE_SIZE),
        CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0),
    ]
    end  = [Normalize(), ToTensorV2()]

    return [
        # 0 — clean baseline
        Compose(base + end),
        # 1 — horizontal flip
        Compose(base + [HorizontalFlip(p=1.0)] + end),
        # 2 — vertical flip
        Compose(base + [VerticalFlip(p=1.0)] + end),
        # 3 — transpose
        Compose(base + [Transpose(p=1.0)] + end),
        # 4 — H + V flip
        Compose(base + [HorizontalFlip(p=1.0), VerticalFlip(p=1.0)] + end),
        # 5 — brightness up
        Compose(base + [RandomBrightnessContrast(
            brightness_limit=(0.1, 0.2), contrast_limit=0, p=1.0)] + end),
        # 6 — brightness down
        Compose(base + [RandomBrightnessContrast(
            brightness_limit=(-0.2, -0.1), contrast_limit=0, p=1.0)] + end),
        # 7 — contrast boost
        Compose(base + [RandomBrightnessContrast(
            brightness_limit=0, contrast_limit=(0.1, 0.2), p=1.0)] + end),
    ]


# ================================================================
# TTA INFERENCE
# For each image:
#   1. Apply TTA_STEPS different transforms
#   2. Run model on each version
#   3. Average the sigmoid cumulative probabilities
#   4. Convert averaged probs to grade prediction
# ================================================================
def tta_inference(model, df, img_dir, device):
    tta_transforms = get_tta_transforms()[:TTA_STEPS]

    all_preds  = []
    all_labels = []
    all_probs  = []   # for AUC calculation

    model.eval()

    print(f"\nRunning TTA inference ({TTA_STEPS} views per image)...")

    for idx in tqdm(range(len(df)), desc="TTA Inference", unit="img"):
        row      = df.iloc[idx]
        img_path = os.path.join(img_dir, row["id_code"] + ".png")
        img_bgr  = cv2.imread(img_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Collect predictions from each TTA view
        view_probs = []
        with torch.no_grad():
            for transform in tta_transforms:
                tensor = transform(image=img_rgb)["image"]
                tensor = tensor.unsqueeze(0).to(device)
                logits    = model(tensor)
                cum_probs = torch.sigmoid(logits)   # shape [1, num_classes-1]
                view_probs.append(cum_probs.cpu().numpy())

        # Average cumulative probs across all views
        avg_cum_probs = np.mean(view_probs, axis=0)[0]  # shape [num_classes-1]

        # Convert to grade: count how many thresholds are exceeded
        pred = int((avg_cum_probs > 0.5).sum())

        # Build full class probability distribution for AUC
        # P(grade=0) = 1 - P(grade>0)
        # P(grade=k) = P(grade>k-1) - P(grade>k)
        # P(grade=4) = P(grade>3)
        full_probs = np.zeros(NUM_CLASSES)
        full_probs[0] = 1 - avg_cum_probs[0]
        for k in range(1, NUM_CLASSES - 1):
            full_probs[k] = avg_cum_probs[k-1] - avg_cum_probs[k]
        full_probs[NUM_CLASSES - 1] = avg_cum_probs[NUM_CLASSES - 2]
        full_probs = np.clip(full_probs, 0, 1)
        full_probs /= full_probs.sum()   # renormalise to sum to 1

        all_preds.append(pred)
        all_labels.append(int(row["diagnosis"]))
        all_probs.append(full_probs)

    return (np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs))


# ================================================================
# MAIN
# ================================================================
if __name__ == "__main__":

    # ── Load test CSV ─────────────────────────────────────────────
    test_df = pd.read_csv(APTOS_TEST_CSV)
    print(f"Test samples  : {len(test_df)}")
    print(f"Class distribution:\n{test_df['diagnosis'].value_counts().sort_index()}\n")

    # ── Load model ────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = OrdinalModel(NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))
    model.eval()
    print(f"Weights loaded: {MODEL_WEIGHTS}")

    # ── TTA Inference ─────────────────────────────────────────────
    all_labels, all_preds, all_probs = tta_inference(
        model, test_df, APTOS_TEST_DIR, device
    )

    # ── Metrics ───────────────────────────────────────────────────
    qwk = cohen_kappa_score(all_labels, all_preds, weights="quadratic")
    acc = np.mean(all_labels == all_preds)

    # Multi-class AUC (One-vs-Rest)
    labels_bin = label_binarize(all_labels, classes=list(range(NUM_CLASSES)))
    auc = roc_auc_score(labels_bin, all_probs,
                        multi_class="ovr", average="macro")

    print(f"\n{'='*55}")
    print(f"  Accuracy                     : {acc:.4f}")
    print(f"  Quadratic Weighted Kappa (QWK): {qwk:.4f}")
    print(f"  Macro AUC (One-vs-Rest)       : {auc:.4f}")
    print(f"  TTA views used               : {TTA_STEPS}")
    print(f"{'='*55}\n")

    print("Classification Report:")
    print(classification_report(
        all_labels, all_preds,
        target_names=CLASS_NAMES, digits=3
    ))

    # ── Confusion matrix ──────────────────────────────────────────
    cm      = confusion_matrix(all_labels, all_preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    short_names = ["Grade 0", "Grade 1", "Grade 2", "Grade 3", "Grade 4"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=short_names, yticklabels=short_names,
                ax=axes[0])
    axes[0].set_title("Confusion Matrix — Raw Counts", fontsize=13)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    axes[0].tick_params(axis="x", rotation=30)

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=short_names, yticklabels=short_names,
                ax=axes[1])
    axes[1].set_title("Confusion Matrix — Row Normalised (Recall)", fontsize=13)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    axes[1].tick_params(axis="x", rotation=30)

    plt.suptitle(
        f"DR Model — Final Test Evaluation  |  "
        f"QWK={qwk:.3f}   ACC={acc:.3f}   AUC={auc:.3f}   TTA={TTA_STEPS}x",
        fontsize=13, y=1.01
    )
    plt.tight_layout()
    plt.savefig("confusion_matrix_test.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Confusion matrix saved to: confusion_matrix_test.png")