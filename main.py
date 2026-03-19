# ================================================================
# main.py  —  Diabetic Retinopathy Training  v3
# Dataset : Messidor-2 Preprocessed (Kaggle)
# Model   : EfficientNet-B4 (Noisy Student / JFT-300M weights)
# ================================================================
#
# UPGRADES vs v2
#   [1] Ordinal Loss — penalises big grade mistakes more than small ones
#       directly optimises for QWK which is an ordinal metric
#   [2] Stronger oversampling — Grade 1/3/4 weighted with power 0.7
#       instead of 1.0, less aggressive but more balanced
#   [3] MixUp augmentation — blends two images + labels during training
#       forces model to learn smoother grade boundaries
#   [4] PATIENCE = 12, BATCH_SIZE = 16, EPOCHS = 40
# ================================================================

import os
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.cuda.amp import GradScaler, autocast
from sklearn.model_selection import train_test_split
from sklearn.metrics import cohen_kappa_score, classification_report
import timm                           # pip install timm
from tqdm import tqdm                 # pip install tqdm

from albumentations import (
    Compose, Resize, Normalize,
    HorizontalFlip, VerticalFlip, Transpose, RandomRotate90,
    ShiftScaleRotate, RandomBrightnessContrast,
    HueSaturationValue, CLAHE, GaussNoise, Blur,
    GridDistortion, OpticalDistortion, CoarseDropout,
)
from albumentations.pytorch import ToTensorV2

# ================================================================
# 1.  CONFIG  —  only change paths; the rest are tuned defaults
# ================================================================
DATA_DIR     = r"D:\messidor 2 images\messidor-2\messidor-2\preprocess"
CSV_FILE     = r"D:\messidor 2 images\messidor_data.csv"
SAVE_PATH    = "dr_model_v2_best.pth"

# ── Model choice ──────────────────────────────────────────────
# "efficientnet"  ->  EfficientNet-B4, Noisy Student weights (recommended)
# "retfound"      ->  RETFound ViT-L, retinal fundus pretrained
#                     Needs: pip install timm  and  the .pth from HuggingFace
#                     https://huggingface.co/rmaphoh/RETFound_cfp
BACKBONE      = "efficientnet"
RETFOUND_CKPT = r"RETFound_cfp.pth"   # only used when BACKBONE="retfound"

NUM_CLASSES   = 5
IMAGE_SIZE    = 380        # B4 native size, safe for 8GB VRAM
BATCH_SIZE    = 16         # increased from 12 — more stable gradients
EPOCHS        = 40         # increased — ordinal loss needs more time to converge
LR            = 2e-4
MIN_LR        = 1e-6
WEIGHT_DECAY  = 1e-4
WARMUP_EPOCHS = 3
LABEL_SMOOTH  = 0.1
PATIENCE      = 12         # increased from 7 — give model more time
DROPOUT_HEAD  = 0.4
USE_AMP       = True       # mixed precision — keep True for RTX 40-series
MIXUP_ALPHA   = 0.4        # MixUp strength — 0.4 is well-tested for medical imaging

# ================================================================
# 2.  DATA
# ================================================================
df = pd.read_csv(CSV_FILE)
print("Total samples:", len(df))
print("Class distribution:\n", df["diagnosis"].value_counts().sort_index(), "\n")

train_df, val_df = train_test_split(
    df, test_size=0.2, stratify=df["diagnosis"], random_state=42
)
train_df = train_df.reset_index(drop=True)
val_df   = val_df.reset_index(drop=True)

# ================================================================
# 3.  AUGMENTATION
#     CLAHE always on -> boosts microaneurysm / haemorrhage contrast
#     Geometric variety -> model doesn't learn orientation bias
#     CoarseDropout    -> forces learning of global features
# ================================================================
train_transform = Compose([
    Resize(IMAGE_SIZE, IMAGE_SIZE),

    # Geometry
    HorizontalFlip(p=0.5),
    VerticalFlip(p=0.5),
    Transpose(p=0.5),
    RandomRotate90(p=0.5),
    ShiftScaleRotate(
        shift_limit=0.05, scale_limit=0.1, rotate_limit=30,
        border_mode=cv2.BORDER_CONSTANT, value=0, p=0.7
    ),
    GridDistortion(num_steps=5, distort_limit=0.1, p=0.3),
    OpticalDistortion(distort_limit=0.1, shift_limit=0.05, p=0.3),

    # Intensity / colour
    CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.7),
    RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.6),
    HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20,
                       val_shift_limit=15, p=0.4),

    # Noise / blur
    GaussNoise(var_limit=(10.0, 50.0), p=0.3),
    Blur(blur_limit=3, p=0.2),

    # Regularisation dropout
    CoarseDropout(max_holes=8, max_height=IMAGE_SIZE // 10,
                  max_width=IMAGE_SIZE // 10, p=0.3),

    Normalize(),
    ToTensorV2(),
])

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
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            img = self.transform(image=img)["image"]
        label = torch.tensor(int(row["diagnosis"]), dtype=torch.long)
        return img, label

train_dataset = DRDataset(train_df, DATA_DIR, train_transform)
val_dataset   = DRDataset(val_df,   DATA_DIR, val_transform)

# Stronger weighted sampler — power 0.7 gives more weight to minority
# classes than uniform (1.0) but less aggressive than pure inverse frequency
# This specifically helps Grade 1 (54 samples) and Grade 3/4 (15/7 samples)
class_counts   = train_df["diagnosis"].value_counts().sort_index().values
sample_weights = [1.0 / (class_counts[lbl] ** 0.7) for lbl in train_df["diagnosis"]]
sampler = WeightedRandomSampler(
    weights=sample_weights, num_samples=len(sample_weights), replacement=True
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                          sampler=sampler, num_workers=0, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE,
                          shuffle=False,  num_workers=0, pin_memory=True)

# ================================================================
# 5.  MODEL  (defined in section 6 as OrdinalModel — see below)
# ================================================================

# ================================================================
# 6.  LOSS — Ordinal Loss + Label Smoothing
#
#     DR grading is an ORDERED scale: 0 < 1 < 2 < 3 < 4
#     Ordinal loss penalises predicting grade 0 when true is grade 4
#     much more than predicting grade 3 — this directly matches how
#     QWK is calculated (quadratic = big mistakes penalised much more)
#
#     Implementation: for a true label k, the model must predict
#     P(grade > 0), P(grade > 1), ..., P(grade > k-1) all as HIGH
#     and P(grade > k), ..., P(grade > 3) all as LOW
# ================================================================
class OrdinalLoss(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, smoothing=LABEL_SMOOTH):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing   = smoothing

    def forward(self, logits, targets):
        # Convert logits to cumulative probabilities P(grade > k)
        # using num_classes-1 binary thresholds
        batch_size = logits.size(0)

        # Build ordinal targets: for true label k,
        # target[i] = 1 if i < k else 0  (for i in 0..num_classes-2)
        # e.g. true label 2 -> [1, 1, 0, 0]
        ordinal_targets = torch.zeros(
            batch_size, self.num_classes - 1, device=logits.device
        )
        for i in range(self.num_classes - 1):
            ordinal_targets[:, i] = (targets > i).float()

        # Apply label smoothing to ordinal targets
        ordinal_targets = (ordinal_targets * (1 - self.smoothing) +
                           self.smoothing * 0.5)

        # Use the logits as cumulative threshold scores
        # Take the first (num_classes-1) logits as threshold logits
        threshold_logits = logits[:, :self.num_classes - 1]

        # Binary cross entropy on each threshold
        loss = F.binary_cross_entropy_with_logits(
            threshold_logits, ordinal_targets, reduction="mean"
        )
        return loss


class OrdinalModel(nn.Module):
    """
    Wraps EfficientNetB4DR so that the head outputs num_classes-1
    threshold logits for ordinal loss during training, but at inference
    we convert cumulative probs back to a grade prediction.
    """
    def __init__(self, num_classes=NUM_CLASSES, dropout=DROPOUT_HEAD):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = timm.create_model(
            "tf_efficientnet_b4.ns_jft_in1k",
            pretrained=True,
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
            nn.Linear(512, num_classes - 1),  # num_classes-1 thresholds
        )

    def forward(self, x):
        return self.head(self.backbone(x))

    def predict(self, x):
        """Convert threshold logits -> grade prediction for inference."""
        logits = self.forward(x)
        # P(grade > k) for each threshold
        cum_probs = torch.sigmoid(logits)
        # Grade = number of thresholds exceeded
        preds = cum_probs.gt(0.5).sum(dim=1)
        return preds, cum_probs


criterion = OrdinalLoss(NUM_CLASSES)

# ================================================================
# 7.  DEVICE + INSTANTIATE MODEL
# ================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

model = OrdinalModel(NUM_CLASSES).to(device)
print("EfficientNet-B4 (Noisy Student / JFT-300M) loaded with Ordinal head.")

# ================================================================
# 8.  OPTIMISER + SCHEDULER
#     AdamW with weight decay only on weight matrices (not bias/BN)
#     CosineAnnealingWarmRestarts for long multi-cycle training
# ================================================================
decay_params    = [p for n, p in model.named_parameters()
                   if p.requires_grad and "bias" not in n
                   and "bn" not in n and "norm" not in n]
no_decay_params = [p for n, p in model.named_parameters()
                   if p.requires_grad and ("bias" in n
                   or "bn" in n or "norm" in n)]

optimizer = torch.optim.AdamW([
    {"params": decay_params,    "weight_decay": WEIGHT_DECAY},
    {"params": no_decay_params, "weight_decay": 0.0},
], lr=LR)

scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, T_0=10, T_mult=1, eta_min=MIN_LR
)

scaler = GradScaler(enabled=USE_AMP)

# ================================================================
# 8.  TRAINING LOOP
# ================================================================
def mixup_batch(imgs, labels, alpha=MIXUP_ALPHA):
    """
    MixUp: blends two images and their labels with a random ratio.
    e.g. 60% Grade 2 image + 40% Grade 0 image -> mixed label [0.4, 0, 0.6, 0, 0]
    Forces model to learn smooth boundaries between adjacent grades.
    """
    lam    = np.random.beta(alpha, alpha)
    idx    = torch.randperm(imgs.size(0), device=imgs.device)
    mixed  = lam * imgs + (1 - lam) * imgs[idx]

    # Build soft ordinal targets for mixed sample
    # ordinal target for label k = [1]*k + [0]*(num_classes-1-k)
    def to_ordinal(targets):
        ord_t = torch.zeros(targets.size(0), NUM_CLASSES - 1, device=targets.device)
        for i in range(NUM_CLASSES - 1):
            ord_t[:, i] = (targets > i).float()
        return ord_t

    ord_a = to_ordinal(labels)
    ord_b = to_ordinal(labels[idx])
    mixed_ord = lam * ord_a + (1 - lam) * ord_b
    return mixed, mixed_ord


def warmup_lr(epoch, warmup_epochs=WARMUP_EPOCHS, base_lr=LR):
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    return None


def run_epoch(loader, train=True, epoch_num=0):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    phase = "Train" if train else "Val  "
    bar = tqdm(loader, desc=f"  Epoch {epoch_num:>2} {phase}",
               unit="batch", dynamic_ncols=True, leave=False)

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, labels in bar:
            imgs, labels = imgs.to(device), labels.to(device)

            with autocast(enabled=USE_AMP):
                if train:
                    # Apply MixUp during training only
                    mixed_imgs, mixed_ord_targets = mixup_batch(imgs, labels)
                    threshold_logits = model(mixed_imgs)
                    # MixUp loss: BCE directly against soft ordinal targets
                    loss = F.binary_cross_entropy_with_logits(
                        threshold_logits, mixed_ord_targets, reduction="mean"
                    )
                else:
                    threshold_logits = model(imgs)
                    loss = criterion(threshold_logits, labels)

            if train:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

            # Predictions: count how many thresholds exceeded
            cum_probs = torch.sigmoid(threshold_logits.detach())
            preds     = cum_probs.gt(0.5).sum(dim=1)

            correct    += (preds == labels).sum().item()
            total      += labels.size(0)
            total_loss += loss.item() * labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            bar.set_postfix(
                loss=f"{total_loss/total:.4f}",
                acc=f"{correct/total:.3f}",
            )

    bar.close()
    avg_loss = total_loss / total
    accuracy = correct / total
    qwk      = cohen_kappa_score(all_labels, all_preds, weights="quadratic")
    return avg_loss, accuracy, qwk


best_qwk         = -1.0
patience_counter = 0

print(f"\nStarting training — {EPOCHS} epochs | "
      f"batch {BATCH_SIZE} | image {IMAGE_SIZE}px\n")
print(f"{'Epoch':>6} | {'TrLoss':>8} | {'TrAcc':>7} | {'TrQWK':>7} | "
      f"{'VaLoss':>8} | {'VaAcc':>7} | {'VaQWK':>7} | {'LR':>9}")
print("-" * 80)

epoch_bar = tqdm(range(EPOCHS), desc="Overall Progress", unit="epoch", dynamic_ncols=True)

for epoch in epoch_bar:
    # Linear LR warmup
    warmup_target = warmup_lr(epoch)
    if warmup_target is not None:
        for pg in optimizer.param_groups:
            pg["lr"] = warmup_target

    tr_loss, tr_acc, tr_qwk = run_epoch(train_loader, train=True,  epoch_num=epoch+1)
    va_loss, va_acc, va_qwk = run_epoch(val_loader,   train=False, epoch_num=epoch+1)

    current_lr = optimizer.param_groups[0]["lr"]

    # Update outer bar with epoch summary
    epoch_bar.set_postfix(
        TrL=f"{tr_loss:.3f}", TrAcc=f"{tr_acc:.3f}", TrQWK=f"{tr_qwk:.3f}",
        VaL=f"{va_loss:.3f}", VaAcc=f"{va_acc:.3f}", VaQWK=f"{va_qwk:.3f}",
        LR=f"{current_lr:.1e}",
    )

    # Also print a clean line per epoch so history is visible above the bar
    tqdm.write(
        f"Ep {epoch+1:>2}/{EPOCHS} | "
        f"Tr  loss={tr_loss:.4f}  acc={tr_acc:.4f}  qwk={tr_qwk:.4f} | "
        f"Va  loss={va_loss:.4f}  acc={va_acc:.4f}  qwk={va_qwk:.4f} | "
        f"lr={current_lr:.2e}"
    )

    if epoch >= WARMUP_EPOCHS:
        scheduler.step()

    if va_qwk > best_qwk:
        best_qwk = va_qwk
        torch.save(model.state_dict(), SAVE_PATH)
        tqdm.write(f"         ✔  New best QWK {best_qwk:.4f} — checkpoint saved")
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            tqdm.write(f"\nEarly stopping at epoch {epoch+1}.")
            break

print(f"\nTraining complete.  Best Val QWK = {best_qwk:.4f}")
print(f"Best model saved to: {SAVE_PATH}")

# ================================================================
# 9.  FINAL CLASSIFICATION REPORT  (reload best checkpoint)
# ================================================================
model.load_state_dict(torch.load(SAVE_PATH, map_location=device))
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for imgs, labels in val_loader:
        imgs = imgs.to(device)
        logits    = model(imgs)
        cum_probs = torch.sigmoid(logits)
        preds     = cum_probs.gt(0.5).sum(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

print("\nClassification Report:")
print(classification_report(all_labels, all_preds,
      target_names=["Grade 0","Grade 1","Grade 2","Grade 3","Grade 4"],
      digits=3))
print(f"Final QWK: {cohen_kappa_score(all_labels, all_preds, weights='quadratic'):.4f}")