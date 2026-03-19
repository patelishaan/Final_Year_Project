# ================================================================
# main_2.py  —  Diabetic Retinopathy Training  v4
# Dataset  : APTOS 2019 + Messidor-2 (merged)
# Model    : EfficientNet-B4 (Noisy Student / JFT-300M weights)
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
from sklearn.metrics import cohen_kappa_score, classification_report
import timm
from tqdm import tqdm

from albumentations import (
    Compose, Resize, Normalize,
    HorizontalFlip, VerticalFlip, Transpose, RandomRotate90,
    ShiftScaleRotate, RandomBrightnessContrast,
    HueSaturationValue, CLAHE, GaussNoise, Blur,
    GridDistortion, OpticalDistortion, CoarseDropout,
)
from albumentations.pytorch import ToTensorV2

# ================================================================
# CONFIG  —  only change paths
# ================================================================
MERGED_CSV      = r"D:\merged_train.csv"
APTOS_VAL_CSV   = r"D:\APTOS2019\valid.csv"
APTOS_TRAIN_DIR = r"D:\APTOS2019\train_images\train_images"
APTOS_VAL_DIR   = r"D:\APTOS2019\val_images\val_images"
MESSIDOR_DIR    = r"D:\messidor 2 images\messidor-2\messidor-2\preprocess"
SAVE_PATH       = "dr_model_v3_merged_best.pth"

NUM_CLASSES     = 5
IMAGE_SIZE      = 380
BATCH_SIZE      = 16
EPOCHS          = 40
LR              = 2e-4
MIN_LR          = 1e-6
WEIGHT_DECAY    = 1e-4
WARMUP_EPOCHS   = 3
LABEL_SMOOTH    = 0.1
PATIENCE        = 12
DROPOUT_HEAD    = 0.4
USE_AMP         = True
MIXUP_ALPHA     = 0.4
NUM_WORKERS     = 4     # Windows-safe inside if __name__ == '__main__'

# ================================================================
# TRANSFORMS  —  top level so worker processes can pickle them
# ================================================================
train_transform = Compose([
    Resize(IMAGE_SIZE, IMAGE_SIZE),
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
    CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.7),
    RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.6),
    HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20,
                       val_shift_limit=15, p=0.4),
    GaussNoise(var_limit=(10.0, 50.0), p=0.3),
    Blur(blur_limit=3, p=0.2),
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
# DATASET  —  top level so worker processes can pickle it
# ================================================================
class DRDataset(Dataset):
    def __init__(self, df, aptos_train_dir, aptos_val_dir,
                 messidor_dir, transform=None):
        self.df              = df.reset_index(drop=True)
        self.aptos_train_dir = aptos_train_dir
        self.aptos_val_dir   = aptos_val_dir
        self.messidor_dir    = messidor_dir
        self.transform       = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row    = self.df.iloc[idx]
        source = row["source"]
        if source == "aptos":
            folder = self.aptos_train_dir
        elif source == "aptos_val":
            folder = self.aptos_val_dir
        else:
            folder = self.messidor_dir

        img_path = os.path.join(folder, row["id_code"])
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            img = self.transform(image=img)["image"]
        label = torch.tensor(int(row["diagnosis"]), dtype=torch.long)
        return img, label


# ================================================================
# MODEL + LOSS  —  top level
# ================================================================
class OrdinalLoss(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, smoothing=LABEL_SMOOTH):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing   = smoothing

    def forward(self, logits, targets):
        batch_size      = logits.size(0)
        ordinal_targets = torch.zeros(
            batch_size, self.num_classes - 1, device=logits.device
        )
        for i in range(self.num_classes - 1):
            ordinal_targets[:, i] = (targets > i).float()
        ordinal_targets = (ordinal_targets * (1 - self.smoothing) +
                           self.smoothing * 0.5)
        return F.binary_cross_entropy_with_logits(
            logits, ordinal_targets, reduction="mean"
        )


class OrdinalModel(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=DROPOUT_HEAD):
        super().__init__()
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
            nn.Linear(512, num_classes - 1),
        )

    def forward(self, x):
        return self.head(self.backbone(x))


# ================================================================
# HELPER FUNCTIONS  —  top level so workers can pickle them
# ================================================================
def mixup_batch(imgs, labels, alpha=MIXUP_ALPHA):
    lam   = np.random.beta(alpha, alpha)
    idx   = torch.randperm(imgs.size(0), device=imgs.device)
    mixed = lam * imgs + (1 - lam) * imgs[idx]

    def to_ordinal(targets):
        ord_t = torch.zeros(targets.size(0), NUM_CLASSES - 1,
                            device=targets.device)
        for i in range(NUM_CLASSES - 1):
            ord_t[:, i] = (targets > i).float()
        return ord_t

    mixed_ord = lam * to_ordinal(labels) + (1 - lam) * to_ordinal(labels[idx])
    return mixed, mixed_ord


def warmup_lr(epoch):
    if epoch < WARMUP_EPOCHS:
        return LR * (epoch + 1) / WARMUP_EPOCHS
    return None


def run_epoch(model, loader, criterion, optimizer, scaler,
              device, train=True, epoch_num=0):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    phase = "Train" if train else "Val  "
    bar   = tqdm(loader, desc=f"  Epoch {epoch_num:>2} {phase}",
                 unit="batch", dynamic_ncols=True, leave=False)

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, labels in bar:
            imgs, labels = imgs.to(device), labels.to(device)

            with autocast(enabled=USE_AMP):
                if train:
                    mixed_imgs, mixed_ord = mixup_batch(imgs, labels)
                    logits = model(mixed_imgs)
                    loss   = F.binary_cross_entropy_with_logits(
                        logits, mixed_ord, reduction="mean"
                    )
                else:
                    logits = model(imgs)
                    loss   = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

            cum_probs = torch.sigmoid(logits.detach())
            preds     = cum_probs.gt(0.5).sum(dim=1)

            correct    += (preds == labels).sum().item()
            total      += labels.size(0)
            total_loss += loss.item() * labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            bar.set_postfix(loss=f"{total_loss/total:.4f}",
                            acc=f"{correct/total:.3f}")

    bar.close()
    return (total_loss / total, correct / total,
            cohen_kappa_score(all_labels, all_preds, weights="quadratic"))


# ================================================================
# MAIN  —  all execution code goes here
#          required on Windows for num_workers > 0
# ================================================================
if __name__ == "__main__":

    # ── Data ─────────────────────────────────────────────────────
    train_df = pd.read_csv(MERGED_CSV)

    val_df = pd.read_csv(APTOS_VAL_CSV)[["id_code", "diagnosis"]].copy()
    val_df["id_code"] = val_df["id_code"] + ".png"
    val_df["source"]  = "aptos_val"
    val_df = val_df.reset_index(drop=True)

    print(f"Train samples : {len(train_df)}")
    print(f"Val   samples : {len(val_df)}  (APTOS val split)")
    print(f"\nTrain class distribution:")
    print(train_df["diagnosis"].value_counts().sort_index())
    print(f"\nVal class distribution:")
    print(val_df["diagnosis"].value_counts().sort_index())

    # ── Datasets + DataLoaders ────────────────────────────────────
    train_dataset = DRDataset(train_df, APTOS_TRAIN_DIR,
                              APTOS_VAL_DIR, MESSIDOR_DIR, train_transform)
    val_dataset   = DRDataset(val_df,   APTOS_TRAIN_DIR,
                              APTOS_VAL_DIR, MESSIDOR_DIR, val_transform)

    class_counts   = train_df["diagnosis"].value_counts().sort_index().values
    sample_weights = [1.0 / (class_counts[lbl] ** 0.7)
                      for lbl in train_df["diagnosis"]]
    sampler = WeightedRandomSampler(
        weights=sample_weights, num_samples=len(sample_weights), replacement=True
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              sampler=sampler, num_workers=NUM_WORKERS,
                              pin_memory=True, persistent_workers=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE,
                              shuffle=False,  num_workers=NUM_WORKERS,
                              pin_memory=True, persistent_workers=True)

    # ── Model ─────────────────────────────────────────────────────
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    model     = OrdinalModel(NUM_CLASSES).to(device)
    criterion = OrdinalLoss(NUM_CLASSES)
    print("EfficientNet-B4 (Noisy Student) loaded with Ordinal head.")

    # ── Optimiser + Scheduler ─────────────────────────────────────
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

    # ── Training ──────────────────────────────────────────────────
    best_qwk, patience_counter = -1.0, 0

    print(f"\nStarting training — {EPOCHS} epochs | "
          f"batch {BATCH_SIZE} | image {IMAGE_SIZE}px | "
          f"workers {NUM_WORKERS}\n")

    epoch_bar = tqdm(range(EPOCHS), desc="Overall Progress",
                     unit="epoch", dynamic_ncols=True)

    for epoch in epoch_bar:
        warmup_target = warmup_lr(epoch)
        if warmup_target:
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_target

        tr_loss, tr_acc, tr_qwk = run_epoch(
            model, train_loader, criterion, optimizer,
            scaler, device, train=True, epoch_num=epoch+1
        )
        va_loss, va_acc, va_qwk = run_epoch(
            model, val_loader, criterion, optimizer,
            scaler, device, train=False, epoch_num=epoch+1
        )

        current_lr = optimizer.param_groups[0]["lr"]
        epoch_bar.set_postfix(
            TrQWK=f"{tr_qwk:.3f}", VaQWK=f"{va_qwk:.3f}",
            LR=f"{current_lr:.1e}"
        )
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
            tqdm.write(f"         ✔  New best QWK {best_qwk:.4f} "
                       f"— saved to {SAVE_PATH}")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                tqdm.write(f"\nEarly stopping at epoch {epoch+1}.")
                break

    print(f"\nTraining complete.  Best Val QWK = {best_qwk:.4f}")

    # ── Final classification report ───────────────────────────────
    model.load_state_dict(torch.load(SAVE_PATH, map_location=device))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs      = imgs.to(device)
            cum_probs = torch.sigmoid(model(imgs))
            preds     = cum_probs.gt(0.5).sum(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    print("\nClassification Report (Val = APTOS val split):")
    print(classification_report(
        all_labels, all_preds,
        target_names=["Grade 0","Grade 1","Grade 2","Grade 3","Grade 4"],
        digits=3
    ))
    print(f"Final QWK (APTOS val): "
          f"{cohen_kappa_score(all_labels, all_preds, weights='quadratic'):.4f}")