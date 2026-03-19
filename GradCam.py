# ================================================================
# GradCam.py  —  Grad-CAM Visualisation for DR OrdinalModel
# ================================================================
# Shows WHERE in the retina the model looks when predicting a grade.
# Generates a grid of heatmaps — one sample per DR grade (0-4).
# ================================================================

import os
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import timm
from tqdm import tqdm

from albumentations import Compose, Resize, Normalize, CLAHE
from albumentations.pytorch import ToTensorV2

from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import RawScoresOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

# ================================================================
# CONFIG
# ================================================================
MODEL_WEIGHTS   = "dr_model_v3_merged_best.pth"
APTOS_TEST_CSV  = r"D:\APTOS2019\test.csv"
APTOS_TEST_DIR  = r"D:\APTOS2019\test_images\test_images"

NUM_CLASSES     = 5
IMAGE_SIZE      = 380
DROPOUT_HEAD    = 0.4

# How many samples to show per grade (set to 1 for a clean 5-image grid)
SAMPLES_PER_GRADE = 1

CLASS_NAMES = [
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
            nn.Linear(512, num_classes - 1),
        )

    def forward(self, x):
        return self.head(self.backbone(x))


# ================================================================
# HELPER — predict grade from ordinal logits
# ================================================================
def predict_grade(model, tensor, device):
    model.eval()
    with torch.no_grad():
        logits    = model(tensor.to(device))
        cum_probs = torch.sigmoid(logits)
        pred      = int(cum_probs.gt(0.5).sum(dim=1).item())
        # Full class prob distribution for display
        probs = np.zeros(NUM_CLASSES)
        cp    = cum_probs[0].cpu().numpy()
        probs[0] = 1 - cp[0]
        for k in range(1, NUM_CLASSES - 1):
            probs[k] = cp[k-1] - cp[k]
        probs[NUM_CLASSES - 1] = cp[NUM_CLASSES - 2]
        probs = np.clip(probs, 0, 1)
        probs /= probs.sum()
    return pred, probs


# ================================================================
# TRANSFORM
# ================================================================
transform = Compose([
    Resize(IMAGE_SIZE, IMAGE_SIZE),
    CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0),
    Normalize(),
    ToTensorV2(),
])


# ================================================================
# MAIN
# ================================================================
if __name__ == "__main__":

    # ── Load model ────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = OrdinalModel(NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=device))
    model.eval()
    print(f"Weights loaded: {MODEL_WEIGHTS}")

    # ── Target layer — last conv block of EfficientNet-B4 ─────────
    target_layer = [model.backbone.blocks[-1]]

    # ── Load test CSV ─────────────────────────────────────────────
    df = pd.read_csv(APTOS_TEST_CSV)

    # ── Pick one sample per grade ─────────────────────────────────
    samples = []
    for grade in range(NUM_CLASSES):
        grade_df = df[df["diagnosis"] == grade].reset_index(drop=True)
        if len(grade_df) == 0:
            print(f"Warning: no test samples found for Grade {grade}")
            continue
        for i in range(min(SAMPLES_PER_GRADE, len(grade_df))):
            samples.append((grade, grade_df.iloc[i]["id_code"]))

    print(f"\nGenerating Grad-CAM for {len(samples)} images...\n")

    # ── Grad-CAM loop ─────────────────────────────────────────────
    # We use GradCAM++ which gives sharper, more precise heatmaps
    # than standard GradCAM — better for small lesions like microaneurysms
    cam = GradCAMPlusPlus(model=model, target_layers=target_layer)

    fig, axes = plt.subplots(
        len(samples), 3,
        figsize=(15, 5 * len(samples))
    )
    # Handle case of single sample
    if len(samples) == 1:
        axes = [axes]

    for row_idx, (true_grade, id_code) in enumerate(tqdm(samples, desc="Grad-CAM")):
        img_path = os.path.join(APTOS_TEST_DIR, id_code + ".png")

        # Load and preprocess
        img_bgr     = cv2.imread(img_path)
        img_rgb     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (IMAGE_SIZE, IMAGE_SIZE))

        # Apply CLAHE for overlay (float [0,1])
        img_lab = cv2.cvtColor(img_resized, cv2.COLOR_RGB2LAB)
        clahe   = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        img_lab[:, :, 0] = clahe.apply(img_lab[:, :, 0])
        img_clahe = cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB)
        img_float = img_clahe.astype(np.float32) / 255.0

        # Model input tensor
        input_tensor = transform(image=img_resized)["image"].unsqueeze(0)

        # Predict
        pred_grade, probs = predict_grade(model, input_tensor, device)

        # Grad-CAM++ for the PREDICTED grade threshold
        # We target the threshold logit corresponding to pred_grade - 1
        # (the last threshold the model crossed to reach that grade)
        target_idx = max(0, pred_grade - 1)

        class RawThresholdTarget:
            """Target the specific threshold logit for the predicted grade."""
            def __init__(self, idx):
                self.idx = idx
            def __call__(self, output):
                if output.dim() == 1:
                    return output[self.idx]
                return output[:, self.idx]

        targets       = [RawThresholdTarget(target_idx)]
        grayscale_cam = cam(
            input_tensor=input_tensor.to(device),
            targets=targets
        )[0]

        # Overlay heatmap
        visualization = show_cam_on_image(img_float, grayscale_cam, use_rgb=True)

        # ── Plot row ──────────────────────────────────────────────
        ax_orig, ax_cam, ax_bar = axes[row_idx]

        # Original image
        ax_orig.imshow(img_float)
        ax_orig.set_title(f"True: {CLASS_NAMES[true_grade]}", fontsize=10)
        ax_orig.axis("off")

        # Grad-CAM overlay
        correct = "correct" if pred_grade == true_grade else "incorrect"
        ax_cam.imshow(visualization)
        ax_cam.set_title(
            f"Grad-CAM++   Predicted: {CLASS_NAMES[pred_grade]}  {correct}",
            fontsize=10
        )
        ax_cam.axis("off")

        # Probability bar chart
        y_pos = range(NUM_CLASSES)

        # Draw all bars in grey first
        ax_bar.barh(y_pos, probs, color="#95a5a6", height=0.5)

        # Overlay true grade in green (outline style)
        ax_bar.barh(true_grade, probs[true_grade],
                    color="none", edgecolor="#2ecc71",
                    linewidth=3, height=0.5, label="True grade")

        # Overlay predicted grade filled in blue
        ax_bar.barh(pred_grade, probs[pred_grade],
                    color="#3498db", alpha=0.7, height=0.5,
                    label="Predicted grade")

        ax_bar.set_yticks(list(y_pos))
        ax_bar.set_yticklabels([f"G{i}" for i in range(NUM_CLASSES)])
        ax_bar.set_xlim(0, 1)
        ax_bar.set_xlabel("Probability")
        ax_bar.set_title("Grade Probabilities", fontsize=10)

        # Value labels
        for i, prob in enumerate(probs):
            ax_bar.text(
                min(prob + 0.02, 0.95), i,
                f"{prob:.2f}", va="center", fontsize=9
            )
        ax_bar.legend(loc="lower right", fontsize=8)

    plt.suptitle(
        "Grad-CAM++ Visualisation — DR Grade Predictions\n"
        "Red/warm = regions model focused on | Blue/cold = ignored regions",
        fontsize=13, y=1.01
    )
    plt.tight_layout()

    save_path = "gradcam_results.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"\nSaved: {save_path}")

    # ================================================================
    # BONUS — Single large heatmap for a specific image
    # Set SINGLE_IMAGE_ID to any id_code from the test CSV to zoom in
    # ================================================================
    SINGLE_IMAGE_ID = None   # e.g. "1ae8c165fd53"  or leave None to skip

    if SINGLE_IMAGE_ID:
        img_path    = os.path.join(APTOS_TEST_DIR, SINGLE_IMAGE_ID + ".png")
        img_bgr     = cv2.imread(img_path)
        img_rgb     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (IMAGE_SIZE, IMAGE_SIZE))
        img_lab     = cv2.cvtColor(img_resized, cv2.COLOR_RGB2LAB)
        clahe       = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        img_lab[:, :, 0] = clahe.apply(img_lab[:, :, 0])
        img_clahe   = cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB)
        img_float   = img_clahe.astype(np.float32) / 255.0

        input_tensor  = transform(image=img_resized)["image"].unsqueeze(0)
        pred_grade, probs = predict_grade(model, input_tensor, device)

        class RawThresholdTarget:
            def __init__(self, idx):
                self.idx = idx
            def __call__(self, output):
                if output.dim() == 1:
                    return output[self.idx]
                return output[:, self.idx]

        targets       = [RawThresholdTarget(max(0, pred_grade - 1))]
        grayscale_cam = cam(
            input_tensor=input_tensor.to(device), targets=targets
        )[0]
        visualization = show_cam_on_image(img_float, grayscale_cam, use_rgb=True)

        fig2, axes2 = plt.subplots(1, 2, figsize=(14, 7))
        axes2[0].imshow(img_float)
        axes2[0].set_title("Original Image", fontsize=12)
        axes2[0].axis("off")
        axes2[1].imshow(visualization)
        axes2[1].set_title(
            f"Grad-CAM++  |  Predicted: {CLASS_NAMES[pred_grade]}  "
            f"(conf={probs[pred_grade]:.2f})", fontsize=12
        )
        axes2[1].axis("off")
        plt.tight_layout()
        plt.savefig(f"gradcam_single_{SINGLE_IMAGE_ID}.png",
                    dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Single image saved: gradcam_single_{SINGLE_IMAGE_ID}.png")