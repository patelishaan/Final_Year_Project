# ================================================================
# gradcam.py  —  Grad-CAM Visualisation for DR Model  v2
# ================================================================
# Shows WHERE in the retina the model is looking when it predicts
# a given DR grade — useful for final year project presentation.
# ================================================================

import os
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import timm

from albumentations import Compose, Resize, Normalize, CLAHE
from albumentations.pytorch import ToTensorV2

from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, EigenCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

# ================================================================
# 1.  CONFIG
# ================================================================
DATA_DIR      = r"D:\messidor 2 images\messidor-2\messidor-2\preprocess"
CSV_FILE      = r"D:\messidor 2 images\messidor_data.csv"
MODEL_WEIGHTS = "dr_model_v2_best.pth"

NUM_CLASSES   = 5
IMAGE_SIZE    = 380
DROPOUT_HEAD  = 0.4

# Which class and which sample to visualise
TARGET_CLASS  = 4       # 0 = None, 1 = Mild, 2 = Moderate, 3 = Severe, 4 = Proliferative
IMAGE_INDEX   = 0       # index within that class

# CAM method: "gradcam", "gradcam++" or "eigencam"
CAM_METHOD    = "gradcam++"

CLASS_NAMES   = ["Grade 0 — None",
                 "Grade 1 — Mild",
                 "Grade 2 — Moderate",
                 "Grade 3 — Severe",
                 "Grade 4 — Proliferative DR"]

# ================================================================
# 2.  MODEL  (must match training)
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
# 3.  LOAD SAMPLE IMAGE
# ================================================================
df        = pd.read_csv(CSV_FILE)
class_df  = df[df["diagnosis"] == TARGET_CLASS].reset_index(drop=True)

if len(class_df) == 0:
    raise ValueError(f"No images found for class {TARGET_CLASS}")

sample_row = class_df.iloc[IMAGE_INDEX]
img_path   = os.path.join(DATA_DIR, sample_row["id_code"])
print(f"Image: {img_path}")

# ================================================================
# 4.  PREPROCESS
# ================================================================
transform = Compose([
    Resize(IMAGE_SIZE, IMAGE_SIZE),
    CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0),
    Normalize(),
    ToTensorV2(),
])

img_bgr     = cv2.imread(img_path)
img_rgb     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
img_resized = cv2.resize(img_rgb, (IMAGE_SIZE, IMAGE_SIZE))

# For overlay we need float [0,1] after CLAHE but before normalisation
img_clahe   = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))
img_lab     = cv2.cvtColor(img_resized, cv2.COLOR_RGB2LAB)
img_lab[:,:,0] = img_clahe.apply(img_lab[:,:,0])
img_clahe_rgb  = cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB)
img_float      = img_clahe_rgb.astype(np.float32) / 255.0

input_tensor = transform(image=img_resized)["image"].unsqueeze(0).to(device)

# ================================================================
# 5.  PREDICTION
# ================================================================
with torch.no_grad():
    logits = model(input_tensor)
    probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()
    pred   = probs.argmax()

print(f"\nTrue label  : {CLASS_NAMES[TARGET_CLASS]}")
print(f"Predicted   : {CLASS_NAMES[pred]}")
print("Probabilities:")
for i, p in enumerate(probs):
    print(f"  {CLASS_NAMES[i]:<30} {p:.3f}")

# ================================================================
# 6.  GRAD-CAM
#     Target the last convolutional block of EfficientNet
# ================================================================
target_layer = [model.backbone.blocks[-1]]   # last feature block

cam_classes = {
    "gradcam":   GradCAM,
    "gradcam++": GradCAMPlusPlus,
    "eigencam":  EigenCAM,
}
CAMClass = cam_classes.get(CAM_METHOD.lower(), GradCAMPlusPlus)
cam      = CAMClass(model=model, target_layers=target_layer)

# Show CAM for predicted class AND true class (side by side if different)
targets_pred = [ClassifierOutputTarget(int(pred))]
targets_true = [ClassifierOutputTarget(TARGET_CLASS)]

cam_pred = cam(input_tensor=input_tensor, targets=targets_pred)[0]
cam_true = cam(input_tensor=input_tensor, targets=targets_true)[0]

vis_pred = show_cam_on_image(img_float, cam_pred, use_rgb=True)
vis_true = show_cam_on_image(img_float, cam_true, use_rgb=True)

# ================================================================
# 7.  PLOT
# ================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(img_float)
axes[0].set_title(f"Original Image\nTrue: {CLASS_NAMES[TARGET_CLASS]}", fontsize=11)
axes[0].axis("off")

axes[1].imshow(vis_pred)
axes[1].set_title(f"{CAM_METHOD.upper()} → Predicted Class\n"
                  f"{CLASS_NAMES[pred]}  (p={probs[pred]:.2f})", fontsize=11)
axes[1].axis("off")

axes[2].imshow(vis_true)
axes[2].set_title(f"{CAM_METHOD.upper()} → True Class\n"
                  f"{CLASS_NAMES[TARGET_CLASS]}  (p={probs[TARGET_CLASS]:.2f})", fontsize=11)
axes[2].axis("off")

plt.suptitle(f"Grad-CAM Visualisation  |  DR Grade Prediction", fontsize=13, y=1.01)
plt.tight_layout()

save_name = f"gradcam_class{TARGET_CLASS}_idx{IMAGE_INDEX}.png"
plt.savefig(save_name, dpi=150, bbox_inches="tight")
plt.show()
print(f"\nSaved: {save_name}")