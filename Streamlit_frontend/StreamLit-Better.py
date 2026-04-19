import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
import timm
from albumentations import Compose, Resize, Normalize, CLAHE
from albumentations.pytorch import ToTensorV2

# =========================
# CONFIG
# =========================
MODEL_PATH = "dr_model_v3_merged_best.pth"
IMAGE_SIZE = 380
NUM_CLASSES = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# MODEL (same as training)
# =========================
class OrdinalModel(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=0.4):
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

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    model = OrdinalModel().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model

model = load_model()

# =========================
# EXACT TRANSFORM (MATCHES TRAINING)
# =========================
transform = Compose([
    Resize(IMAGE_SIZE, IMAGE_SIZE),
    CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0),  # CRITICAL FIX
    Normalize(),
    ToTensorV2(),
])

# =========================
# PREDICTION FUNCTION
# =========================
def predict(image):
    # PIL → numpy (already RGB, no cv2 conversion needed)
    img = np.array(image)

    # Apply EXACT transform
    augmented = transform(image=img)
    tensor = augmented["image"].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.sigmoid(logits)
        pred_class = int((probs > 0.5).sum().item())

    return pred_class, probs.cpu().numpy()[0]

# =========================
# STREAMLIT UI
# =========================
st.set_page_config(page_title="DR Detection", layout="centered")

st.title("Diabetic Retinopathy Detection")
st.write("Upload a retinal fundus image to check for DR severity.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("Analyze"):
        with st.spinner("Analyzing..."):
            pred, raw_probs = predict(image)

        st.subheader("Prediction Result")

        if pred == 0:
            st.success("No Diabetic Retinopathy detected")
        else:
            st.warning(f"Diabetic Retinopathy detected — Grade {pred}")

        st.write("---")
        st.write("Model Confidence (Cumulative Probabilities):")

        for i, p in enumerate(raw_probs):
            st.write(f"P(y > {i}) = {p:.4f}")

# =========================
# FOOTER
# =========================
st.write("---")
st.caption("Model: EfficientNet-B4 (Ordinal Regression)")