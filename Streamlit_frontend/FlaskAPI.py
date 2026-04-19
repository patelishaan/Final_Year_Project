from flask import Flask, request, jsonify
import torch
import torch.nn as nn
import timm
import cv2
import numpy as np
from albumentations import Compose, Resize, Normalize, CLAHE
from albumentations.pytorch import ToTensorV2
from flask_cors import CORS

app = Flask(__name__)
CORS(app)
# ================= MODEL =================
class OrdinalModel(nn.Module):
    def __init__(self, num_classes=5, dropout=0.4):
        super().__init__()
        self.backbone = timm.create_model(
            "tf_efficientnet_b4.ns_jft_in1k",
            pretrained=False,
            num_classes=0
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


device = torch.device("cpu")

model = OrdinalModel()
model.load_state_dict(torch.load("dr_model_v3_merged_best.pth", map_location=device))
model.eval()


# ================= EXACT TRANSFORM =================
val_transform = Compose([
    Resize(380, 380),
    CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0),
    Normalize(),
    ToTensorV2(),
])


# ================= ROUTE =================
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({"error": "Invalid image"}), 400

    # BGR → RGB (CRITICAL)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Apply EXACT SAME preprocessing
    transformed = val_transform(image=img)
    img_tensor = transformed["image"].unsqueeze(0)  # add batch dim

    with torch.no_grad():
        logits = model(img_tensor)

        # EXACT same inference logic
        probs = torch.sigmoid(logits)
        pred = (probs > 0.5).sum(dim=1).item()

    return jsonify({
        "prediction": int(pred),
        "raw_logits": logits.squeeze().tolist(),
        "sigmoid_probs": probs.squeeze().tolist()
    })


if __name__ == "__main__":
    app.run(debug=True)