# ================================================================
# count_params.py  —  Count model parameters for research paper
# ================================================================

import timm
import torch
import torch.nn as nn

NUM_CLASSES  = 5
DROPOUT_HEAD = 0.4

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


model = OrdinalModel()

backbone_params   = sum(p.numel() for p in model.backbone.parameters())
head_params       = sum(p.numel() for p in model.head.parameters())
total_params      = sum(p.numel() for p in model.parameters())
trainable_params  = sum(p.numel() for p in model.parameters() if p.requires_grad)

print("=" * 45)
print(f"  EfficientNet-B4 backbone : {backbone_params:>12,}")
print(f"  Custom head              : {head_params:>12,}")
print(f"  Total parameters         : {total_params:>12,}")
print(f"  Trainable parameters     : {trainable_params:>12,}")
print("=" * 45)