# ================================================================
# test.py  —  Verify CUDA, GPU, and all project imports
# Run with:  python test.py
# ================================================================

import sys

print("=" * 55)
print("  ENVIRONMENT & GPU VERIFICATION")
print("=" * 55)

# ── Python ───────────────────────────────────────────────────
print(f"\n[1] Python version     : {sys.version.split()[0]}")

# ── PyTorch + CUDA ───────────────────────────────────────────
import torch
print(f"\n[2] PyTorch version    : {torch.__version__}")
print(f"    CUDA available     : {torch.cuda.is_available()}")

if not torch.cuda.is_available():
    print("\n  !! CUDA NOT FOUND — possible causes:")
    print("     - Installed CPU-only PyTorch  (re-run pip command above)")
    print("     - NVIDIA driver not installed or outdated")
    print("     - Running inside a virtual env without GPU passthrough")
    sys.exit(1)

print(f"    CUDA version       : {torch.version.cuda}")
print(f"    cuDNN version      : {torch.backends.cudnn.version()}")
print(f"    GPU count          : {torch.cuda.device_count()}")

for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    vram  = props.total_memory / (1024 ** 3)
    print(f"\n    GPU [{i}]  Name       : {props.name}")
    print(f"             VRAM       : {vram:.1f} GB")
    print(f"             Compute    : {props.major}.{props.minor}")
    print(f"             SM count   : {props.multi_processor_count}")

# ── Actual tensor op on GPU ───────────────────────────────────
device = torch.device("cuda")
a = torch.randn(1000, 1000, device=device)
b = torch.randn(1000, 1000, device=device)
c = a @ b
print(f"\n    Matrix multiply on GPU : OK  (result shape {list(c.shape)})")

# ── AMP (mixed precision) ─────────────────────────────────────
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
with autocast():
    out = torch.nn.Linear(128, 64).cuda()(torch.randn(4, 128, device=device))
print(f"    Mixed Precision (AMP)  : OK  (output dtype: {out.dtype})")

# ── All project imports ───────────────────────────────────────
print("\n[3] Checking project dependencies...")

checks = [
    ("numpy",           "numpy",                         "np.__version__"),
    ("pandas",          "pandas",                        "pd.__version__"),
    ("cv2",             "cv2",                           "cv2.__version__"),
    ("sklearn",         "sklearn",                       "sklearn.__version__"),
    ("seaborn",         "seaborn",                       "sns.__version__"),
    ("matplotlib",      "matplotlib",                    "matplotlib.__version__"),
    ("timm",            "timm",                          "timm.__version__"),
    ("albumentations",  "albumentations",                "albumentations.__version__"),
]

all_ok = True
for name, module, version_expr in checks:
    try:
        import importlib
        mod = importlib.import_module(module)
        # handle aliases
        if module == "cv2":     ver = mod.__version__
        elif module == "timm":  ver = mod.__version__
        else:                   ver = mod.__version__
        print(f"    {name:<18} : OK   (v{ver})")
    except ImportError as e:
        print(f"    {name:<18} : MISSING  ->  pip install {name}")
        all_ok = False

# ── timm model load check ─────────────────────────────────────
print("\n[4] timm — loading EfficientNet-B4 architecture...")
try:
    import timm
    m = timm.create_model("tf_efficientnet_b4.ns_jft_in1k",
                          pretrained=False, num_classes=5)
    m = m.to(device)
    dummy = torch.randn(2, 3, 380, 380, device=device)
    with torch.no_grad():
        out = m(dummy)
    print(f"    EfficientNet-B4 forward pass : OK  (output shape {list(out.shape)})")
    del m, dummy, out
    torch.cuda.empty_cache()
except Exception as e:
    print(f"    EfficientNet-B4 check FAILED : {e}")
    all_ok = False

# ── VRAM headroom ─────────────────────────────────────────────
allocated = torch.cuda.memory_allocated(0) / (1024 ** 3)
reserved  = torch.cuda.memory_reserved(0)  / (1024 ** 3)
total     = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
free      = total - reserved
print(f"\n[5] VRAM usage after checks")
print(f"    Total  : {total:.1f} GB")
print(f"    In use : {reserved:.2f} GB")
print(f"    Free   : {free:.1f} GB")

if free < 6.0:
    print("    !! Less than 6 GB free — consider reducing BATCH_SIZE or IMAGE_SIZE")
else:
    print("    Sufficient VRAM for training at BATCH_SIZE=12, IMAGE_SIZE=380")

# ── Summary ───────────────────────────────────────────────────
print("\n" + "=" * 55)
if all_ok:
    print("  ALL CHECKS PASSED — ready to run main.py")
else:
    print("  SOME PACKAGES MISSING — install them and re-run")
print("=" * 55)