
from ultralytics import YOLO
from pathlib import Path
import torch

# ==========================================
# PATHS
# ==========================================

BASE = Path(__file__).resolve().parent

DATASET_YAML = (
    BASE
    / "Vehicle Datasets Parking 4-Class - Expanded DLSU-D"
    / "data.yaml"
)

if not DATASET_YAML.exists():
    raise FileNotFoundError(f"Dataset YAML not found: {DATASET_YAML}")

# ==========================================
# GPU CHECK
# ==========================================

if not torch.cuda.is_available():
    raise RuntimeError("AMD GPU not detected by PyTorch!")

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("Ultralytics training starting...")

# ==========================================
# MODEL
# ==========================================

model = YOLO("yolo26n.pt")

# ==========================================
# TRAINING
# ==========================================

results = model.train(
    data=str(DATASET_YAML),

    epochs=60,
    imgsz=640,
    batch=16,

    workers=0,
    patience=15,

    device=0,
    amp=False,

    project=str(BASE / "runs" / "ttmd_amd"),
    name="parking_4class_expanded_dlsud",

    plots=True,
    save=True,
    verbose=True,

    # Reduce unnecessary checkpoint storage
    save_period=-1,
)

print("\nTRAINING COMPLETED!")
print("Results saved in:")
print(results.save_dir)
