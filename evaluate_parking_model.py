
from ultralytics import YOLO
from pathlib import Path
import torch

# Check AMD GPU
if not torch.cuda.is_available():
    raise RuntimeError("AMD GPU not detected!")

print("GPU:", torch.cuda.get_device_name(0))

# Dataset
dataset_yaml = Path(
    "Vehicle Datasets Parking 4-Class/data.yaml"
).resolve()

# Newly trained model
model_path = Path(
    "runs/ttmd_amd/parking_4class_yolo26n/weights/best.pt"
)

if not dataset_yaml.exists():
    raise FileNotFoundError(f"Dataset not found: {dataset_yaml}")

if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

# Load model
model = YOLO(str(model_path))

print("\nLoaded model:", model_path)
print("\nEvaluating on the TEST dataset...")

# Evaluate using the untouched test split
results = model.val(
    data=str(dataset_yaml),
    split="test",
    imgsz=640,
    batch=8,
    device=0,
    workers=0,
    plots=True,
    project="runs/ttmd_amd",
    name="parking_4class_test_evaluation"
)

# Display overall metrics
print("\n====================================")
print("FOUR-CLASS TEST RESULTS")
print("====================================")

print(f"Precision: {results.box.mp:.4f}")
print(f"Recall:    {results.box.mr:.4f}")
print(f"mAP50:     {results.box.map50:.4f}")
print(f"mAP50-95:  {results.box.map:.4f}")

# Display per-class mAP50
print("\nPER-CLASS mAP50")

for class_id, class_name in results.names.items():
    print(
        f"{class_name}: "
        f"{results.box.maps[class_id]:.4f}"
    )

print("\nEvaluation completed!")
