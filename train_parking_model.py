
from ultralytics import YOLO
from pathlib import Path
import torch

# Check AMD GPU
if not torch.cuda.is_available():
    raise RuntimeError("AMD GPU not detected!")

print("GPU:", torch.cuda.get_device_name(0))

# New four-class dataset
dataset_yaml = Path(
    "Vehicle Datasets Parking 4-Class/data.yaml"
).resolve()

if not dataset_yaml.exists():
    raise FileNotFoundError(
        f"Dataset YAML not found: {dataset_yaml}"
    )

print("Dataset:", dataset_yaml)

# Start with pretrained YOLO26n
model = YOLO("yolo26n.pt")

print("\nStarting four-class parking vehicle training...")

results = model.train(
    data=str(dataset_yaml),

    # Training configuration
    epochs=50,
    imgsz=640,
    batch=8,
    workers=0,
    patience=10,

    # AMD GPU
    device=0,
    amp=False,

    # Save results separately from previous models
    project="runs/ttmd_amd",
    name="parking_4class_yolo26n",

    # Output settings
    plots=True,
    save=True,
    verbose=True
)

print("\n===================================")
print("FOUR-CLASS TRAINING COMPLETED!")
print("===================================")

print("Best model:")
print(
    Path(
        "runs/ttmd_amd/parking_4class_yolo26n/weights/best.pt"
    ).resolve()
)

print("\nTraining results:")
print(results)
