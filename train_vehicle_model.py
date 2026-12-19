
from ultralytics import YOLO
from pathlib import Path

# Dataset configuration
dataset = Path("Vehicle Detection PH.split/data.yaml")

# Check that the dataset exists
if not dataset.exists():
    raise FileNotFoundError("Dataset data.yaml was not found!")

# Load pretrained YOLO26 Nano
model = YOLO("yolo26n.pt")

print("Starting Philippine vehicle model training...")

# Train the model
results = model.train(
    data=str(dataset.resolve()),
    epochs=50,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=2,
    patience=10,
    project="runs/ttmd",
    name="ph_vehicle_yolo26n",
    plots=True
)

print("\nTRAINING COMPLETED!")
print("Your model is saved inside:")
print("runs/ttmd/ph_vehicle_yolo26n/weights/")
