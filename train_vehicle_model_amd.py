
from ultralytics import YOLO
from pathlib import Path
import torch

# Verify AMD GPU
if not torch.cuda.is_available():
    raise RuntimeError("AMD GPU was not detected!")

print("GPU:", torch.cuda.get_device_name(0))

# Checkpoint
checkpoint = Path(
    r"C:\Users\jhonr\runs\detect\runs\ttmd_amd\ph_vehicle_combined\weights\last.pt"
)

if not checkpoint.exists():
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

# Load saved training checkpoint
model = YOLO(str(checkpoint))

print("\nResuming previous training...")

model.train(resume=True)

print("\nTRAINING COMPLETED!")
