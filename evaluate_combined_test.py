
from ultralytics import YOLO
import torch

if not torch.cuda.is_available():
    raise RuntimeError("AMD GPU was not detected!")

print("GPU:", torch.cuda.get_device_name(0))

model = YOLO(
    r"C:\Users\jhonr\runs\detect\runs\ttmd_amd\ph_vehicle_combined\weights\best.pt"
)

results = model.val(
    data="Vehicle Datasets Combined - Fixed/data.yaml",
    split="test",
    imgsz=640,
    batch=4,
    device=0,
    workers=0,
    plots=True
)

print("\nTEST EVALUATION COMPLETED!")
