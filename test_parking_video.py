
from ultralytics import YOLO
from pathlib import Path
import cv2
import torch

# Verify AMD GPU
if not torch.cuda.is_available():
    raise RuntimeError("AMD GPU not detected!")

print("GPU:", torch.cuda.get_device_name(0))

# Exact video to test
video = Path("test_videos") / "Crazy Traffic in Manila Philippines.mp4"

if not video.exists():
    raise FileNotFoundError(f"Video not found: {video.resolve()}")

print("Video:", video.name)

# Load four-class parking model
model_path = Path(
    r"C:\Users\jhonr\runs\detect\runs\ttmd_amd\parking_4class_yolo26n\weights\best.pt"
)

if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

model = YOLO(str(model_path))

print("Model loaded:", model_path)
print("Classes:", model.names)

# Open video
cap = cv2.VideoCapture(str(video))

if not cap.isOpened():
    raise RuntimeError("Cannot open video!")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 30

print("Resolution:", width, "x", height)
print("FPS:", fps)

# Prepare output
output_folder = Path("runs/video_tests")
output_folder.mkdir(parents=True, exist_ok=True)

output_path = output_folder / "crazy_traffic_4class.mp4"

writer = cv2.VideoWriter(
    str(output_path),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Cannot create output video!")

# Detection
frame_count = 0

print("\nStarting detection...")

while True:
    success, frame = cap.read()

    if not success:
        break

    results = model.predict(
        source=frame,
        imgsz=640,
        conf=0.25,
        device=0,
        verbose=False
    )

    annotated_frame = results[0].plot()
    writer.write(annotated_frame)

    frame_count += 1

    if frame_count % 100 == 0:
        print("Processed frames:", frame_count)

cap.release()
writer.release()

print("\n================================")
print("VIDEO TEST COMPLETED!")
print("================================")
print("Video:", video.name)
print("Frames processed:", frame_count)
print("Output:", output_path.resolve())
