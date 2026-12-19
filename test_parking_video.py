
from ultralytics import YOLO
from pathlib import Path
import cv2
import torch

# Verify AMD GPU
if not torch.cuda.is_available():
    raise RuntimeError("AMD GPU not detected!")

print("GPU:", torch.cuda.get_device_name(0))

# Find test video
video_folder = Path("test_videos")
videos = list(video_folder.glob("*.mp4"))

if not videos:
    raise FileNotFoundError("No MP4 video found in test_videos!")

video = videos[0]
print("Video:", video.name)

# Load the NEW combined Philippine vehicle model
model_path = Path(
    r"C:\Users\jhonr\runs\detect\runs\ttmd_amd\ph_vehicle_combined\weights\best.pt"
)

if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

model = YOLO(str(model_path))

print("Model loaded:", model_path)

# Open video
cap = cv2.VideoCapture(str(video))

if not cap.isOpened():
    raise RuntimeError("Cannot open video!")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Prepare output
output_folder = Path("runs/video_tests")
output_folder.mkdir(parents=True, exist_ok=True)

output_path = output_folder / "parking_detection.mp4"

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(
    str(output_path),
    fourcc,
    fps,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Cannot create output video!")

# Run detection frame by frame
frame_count = 0

print("\nStarting frame-by-frame detection...")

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

# Release resources
cap.release()
writer.release()

print("\nDETECTION COMPLETED!")
print("Frames processed:", frame_count)
print("Output:", output_path.resolve())
