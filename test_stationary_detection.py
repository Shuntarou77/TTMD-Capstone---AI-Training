
from ultralytics import YOLO
import cv2
from pathlib import Path

MODEL_PATH = (
    r"C:\Users\jhonr\runs\detect\runs\ttmd_amd"
    r"\parking_4class_corrected_yolo26n-2\weights\best.pt"
)

VIDEO_PATH = r"test_videos\Crazy Traffic in Manila Philippines.mp4"

OUTPUT_DIR = Path("runs/stationary_detection_test")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError("Cannot open input video.")

# Test frames at these intervals
FRAME_INTERVAL = 30

frame_number = 0
saved_count = 0

while True:
    success, frame = cap.read()

    if not success:
        break

    if frame_number % FRAME_INTERVAL == 0:
        results = model.predict(
            frame,
            imgsz=1280,
            conf=0.10,
            iou=0.7,
            verbose=False
        )

        annotated = results[0].plot()

        output_path = OUTPUT_DIR / f"frame_{frame_number:06d}.jpg"

        cv2.imwrite(str(output_path), annotated)

        saved_count += 1

        print(
            f"Frame {frame_number}: "
            f"{len(results[0].boxes)} detections"
        )

    frame_number += 1

cap.release()

print("\n===== TEST COMPLETE =====")
print("Frames analyzed:", saved_count)
print("Results saved to:", OUTPUT_DIR)
