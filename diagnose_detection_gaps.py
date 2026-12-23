
from ultralytics import YOLO
from pathlib import Path
import cv2

MODEL_PATH = (
    r"C:\Users\jhonr\runs\detect\runs\ttmd_amd"
    r"\parking_4class_corrected_yolo26n-2\weights\best.pt"
)

VIDEO_PATH = r"test_videos\Crazy Traffic in Manila Philippines.mp4"

OUTPUT_DIR = Path("runs/detection_gap_diagnostic")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_VIDEO = OUTPUT_DIR / "raw_detections.mp4"

IMG_SIZE = 1280
CONFIDENCE = 0.10
IOU = 0.7

# Analyze the first 15 seconds.
START_SECONDS = 0
DURATION_SECONDS = 15

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError("Cannot open input video.")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 30

cap.set(cv2.CAP_PROP_POS_MSEC, START_SECONDS * 1000)

writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create output video.")

frame_limit = int(fps * DURATION_SECONDS)
frame_count = 0

print("Starting raw detection test...")

while frame_count < frame_limit:
    success, frame = cap.read()

    if not success:
        break

    results = model.predict(
        frame,
        imgsz=IMG_SIZE,
        conf=CONFIDENCE,
        iou=IOU,
        device=0,
        verbose=False
    )

    result = results[0]
    annotated = result.plot()

    writer.write(annotated)
    frame_count += 1

    if frame_count % 60 == 0:
        print(
            f"Processed {frame_count} frames | "
            f"Detections: {len(result.boxes)}"
        )

cap.release()
writer.release()
cv2.destroyAllWindows()

print("\n===== DIAGNOSTIC COMPLETE =====")
print("Frames processed:", frame_count)
print("Output:", OUTPUT_VIDEO)
