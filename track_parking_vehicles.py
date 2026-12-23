
from ultralytics import YOLO
from pathlib import Path
from collections import defaultdict, deque
import cv2
import torch

# MODEL
MODEL_PATH = (
    r"C:\Users\jhonr\runs\detect\runs\ttmd_amd"
    r"\parking_4class_corrected_yolo26n-2\weights\best.pt"
)

# INPUT VIDEO
VIDEO_PATH = r"test_videos\Crazy Traffic in Manila Philippines.mp4"

# OUTPUT
OUTPUT_DIR = Path("runs/video_tracking/parking_4class_1280_lownewtrack")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_VIDEO = OUTPUT_DIR / "parking_stabilized.mp4"

# SETTINGS
IMG_SIZE = 1280
CONFIDENCE = 0.10
IOU = 0.7
HISTORY_SIZE = 15

# GPU
device = 0 if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# LOAD MODEL
model = YOLO(MODEL_PATH)
print("Loaded model:", MODEL_PATH)

# VIDEO
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(f"Could not open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 30.0

writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create output video.")

# CLASS HISTORY PER TRACK ID
class_history = defaultdict(
    lambda: deque(maxlen=HISTORY_SIZE)
)

frame_count = 0
unique_ids = set()

print("\nStarting classification-stabilized tracking...\n")

while True:
    success, frame = cap.read()

    if not success:
        break

    results = model.track(
        frame,
        persist=True,
        tracker="ttmd_bytetrack.yaml",
        imgsz=IMG_SIZE,
        conf=CONFIDENCE,
        iou=IOU,
        device=device,
        verbose=False
    )

    result = results[0]

    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()

        if result.boxes.id is not None:
            track_ids = result.boxes.id.cpu().numpy().astype(int)
        else:
            track_ids = [-1] * len(boxes)

        for box, cls, conf, track_id in zip(
            boxes, classes, confidences, track_ids
        ):
            x1, y1, x2, y2 = map(int, box)

            if track_id >= 0:
                unique_ids.add(track_id)

                # Save this detection in the vehicle's history
                class_history[track_id].append((cls, float(conf)))

                # Accumulate confidence for each class
                scores = defaultdict(float)

                for old_cls, old_conf in class_history[track_id]:
                    scores[old_cls] += old_conf

                stable_class = max(scores, key=scores.get)
            else:
                stable_class = cls

            class_name = model.names[int(stable_class)]

            if track_id >= 0:
                label = f"ID {track_id} | {class_name}"
            else:
                label = f"{class_name} | Untracked"

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Draw label
            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

    writer.write(frame)
    frame_count += 1

    if frame_count % 300 == 0:
        print(
            f"Processed {frame_count} frames | "
            f"Tracked IDs: {len(unique_ids)}"
        )

cap.release()
writer.release()
cv2.destroyAllWindows()

print("\n===== TRACKING COMPLETE =====")
print("Processed frames:", frame_count)
print("Unique track IDs:", len(unique_ids))
print("Output video:", OUTPUT_VIDEO)
