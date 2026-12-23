
from ultralytics import YOLO
from pathlib import Path
from collections import defaultdict, deque
import cv2
import torch
import math
import json
import numpy as np

MODEL_PATH = (
    r"C:\Users\jhonr\runs\detect\runs\ttmd_amd"
    r"\parking_4class_corrected_yolo26n-2\weights\best.pt"
)

VIDEO_PATH = (
    r"test_videos\BLK-HDPTZ12 Security Camera Parkng Lot Surveillance Video.mp4"
)

CONFIG_PATH = Path("config/parking_zones.json")

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

camera = config["cameras"][0]
zone = camera["zones"][0]

PARKING_POLYGON = zone["polygon"]
ZONE_NAME = zone["zone_name"]
ZONE_TYPE = zone["zone_type"]

if len(PARKING_POLYGON) < 3:
    raise ValueError("Parking zone must have at least 3 points.")

polygon_points = np.array(
    [tuple(map(int, point)) for point in PARKING_POLYGON],
    dtype="int32"
)

OUTPUT_DIR = Path("runs/video_tracking/blk_parking_zone")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_VIDEO = OUTPUT_DIR / "parking_zone_stationary_detection.mp4"

IMG_SIZE = 1280
CONFIDENCE = 0.10
IOU = 0.7
HISTORY_SIZE = 15

STATIONARY_WINDOW_SECONDS = 2.0
STATIONARY_MOVEMENT_THRESHOLD = 15.0

MOVEMENT_CHECK_FRAMES = 5
MOVEMENT_DISTANCE_THRESHOLD = 25.0
MOVEMENT_REQUIRED_VOTES = 5

MAX_DURATION_SECONDS = 170
MAX_REASSOCIATION_GAP_SECONDS = 3.0
MIN_REASSOCIATION_IOU = 0.20
MIN_REASSOCIATION_SCORE_GAP = 0.12

device = 0 if torch.cuda.is_available() else "cpu"

print("Using device:", device)

model = YOLO(MODEL_PATH)

print("Loaded model:", MODEL_PATH)
print("Loaded parking zone:", ZONE_NAME)

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(
        f"Could not open video: {VIDEO_PATH}"
    )

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    fps = 30.0

window_frames = max(
    2,
    int(fps * STATIONARY_WINDOW_SECONDS)
)

max_frames = int(fps * MAX_DURATION_SECONDS)
max_reassociation_gap = int(fps * MAX_REASSOCIATION_GAP_SECONDS)

print("Video resolution:", width, "x", height)
print("Video FPS:", fps)
print("Stationary window:", window_frames, "frames")
print("Processing limit:", MAX_DURATION_SECONDS, "seconds")
print("Maximum frames:", max_frames)
print("ID recovery window:", max_reassociation_gap, "frames")

writer = cv2.VideoWriter(
    str(OUTPUT_VIDEO),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Could not create output video.")

class_history = defaultdict(
    lambda: deque(maxlen=HISTORY_SIZE)
)

position_history = defaultdict(
    lambda: deque(maxlen=window_frames)
)

stationary_start = {}
vehicle_state = {}
movement_votes = defaultdict(int)

raw_to_canonical = {}
track_records = {}

frame_count = 0
unique_ids = set()
reassociated_count = 0


def is_inside_zone(point, polygon):
    x, y = point
    inside = False
    j = len(polygon) - 1

    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        intersects = (
            (yi > y) != (yj > y)
            and x < (xj - xi) * (y - yi) / (yj - yi) + xi
        )

        if intersects:
            inside = not inside

        j = i

    return inside


def calculate_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection_width = max(0, ix2 - ix1)
    intersection_height = max(0, iy2 - iy1)
    intersection = intersection_width * intersection_height

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def classes_compatible(old_class, new_class):
    old_name = str(model.names[int(old_class)]).lower()
    new_name = str(model.names[int(new_class)]).lower()

    if old_name == new_name:
        return True

    return {old_name, new_name} == {"car", "van"}


def calculate_reassociation_score(old_box, new_box):
    old_x1, old_y1, old_x2, old_y2 = old_box
    new_x1, new_y1, new_x2, new_y2 = new_box

    old_width = max(1.0, old_x2 - old_x1)
    old_height = max(1.0, old_y2 - old_y1)
    new_width = max(1.0, new_x2 - new_x1)
    new_height = max(1.0, new_y2 - new_y1)

    width_ratio = new_width / old_width
    height_ratio = new_height / old_height

    if not 0.60 <= width_ratio <= 1.67:
        return None

    if not 0.60 <= height_ratio <= 1.67:
        return None

    old_center = (
        (old_x1 + old_x2) / 2,
        (old_y1 + old_y2) / 2
    )

    new_center = (
        (new_x1 + new_x2) / 2,
        (new_y1 + new_y2) / 2
    )

    distance = math.hypot(
        old_center[0] - new_center[0],
        old_center[1] - new_center[1]
    )

    diagonal = math.hypot(old_width, old_height)
    max_distance = max(28.0, diagonal * 0.30)

    if distance > max_distance:
        return None

    overlap = calculate_iou(old_box, new_box)

    if overlap < MIN_REASSOCIATION_IOU and distance > max(18.0, diagonal * 0.16):
        return None

    distance_score = max(0.0, 1.0 - distance / max_distance)

    return overlap * 0.70 + distance_score * 0.30


def find_lost_track(new_box, new_class, current_frame, active_ids):
    candidates = []

    for canonical_id, record in track_records.items():
        if canonical_id in active_ids:
            continue

        age = current_frame - record["last_seen"]

        if age <= 0 or age > max_reassociation_gap:
            continue

        if not classes_compatible(record["last_class"], new_class):
            continue

        score = calculate_reassociation_score(
            record["last_bbox"],
            new_box
        )

        if score is not None:
            candidates.append((score, canonical_id))

    if not candidates:
        return None

    candidates.sort(reverse=True, key=lambda item: item[0])

    if len(candidates) > 1:
        if candidates[0][0] - candidates[1][0] < MIN_REASSOCIATION_SCORE_GAP:
            return None

    return candidates[0][1]


print("\nStarting parking-zone stationary detection with ID recovery...\n")

while frame_count < max_frames:
    success, frame = cap.read()

    if not success:
        break

    cv2.polylines(
        frame,
        [polygon_points],
        True,
        (255, 0, 0),
        3
    )

    cv2.putText(
        frame,
        ZONE_NAME,
        tuple(polygon_points[0]),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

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

        canonical_ids = [None] * len(boxes)
        active_ids = set()

        for index, raw_id in enumerate(track_ids):
            if raw_id >= 0 and raw_id in raw_to_canonical:
                canonical_id = raw_to_canonical[raw_id]
                canonical_ids[index] = canonical_id
                active_ids.add(canonical_id)

        for index, raw_id in enumerate(track_ids):
            if raw_id < 0 or canonical_ids[index] is not None:
                continue

            recovered_id = find_lost_track(
                boxes[index],
                classes[index],
                frame_count,
                active_ids
            )

            if recovered_id is not None:
                canonical_id = recovered_id
                reassociated_count += 1
            else:
                canonical_id = raw_id

            raw_to_canonical[raw_id] = canonical_id
            canonical_ids[index] = canonical_id
            active_ids.add(canonical_id)

        for box, cls, conf, raw_id, track_id in zip(
            boxes,
            classes,
            confidences,
            track_ids,
            canonical_ids
        ):
            x1, y1, x2, y2 = map(int, box)

            if track_id is not None:
                unique_ids.add(track_id)

                class_history[track_id].append(
                    (cls, float(conf))
                )

                scores = defaultdict(float)

                for old_cls, old_conf in class_history[track_id]:
                    scores[old_cls] += old_conf

                stable_class = max(scores, key=scores.get)

            else:
                stable_class = cls

            class_name = model.names[int(stable_class)]

            status = "UNTRACKED"
            zone_status = "UNKNOWN"
            color = (0, 255, 255)

            if track_id is not None:
                bottom_center = (
                    (x1 + x2) // 2,
                    y2
                )

                inside_zone = is_inside_zone(
                    bottom_center,
                    PARKING_POLYGON
                )

                zone_status = (
                    "INSIDE ZONE"
                    if inside_zone
                    else "OUTSIDE ZONE"
                )

                current_position = (
                    (x1 + x2) / 2,
                    (y1 + y2) / 2
                )

                history = position_history[track_id]
                history.append(current_position)

                current_state = vehicle_state.get(
                    track_id,
                    "MONITORING"
                )

                if current_state == "STATIONARY":
                    movement_detected = False

                    if len(history) >= MOVEMENT_CHECK_FRAMES:
                        previous_position = history[
                            -MOVEMENT_CHECK_FRAMES
                        ]

                        displacement = math.hypot(
                            current_position[0] - previous_position[0],
                            current_position[1] - previous_position[1]
                        )

                        if displacement > MOVEMENT_DISTANCE_THRESHOLD:
                            movement_detected = True

                    if movement_detected:
                        movement_votes[track_id] += 1
                    else:
                        movement_votes[track_id] = 0

                    if movement_votes[track_id] >= MOVEMENT_REQUIRED_VOTES:
                        current_state = "MOVING"
                        vehicle_state[track_id] = current_state

                        stationary_start.pop(track_id, None)
                        movement_votes[track_id] = 0

                        history.clear()
                        history.append(current_position)

                else:
                    if len(history) < window_frames:
                        current_state = "MONITORING"
                    else:
                        xs = [p[0] for p in history]
                        ys = [p[1] for p in history]

                        spread = math.hypot(
                            max(xs) - min(xs),
                            max(ys) - min(ys)
                        )

                        if spread <= STATIONARY_MOVEMENT_THRESHOLD:
                            current_state = "STATIONARY"

                            if track_id not in stationary_start:
                                stationary_start[track_id] = (
                                    frame_count - window_frames + 1
                                )
                        else:
                            current_state = "MOVING"
                            stationary_start.pop(track_id, None)

                    vehicle_state[track_id] = current_state

                if current_state == "STATIONARY":
                    duration = (
                        frame_count - stationary_start[track_id]
                    ) / fps

                    status = f"STATIONARY {duration:.1f}s"
                    color = (0, 0, 255)

                elif current_state == "MOVING":
                    status = "MOVING"
                    color = (0, 255, 0)

                else:
                    status = "MONITORING"
                    color = (0, 255, 255)

                track_records[track_id] = {
                    "last_bbox": np.array(box, dtype=float),
                    "last_seen": frame_count,
                    "last_class": stable_class
                }

            label = (
                    f"ID {track_id if track_id is not None else raw_id} "
                    f"(RAW {raw_id}) | "
                    f"{class_name} | {zone_status} | {status}"
                    )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

    writer.write(frame)
    frame_count += 1

    if frame_count % 300 == 0:
        print(
            f"Processed {frame_count} frames | "
            f"Tracked IDs: {len(unique_ids)} | "
            f"Recovered IDs: {reassociated_count}"
        )

cap.release()
writer.release()
cv2.destroyAllWindows()

print("\n===== PARKING ZONE TRACKING COMPLETE =====")
print("Processed frames:", frame_count)
print("Unique vehicle IDs:", len(unique_ids))
print("Successful ID recoveries:", reassociated_count)
print("Processed duration:", f"{frame_count / fps:.1f} seconds")
print("Output video:", OUTPUT_VIDEO)
