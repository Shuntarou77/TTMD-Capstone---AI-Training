
import os
import csv
import cv2

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

AUDIT_DIR = os.path.join(PROJECT_DIR, "runs", "van_audit_report")
CSV_PATH = os.path.join(AUDIT_DIR, "van_audit.csv")

DATASET_DIR = os.path.join(
    PROJECT_DIR,
    "Vehicle Datasets Parking 4-Class - Expanded DLSU-D - Corrected"
)

OUTPUT_DIR = os.path.join(
    AUDIT_DIR,
    "smallest_box_inspection"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

IMAGE_DIRS = [
    os.path.join(DATASET_DIR, split, "images")
    for split in ["train", "valid", "test"]
]

records = []

with open(CSV_PATH, "r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:
        row["area"] = float(row["width"]) * float(row["height"])
        records.append(row)

records.sort(key=lambda row: row["area"])

selected = records[:50]
saved = 0
missing = 0

for rank, row in enumerate(selected, start=1):
    image_name = row["image"]
    annotation_name = row["annotation"]
    box_number = int(row["box_number"])

    image_path = None
    label_path = None

    for image_dir in IMAGE_DIRS:
        candidate = os.path.join(image_dir, image_name)

        if os.path.exists(candidate):
            image_path = candidate
            label_path = os.path.join(
                os.path.dirname(image_dir),
                "labels",
                annotation_name
            )
            break

    if not image_path or not os.path.exists(label_path):
        print(f"Missing original: {image_name}")
        missing += 1
        continue

    image = cv2.imread(image_path)

    if image is None:
        print(f"Could not read: {image_name}")
        missing += 1
        continue

    height, width = image.shape[:2]

    with open(label_path, "r", encoding="utf-8") as file:
        lines = file.readlines()

    van_boxes = []

    for line in lines:
        parts = line.strip().split()

        if len(parts) != 5:
            continue

        class_id = int(parts[0])

        if class_id != 2:
            continue

        cx, cy, bw, bh = map(float, parts[1:])

        x1 = int((cx - bw / 2) * width)
        y1 = int((cy - bh / 2) * height)
        x2 = int((cx + bw / 2) * width)
        y2 = int((cy + bh / 2) * height)

        van_boxes.append((x1, y1, x2, y2))

    if box_number < 1 or box_number > len(van_boxes):
        print(f"Invalid box number: {image_name}")
        missing += 1
        continue

    x1, y1, x2, y2 = van_boxes[box_number - 1]

    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 3)

    cv2.putText(
        image,
        f"#{rank} VAN BOX {box_number}",
        (max(5, x1), max(25, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

    output_name = f"{rank:02d}_{image_name}"
    output_path = os.path.join(OUTPUT_DIR, output_name)

    cv2.imwrite(output_path, image)

    saved += 1

print("\nInspection images generated.")
print(f"Saved: {saved}")
print(f"Missing or invalid: {missing}")
print(f"Output folder: {OUTPUT_DIR}")
