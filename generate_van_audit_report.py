
from pathlib import Path
import cv2
import csv

BASE = Path(__file__).resolve().parent

DATASET = (
    BASE
    / "Vehicle Datasets Parking 4-Class - Expanded DLSU-D - Corrected"
)

IMAGE_DIR = DATASET / "train" / "images"
LABEL_DIR = DATASET / "train" / "labels"

OUTPUT_DIR = BASE / "runs" / "van_audit_report"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    0: "Car",
    1: "Motorcycle",
    2: "Van",
    3: "Other"
}

records = []

for label_path in sorted(LABEL_DIR.glob("*.txt")):

    lines = label_path.read_text().splitlines()

    image_path = None

    for ext in [".jpg", ".jpeg", ".png", ".webp"]:
        candidate = IMAGE_DIR / (label_path.stem + ext)
        if candidate.exists():
            image_path = candidate
            break

    if image_path is None:
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    height, width = image.shape[:2]
    van_count = 0

    for line_number, line in enumerate(lines, start=1):
        parts = line.split()

        if len(parts) != 5:
            continue

        class_id = int(float(parts[0]))

        if class_id != 2:
            continue

        x, y, w, h = map(float, parts[1:])

        x1 = max(0, int((x - w / 2) * width))
        y1 = max(0, int((y - h / 2) * height))
        x2 = min(width - 1, int((x + w / 2) * width))
        y2 = min(height - 1, int((y + h / 2) * height))

        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        van_count += 1

        filename = (
            f"{label_path.stem}_van_{van_count}.jpg"
        )

        output_path = OUTPUT_DIR / filename
        cv2.imwrite(str(output_path), crop)

        records.append({
            "image": image_path.name,
            "annotation": label_path.name,
            "box_number": van_count,
            "class": "Van",
            "crop": filename,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
        })

print("Van-labelled vehicles found:", len(records))

csv_path = OUTPUT_DIR / "van_audit.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=records[0].keys() if records else [
        "image", "annotation", "box_number", "class",
        "crop", "x", "y", "width", "height"
    ])
    writer.writeheader()
    writer.writerows(records)

print("CSV report:", csv_path)
print("Cropped vehicles:", OUTPUT_DIR)

print("\nAudit generation complete!")
