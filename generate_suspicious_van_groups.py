
import os
import csv
import cv2

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(
    PROJECT_DIR,
    "Vehicle Datasets Parking 4-Class - Expanded DLSU-D - Corrected"
)

AUDIT_DIR = os.path.join(PROJECT_DIR, "runs", "van_audit_report")
CSV_PATH = os.path.join(AUDIT_DIR, "van_audit.csv")

OUTPUT_DIR = os.path.join(
    AUDIT_DIR,
    "suspicious_original_images"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

groups = [
    [f"dlsud_{i:06d}.jpg" for i in range(15870, 15876)],
    [f"dlsud_{i:06d}.jpg" for i in range(32178, 32181)],
    [f"dlsud_{i:06d}.jpg" for i in range(2934, 2937)],
]

records = {}

with open(CSV_PATH, "r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:
        records.setdefault(row["image"], []).append(row)

image_dirs = [
    os.path.join(DATASET_DIR, split, "images")
    for split in ["train", "valid", "test"]
]

def find_image(filename):
    for folder in image_dirs:
        path = os.path.join(folder, filename)
        if os.path.exists(path):
            return path
    return None

for group_number, group in enumerate(groups, start=1):
    for filename in group:
        image_path = find_image(filename)

        if not image_path:
            print(f"Image not found: {filename}")
            continue

        image = cv2.imread(image_path)

        if image is None:
            print(f"Could not read: {filename}")
            continue

        height, width = image.shape[:2]

        for row in records.get(filename, []):
            x = float(row["x"])
            y = float(row["y"])
            w = float(row["width"])
            h = float(row["height"])

            x1 = int((x - w / 2) * width)
            y1 = int((y - h / 2) * height)
            x2 = int((x + w / 2) * width)
            y2 = int((y + h / 2) * height)

            x1 = max(0, min(width - 1, x1))
            y1 = max(0, min(height - 1, y1))
            x2 = max(0, min(width - 1, x2))
            y2 = max(0, min(height - 1, y2))

            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)

            cv2.putText(
                image,
                f"Van {row['box_number']}",
                (x1, max(20, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        output_path = os.path.join(
            OUTPUT_DIR,
            f"group{group_number}_{filename}"
        )

        cv2.imwrite(output_path, image)
        print(f"Generated: {output_path}")

print("\nOriginal-image inspection files generated.")
print(f"Output folder: {OUTPUT_DIR}")
