
import os
import csv
import statistics
from collections import Counter

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIT_DIR = os.path.join(PROJECT_DIR, "runs", "van_audit_report")
CSV_PATH = os.path.join(AUDIT_DIR, "van_audit.csv")

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"Audit CSV not found: {CSV_PATH}")

records = []

with open(CSV_PATH, "r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)
    records = list(reader)

if not records:
    print("No records found.")
    raise SystemExit

# Count boxes and images
image_counts = Counter(row["image"] for row in records)
class_counts = Counter(row["class"] for row in records)

# Bounding box measurements
areas = []
aspect_ratios = []

for row in records:
    width = float(row["width"])
    height = float(row["height"])

    areas.append(width * height)

    if height > 0:
        aspect_ratios.append(width / height)

# Crop file verification
missing_crops = []

for row in records:
    crop_path = os.path.join(AUDIT_DIR, row["crop"])

    if not os.path.exists(crop_path):
        missing_crops.append(row["crop"])

# Distribution of boxes per image
distribution = Counter(image_counts.values())

print("\n" + "=" * 55)
print("VAN DATASET AUDIT SUMMARY")
print("=" * 55)

print(f"\nTotal Van-labelled boxes: {len(records)}")
print(f"Unique original images: {len(image_counts)}")
print(f"Unique annotation files: {len(set(r['annotation'] for r in records))}")

print("\nCLASS COUNTS")
for name, count in class_counts.items():
    print(f"{name}: {count}")

print("\nBOXES PER IMAGE")
for boxes, count in sorted(distribution.items()):
    print(f"{boxes} box(es): {count} image(s)")

print("\nTOP 15 IMAGES WITH MOST VAN BOXES")
for image, count in image_counts.most_common(15):
    print(f"{image}: {count} boxes")

print("\nBOUNDING BOX STATISTICS")
print(f"Average box area: {statistics.mean(areas):.4f}")
print(f"Smallest box area: {min(areas):.4f}")
print(f"Largest box area: {max(areas):.4f}")
print(f"Average width/height ratio: {statistics.mean(aspect_ratios):.3f}")

print("\nCROP FILE VERIFICATION")
print(f"Existing crops: {len(records) - len(missing_crops)}")
print(f"Missing crops: {len(missing_crops)}")

if missing_crops:
    print("\nFirst 10 missing crop files:")
    for name in missing_crops[:10]:
        print(name)

print("\n" + "=" * 55)
print("AUDIT SUMMARY COMPLETE")
print("=" * 55)
