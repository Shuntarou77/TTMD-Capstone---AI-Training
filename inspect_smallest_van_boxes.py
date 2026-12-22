
import os
import csv

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIT_DIR = os.path.join(PROJECT_DIR, "runs", "van_audit_report")
CSV_PATH = os.path.join(AUDIT_DIR, "van_audit.csv")

records = []

with open(CSV_PATH, "r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:
        width = float(row["width"])
        height = float(row["height"])

        row["area"] = width * height
        row["aspect_ratio"] = width / height if height else 0

        records.append(row)

# Sort by bounding-box area, smallest first
records.sort(key=lambda row: row["area"])

print("=" * 85)
print("50 SMALLEST VAN BOUNDING BOXES")
print("=" * 85)

for index, row in enumerate(records[:50], start=1):
    print(
        f"\n#{index:02d} | {row['image']} | Box {row['box_number']}"
    )
    print(
        f"    Width: {row['width']} | "
        f"Height: {row['height']} | "
        f"Area: {row['area']:.6f}"
    )
    print(
        f"    Aspect ratio: {row['aspect_ratio']:.3f}"
    )
    print(f"    Crop: {row['crop']}")

print("\nInspection list complete.")
