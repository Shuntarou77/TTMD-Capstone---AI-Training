
import os
import csv
from collections import defaultdict

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIT_DIR = os.path.join(PROJECT_DIR, "runs", "van_audit_report")
CSV_PATH = os.path.join(AUDIT_DIR, "van_audit.csv")

groups = [
    [f"dlsud_{i:06d}.jpg" for i in range(15870, 15876)],
    [f"dlsud_{i:06d}.jpg" for i in range(32178, 32181)],
    [f"dlsud_{i:06d}.jpg" for i in range(2934, 2937)],
]

records = defaultdict(list)

with open(CSV_PATH, "r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)

    for row in reader:
        records[row["image"]].append(row)

print("=" * 65)
print("CONSECUTIVE VAN IMAGE GROUP INSPECTION")
print("=" * 65)

for group_number, group in enumerate(groups, start=1):
    print(f"\nGROUP {group_number}")

    for image in group:
        rows = records.get(image, [])

        if not rows:
            print(f"{image}: No Van-labelled boxes in audit CSV")
            continue

        print(f"\n{image}: {len(rows)} Van boxes")

        for row in rows:
            print(
                f"  Box {row['box_number']}: "
                f"x={float(row['x']):.4f}, "
                f"y={float(row['y']):.4f}, "
                f"w={float(row['width']):.4f}, "
                f"h={float(row['height']):.4f}"
            )

print("\nInspection complete.")
