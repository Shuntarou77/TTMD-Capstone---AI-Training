
from pathlib import Path
from collections import Counter
from PIL import Image

dataset = Path("Vehicle Datasets Combined - Fixed")

splits = ["train", "valid", "test"]

class_names = [
    "Bicycle", "Bus", "Car", "E-Bike",
    "Flatbed-Truck", "Jeep", "Jeepney",
    "Motorcycle", "Pickup-Truck", "Trailer-Truck",
    "Tricycle", "Truck", "Tuk-tuk", "Van"
]

total_images = 0
total_labels = 0
total_boxes = 0
errors = []
class_counts = Counter()

print("VALIDATING COMBINED VEHICLE DATASET")
print("=" * 45)

for split in splits:
    image_dir = dataset / split / "images"
    label_dir = dataset / split / "labels"

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in [
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        ]
    ]

    split_boxes = 0

    for image_path in images:
        total_images += 1
        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            errors.append(f"Missing label: {image_path.name}")
            continue

        try:
            with Image.open(image_path) as img:
                img.verify()
        except Exception:
            errors.append(f"Invalid image: {image_path.name}")
            continue

        total_labels += 1

        for line_number, line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(), 1
        ):
            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5:
                errors.append(
                    f"Invalid format: {label_path.name}, line {line_number}"
                )
                continue

            try:
                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                errors.append(
                    f"Invalid values: {label_path.name}, line {line_number}"
                )
                continue

            if not 0 <= class_id < len(class_names):
                errors.append(
                    f"Invalid class ID: {label_path.name}, line {line_number}"
                )
                continue

            if not all(map(lambda v: 0 <= v <= 1, [x, y, w, h])):
                errors.append(
                    f"Coordinates outside range: {label_path.name}, line {line_number}"
                )
                continue

            if w <= 0 or h <= 0:
                errors.append(
                    f"Invalid box size: {label_path.name}, line {line_number}"
                )
                continue

            class_counts[class_id] += 1
            total_boxes += 1
            split_boxes += 1

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Valid labels:", sum(
        1 for p in images
        if (label_dir / f"{p.stem}.txt").exists()
    ))
    print("Bounding boxes:", split_boxes)

print("\n" + "=" * 45)
print("TOTAL IMAGES:", total_images)
print("LABEL FILES FOUND:", total_labels)
print("VALID BOUNDING BOXES:", total_boxes)

print("\nVEHICLE CLASS DISTRIBUTION")
for class_id, name in enumerate(class_names):
    print(f"{name}: {class_counts[class_id]}")

print("\nERRORS:", len(errors))

for error in errors[:30]:
    print("-", error)

if errors:
    print("\nDATASET NEEDS ATTENTION.")
else:
    print("\nBASIC DATASET VALIDATION PASSED!")
