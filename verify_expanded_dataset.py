
from pathlib import Path
from collections import Counter

BASE = Path(__file__).resolve().parent

DATASET = BASE / "Vehicle Datasets Parking 4-Class - Expanded DLSU-D"

CLASSES = ["Car", "Motorcycle", "Van", "Other"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

total_images = 0
total_annotations = 0
total_errors = 0

print("EXPANDED DATASET VERIFICATION")
print("=" * 50)

for split in ["train", "valid", "test"]:
    image_folder = DATASET / split / "images"
    label_folder = DATASET / split / "labels"

    if not image_folder.exists() or not label_folder.exists():
        raise FileNotFoundError(f"Missing folders for {split}")

    images = [
        p for p in image_folder.iterdir()
        if p.suffix.lower() in EXTENSIONS
    ]

    labels = list(label_folder.glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    orphan_labels = label_stems - image_stems

    counts = Counter()
    split_annotations = 0
    split_errors = 0

    for image in images:
        label_file = label_folder / f"{image.stem}.txt"

        if not label_file.exists():
            continue

        for line_number, line in enumerate(
            label_file.read_text().splitlines(), start=1
        ):
            parts = line.split()

            if not parts:
                continue

            try:
                if len(parts) != 5:
                    raise ValueError("Expected 5 values")

                class_id = int(parts[0])
                coordinates = [float(x) for x in parts[1:]]

                if class_id not in range(4):
                    raise ValueError("Invalid class ID")

                if not all(0 <= x <= 1 for x in coordinates):
                    raise ValueError("Invalid coordinates")

                counts[class_id] += 1
                split_annotations += 1

            except ValueError as error:
                split_errors += 1
                print(
                    f"ERROR: {label_file.name}, "
                    f"line {line_number}: {error}"
                )

    total_images += len(images)
    total_annotations += split_annotations
    total_errors += split_errors

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Label files:", len(labels))
    print("Missing labels:", len(missing_labels))
    print("Orphan labels:", len(orphan_labels))
    print("Annotations:", split_annotations)

    for class_id, name in enumerate(CLASSES):
        print(f"{name}: {counts[class_id]}")

    if missing_labels or orphan_labels or split_errors:
        print("STATUS: PROBLEMS FOUND")
    else:
        print("STATUS: PASSED")

print("\n" + "=" * 50)
print("FINAL SUMMARY")
print("Total images:", total_images)
print("Total annotations:", total_annotations)
print("Total annotation errors:", total_errors)

if total_errors == 0:
    print("ANNOTATION VALIDATION: PASSED")
else:
    print("ANNOTATION VALIDATION: FAILED")
