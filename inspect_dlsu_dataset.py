
from pathlib import Path
from collections import Counter

dataset = Path(
    "DLSU-D Vehicle Type Detection.v1-vehicle-class-fit640-rpi-aug3x.yolo26"
)

classes = [
    "Bicycle",
    "Electric Bike",
    "Hatchback",
    "Large Bus",
    "Light Goods Vehicle",
    "Medium Goods Vehicle",
    "Motorcycle",
    "Pickup Truck",
    "Public Utility Jeepney",
    "Sedan",
    "Small Bus",
    "Sports Utility Vehicle",
    "Tricycle",
    "Van",
]

print("DATASET:", dataset.resolve())
print("DATASET EXISTS:", dataset.exists())

if not dataset.exists():
    raise FileNotFoundError("Dataset folder was not found!")

print("\nFOLDER STRUCTURE:")
for item in dataset.iterdir():
    print("-", item.name)

total_images = 0
total_labels = 0
invalid_lines = 0
missing_labels = 0
class_counts = Counter()

for split in ["train", "valid", "test"]:
    image_folder = dataset / split / "images"
    label_folder = dataset / split / "labels"

    print(f"\n========== {split.upper()} ==========")

    if not image_folder.exists() or not label_folder.exists():
        print("Missing images or labels folder!")
        continue

    images = [
        p for p in image_folder.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
    ]

    labels = list(label_folder.glob("*.txt"))

    total_images += len(images)
    total_labels += len(labels)

    print("Images:", len(images))
    print("Label files:", len(labels))

    for image in images:
        label_file = label_folder / f"{image.stem}.txt"

        if not label_file.exists():
            missing_labels += 1
            continue

        for line in label_file.read_text().splitlines():
            parts = line.split()

            if len(parts) != 5:
                invalid_lines += 1
                continue

            try:
                class_id = int(float(parts[0]))
                values = [float(x) for x in parts[1:]]

                if class_id < 0 or class_id >= len(classes):
                    invalid_lines += 1
                    continue

                if not all(0 <= x <= 1 for x in values):
                    invalid_lines += 1
                    continue

                class_counts[class_id] += 1

            except ValueError:
                invalid_lines += 1

print("\n========== FINAL REPORT ==========")
print("Total images:", total_images)
print("Total label files:", total_labels)
print("Images without labels:", missing_labels)
print("Invalid annotation lines:", invalid_lines)

print("\nCLASS DISTRIBUTION:")

for class_id, name in enumerate(classes):
    print(f"{class_id}: {name}: {class_counts[class_id]}")

print("\nTotal valid annotations:", sum(class_counts.values()))
