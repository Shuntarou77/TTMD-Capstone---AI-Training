
from pathlib import Path
import yaml
import shutil
import random
from collections import Counter

# Project folders
original = Path("Vehicle Detection PH.split")
additional = Path("PH Vehicles.v1i.yolo26")
output = Path("Vehicle Datasets Combined")

# Original 14-class order
class_names = [
    "Bicycle", "Bus", "Car", "E-Bike",
    "Flatbed-Truck", "Jeep", "Jeepney",
    "Motorcycle", "Pickup-Truck", "Trailer-Truck",
    "Tricycle", "Truck", "Tuk-tuk", "Van"
]

# Map PH Vehicles class IDs to original IDs
class_mapping = {
    0: 1,   # Bus
    1: 6,   # Jeepney
    2: 7,   # Motorcycle
    3: 10,  # Tricycle
    4: 13,  # Van
    5: 2,   # cars -> Car
    6: 11   # truck -> Truck
}

random.seed(42)

if output.exists():
    raise FileExistsError(
        f"{output} already exists. Rename or remove it before running."
    )

# Check source folders
for folder in [original, additional]:
    if not folder.exists():
        raise FileNotFoundError(f"Missing folder: {folder.resolve()}")

with open(original / "data.yaml", encoding="utf-8") as f:
    original_yaml = yaml.safe_load(f)

with open(additional / "data.yaml", encoding="utf-8") as f:
    additional_yaml = yaml.safe_load(f)

additional_names = additional_yaml["names"]

# Verify class mapping
if len(additional_names) != len(class_mapping):
    raise ValueError("Unexpected number of additional classes.")

# Gather all image-label pairs
records = []

def collect(folder, dataset_names, mapping, prefix):
    for split in ["train", "valid", "test"]:
        image_dir = folder / split / "images"
        label_dir = folder / split / "labels"

        if not image_dir.exists():
            raise FileNotFoundError(image_dir)

        if not label_dir.exists():
            raise FileNotFoundError(label_dir)

        for image in image_dir.iterdir():
            if image.suffix.lower() not in [
                ".jpg", ".jpeg", ".png", ".bmp", ".webp"
            ]:
                continue

            label = label_dir / f"{image.stem}.txt"

            if not label.exists():
                raise FileNotFoundError(
                    f"Missing label for {image.name}"
                )

            records.append((image, label, mapping, prefix))

# Original classes already use the desired IDs
original_mapping = {i: i for i in range(len(class_names))}

collect(original, original_yaml["names"], original_mapping, "original")
collect(additional, additional_names, class_mapping, "ph")

print("Images collected:", len(records))

# Shuffle and split combined records
random.shuffle(records)

train_end = int(len(records) * 0.70)
valid_end = int(len(records) * 0.90)

splits = {
    "train": records[:train_end],
    "valid": records[train_end:valid_end],
    "test": records[valid_end:]
}

# Create combined dataset
for split, items in splits.items():
    image_out = output / split / "images"
    label_out = output / split / "labels"

    image_out.mkdir(parents=True)
    label_out.mkdir(parents=True)

    for index, (image, label, mapping, prefix) in enumerate(items):
        new_name = f"{prefix}_{index:06d}"

        shutil.copy2(image, image_out / f"{new_name}{image.suffix.lower()}")

        converted = []

        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()

            if not parts:
                continue

            old_id = int(parts[0])

            if old_id not in mapping:
                raise ValueError(
                    f"Unknown class ID {old_id} in {label}"
                )

            parts[0] = str(mapping[old_id])
            converted.append(" ".join(parts))

        (label_out / f"{new_name}.txt").write_text(
            "\n".join(converted),
            encoding="utf-8"
        )

# Write data.yaml
data = {
    "path": str(output.resolve()).replace("\\", "/"),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": len(class_names),
    "names": class_names
}

with open(output / "data.yaml", "w", encoding="utf-8") as f:
    yaml.safe_dump(data, f, sort_keys=False)

print("\nDATASET COMBINATION COMPLETED!")
print("Total images:", len(records))

for split, items in splits.items():
    print(f"{split.upper()}: {len(items)} images")

print("Output:", output.resolve())
