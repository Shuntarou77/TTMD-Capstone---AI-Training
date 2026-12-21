
from pathlib import Path
import shutil
import yaml

# ==========================================
# DATASET PATHS
# ==========================================

BASE = Path(__file__).resolve().parent

CURRENT_DATASET = BASE / "Vehicle Datasets Parking 4-Class"

DLSU_DATASET = BASE / (
    "DLSU-D Vehicle Type Detection.v1-vehicle-class-fit640-rpi-aug3x.yolo26"
)

OUTPUT_DATASET = BASE / (
    "Vehicle Datasets Parking 4-Class - Expanded DLSU-D"
)

# ==========================================
# CLASS MAPPING
# ==========================================

# DLSU-D class ID -> Our four-class ID
CLASS_MAPPING = {
    0: 3,   # Bicycle -> Other
    1: 3,   # Electric Bike -> Other
    2: 0,   # Hatchback -> Car
    3: 3,   # Large Bus -> Other
    4: 3,   # Light Goods Vehicle -> Other
    5: 3,   # Medium Goods Vehicle -> Other
    6: 1,   # Motorcycle -> Motorcycle
    7: 3,   # Pickup Truck -> Other
    8: 3,   # Public Utility Jeepney -> Other
    9: 0,   # Sedan -> Car
    10: 3,  # Small Bus -> Other
    11: 0,  # SUV -> Car
    12: 3,  # Tricycle -> Other
    13: 2,  # Van -> Van
}

CLASS_NAMES = [
    "Car",
    "Motorcycle",
    "Van",
    "Other"
]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# ==========================================
# SAFETY CHECKS
# ==========================================

if not CURRENT_DATASET.exists():
    raise FileNotFoundError(
        f"Current dataset not found: {CURRENT_DATASET}"
    )

if not DLSU_DATASET.exists():
    raise FileNotFoundError(
        f"DLSU-D dataset not found: {DLSU_DATASET}"
    )

if OUTPUT_DATASET.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT_DATASET}\n"
        "Nothing was overwritten. Rename or inspect the existing "
        "output folder before trying again."
    )

for split in ["train", "valid", "test"]:
    for dataset in [CURRENT_DATASET, DLSU_DATASET]:
        if not (dataset / split / "images").exists():
            raise FileNotFoundError(
                f"Missing image folder: {dataset / split / 'images'}"
            )

        if not (dataset / split / "labels").exists():
            raise FileNotFoundError(
                f"Missing label folder: {dataset / split / 'labels'}"
            )

# ==========================================
# CREATE NEW DATASET
# ==========================================

print("Creating expanded dataset...")
OUTPUT_DATASET.mkdir(parents=True)

for split in ["train", "valid", "test"]:
    (OUTPUT_DATASET / split / "images").mkdir(parents=True)
    (OUTPUT_DATASET / split / "labels").mkdir(parents=True)

# ==========================================
# COPY EXISTING DATASET
# ==========================================

print("\nCopying existing four-class dataset...")

existing_counts = {
    "images": 0,
    "annotations": 0
}

for split in ["train", "valid", "test"]:
    source_images = CURRENT_DATASET / split / "images"
    source_labels = CURRENT_DATASET / split / "labels"

    destination_images = OUTPUT_DATASET / split / "images"
    destination_labels = OUTPUT_DATASET / split / "labels"

    for image in source_images.iterdir():
        if image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label = source_labels / f"{image.stem}.txt"

        if not label.exists():
            raise FileNotFoundError(
                f"Missing existing label: {label}"
            )

        shutil.copy2(image, destination_images / image.name)
        shutil.copy2(label, destination_labels / label.name)

        existing_counts["images"] += 1
        existing_counts["annotations"] += sum(
            1 for line in label.read_text().splitlines() if line.strip()
        )

print("Existing images copied:", existing_counts["images"])
print("Existing annotations copied:", existing_counts["annotations"])

# ==========================================
# ADD DLSU-D TRAINING IMAGES ONLY
# ==========================================

print("\nAdding DLSU-D training images...")

dlsu_images = DLSU_DATASET / "train" / "images"
dlsu_labels = DLSU_DATASET / "train" / "labels"

output_images = OUTPUT_DATASET / "train" / "images"
output_labels = OUTPUT_DATASET / "train" / "labels"

dlsu_image_count = 0
dlsu_annotation_count = 0
new_class_counts = [0, 0, 0, 0]

for index, image in enumerate(sorted(dlsu_images.iterdir())):

    if image.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    original_label = dlsu_labels / f"{image.stem}.txt"

    if not original_label.exists():
        raise FileNotFoundError(
            f"Missing DLSU-D label: {original_label}"
        )

    new_stem = f"dlsud_{index:06d}"
    new_image_path = output_images / f"{new_stem}{image.suffix.lower()}"
    new_label_path = output_labels / f"{new_stem}.txt"

    converted_lines = []

    for line_number, line in enumerate(
        original_label.read_text().splitlines(), start=1
    ):
        parts = line.split()

        if not parts:
            continue

        if len(parts) != 5:
            raise ValueError(
                f"Invalid annotation in {original_label}, "
                f"line {line_number}"
            )

        original_id = int(float(parts[0]))

        if original_id not in CLASS_MAPPING:
            raise ValueError(
                f"Unknown DLSU-D class ID {original_id} "
                f"in {original_label}"
            )

        new_id = CLASS_MAPPING[original_id]

        coordinates = [float(value) for value in parts[1:]]

        if not all(0 <= value <= 1 for value in coordinates):
            raise ValueError(
                f"Invalid coordinates in {original_label}, "
                f"line {line_number}"
            )

        converted_lines.append(
            f"{new_id} " + " ".join(parts[1:])
        )

        new_class_counts[new_id] += 1
        dlsu_annotation_count += 1

    shutil.copy2(image, new_image_path)

    new_label_path.write_text(
        "\n".join(converted_lines) +
        ("\n" if converted_lines else "")
    )

    dlsu_image_count += 1

# ==========================================
# CREATE DATA YAML
# ==========================================

yaml_data = {
    "path": ".",
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": 4,
    "names": CLASS_NAMES
}

with open(OUTPUT_DATASET / "data.yaml", "w", encoding="utf-8") as file:
    yaml.safe_dump(
        yaml_data,
        file,
        sort_keys=False,
        allow_unicode=True
    )

# ==========================================
# FINAL REPORT
# ==========================================

print("\n========== DATASET EXPANSION COMPLETE ==========")

print("Output:", OUTPUT_DATASET.resolve())

print("\nExisting dataset images:", existing_counts["images"])
print("DLSU-D training images added:", dlsu_image_count)
print("DLSU-D annotations added:", dlsu_annotation_count)

print("\nDLSU-D annotation mapping:")
for class_name, count in zip(CLASS_NAMES, new_class_counts):
    print(f"{class_name}: {count}")

print("\nFinal image counts:")

for split in ["train", "valid", "test"]:
    image_count = sum(
        1 for p in (OUTPUT_DATASET / split / "images").iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )

    print(f"{split.upper()}: {image_count}")

print("\nOriginal datasets were not modified.")
print("Validation and test images remain unchanged.")
print("No model training was performed.")
