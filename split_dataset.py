
from pathlib import Path
import random
import shutil

# Original dataset location
SOURCE = Path("Vehicle Detection PH.v1i.yolo26")

# New dataset location
OUTPUT = Path("Vehicle Detection PH.split")

# Reproducible random split
random.seed(42)

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Philippine vehicle classes
CLASS_NAMES = [
    "Bicycle",
    "Bus",
    "Car",
    "E-Bike",
    "Flatbed-Truck",
    "Jeep",
    "Jeepney",
    "Motorcycle",
    "Pickup-Truck",
    "Trailer-Truck",
    "Tricycle",
    "Truck",
    "Tuk-tuk",
    "Van"
]

# Locate original images and labels
image_dir = SOURCE / "train" / "images"
label_dir = SOURCE / "train" / "labels"

if not image_dir.exists() or not label_dir.exists():
    raise FileNotFoundError(
        "Could not find the original images or labels folders."
    )

if OUTPUT.exists():
    raise FileExistsError(
        f"{OUTPUT} already exists. Rename or remove it before running again."
    )

# Find all images
images = sorted(
    file for file in image_dir.iterdir()
    if file.suffix.lower() in IMAGE_EXTENSIONS
)

if not images:
    raise ValueError("No images were found.")

# Check that every image has a corresponding annotation
pairs = []
missing_labels = []

for image in images:
    label = label_dir / f"{image.stem}.txt"

    if label.exists():
        pairs.append((image, label))
    else:
        missing_labels.append(image.name)

if missing_labels:
    print("Images without matching labels:")
    for name in missing_labels[:20]:
        print(name)

    raise ValueError(
        f"Found {len(missing_labels)} images without labels. "
        "Stopping to avoid losing annotations."
    )

# Shuffle the dataset
random.shuffle(pairs)

# Calculate dataset split
total = len(pairs)

train_end = int(total * 0.70)
valid_end = train_end + int(total * 0.20)

splits = {
    "train": pairs[:train_end],
    "valid": pairs[train_end:valid_end],
    "test": pairs[valid_end:]
}

# Create folders and copy images with their labels
for split_name, split_pairs in splits.items():

    images_output = OUTPUT / split_name / "images"
    labels_output = OUTPUT / split_name / "labels"

    images_output.mkdir(parents=True, exist_ok=True)
    labels_output.mkdir(parents=True, exist_ok=True)

    for image, label in split_pairs:
        shutil.copy2(image, images_output / image.name)
        shutil.copy2(label, labels_output / label.name)

# Create dataset configuration
yaml_content = f"""train: train/images
val: valid/images
test: test/images

nc: {len(CLASS_NAMES)}
names: {CLASS_NAMES}
"""

(OUTPUT / "data.yaml").write_text(
    yaml_content,
    encoding="utf-8"
)

# Display results
print("\nDATASET SPLIT COMPLETED!")
print("--------------------------------")

for split_name, split_pairs in splits.items():
    print(f"{split_name.upper()}: {len(split_pairs)} images")

print("--------------------------------")
print(f"TOTAL: {total} images")
print(f"Dataset saved to: {OUTPUT.resolve()}")
