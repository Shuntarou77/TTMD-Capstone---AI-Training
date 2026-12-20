
from pathlib import Path
import shutil

# Existing dataset
SOURCE = Path("Vehicle Datasets Combined - Fixed")

# New dataset - original will NOT be modified
DESTINATION = Path("Vehicle Datasets Parking 4-Class")

# Original class IDs:
# 0 Bicycle
# 1 Bus
# 2 Car
# 3 E-Bike
# 4 Flatbed-Truck
# 5 Jeep
# 6 Jeepney
# 7 Motorcycle
# 8 Pickup-Truck
# 9 Trailer-Truck
# 10 Tricycle
# 11 Truck
# 12 Tuk-tuk
# 13 Van

# New class IDs:
# 0 Car
# 1 Motorcycle
# 2 Van
# 3 Other

CLASS_MAPPING = {
    0: 3,
    1: 3,
    2: 0,
    3: 3,
    4: 3,
    5: 3,
    6: 3,
    7: 1,
    8: 3,
    9: 3,
    10: 3,
    11: 3,
    12: 3,
    13: 2
}

SPLITS = ["train", "valid", "test"]

if not SOURCE.exists():
    raise FileNotFoundError(
        f"Source dataset not found: {SOURCE.resolve()}"
    )

if DESTINATION.exists():
    raise FileExistsError(
        f"Destination already exists: {DESTINATION.resolve()}\n"
        "Rename or move it before running this script. "
        "Nothing has been overwritten."
    )

# Validate source folders and annotations before copying
print("Checking original dataset...")

for split in SPLITS:
    image_dir = SOURCE / split / "images"
    label_dir = SOURCE / split / "labels"

    if not image_dir.exists() or not label_dir.exists():
        raise FileNotFoundError(
            f"Missing images or labels folder in {split}"
        )

    images = [
        p for p in image_dir.iterdir()
        if p.is_file()
    ]

    if not images:
        raise RuntimeError(f"No images found in {split}")

    for image_path in images:
        label_path = label_dir / (image_path.stem + ".txt")

        if not label_path.exists():
            raise FileNotFoundError(
                f"Missing label for image: {image_path}"
            )

        for line_number, line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(),
            start=1
        ):
            parts = line.split()

            if len(parts) != 5:
                raise ValueError(
                    f"Invalid annotation: {label_path}, "
                    f"line {line_number}"
                )

            class_id = int(parts[0])

            if class_id not in CLASS_MAPPING:
                raise ValueError(
                    f"Unknown class ID {class_id} in {label_path}"
                )

            # Check bounding box values
            coordinates = [float(value) for value in parts[1:]]

            if not all(0 <= value <= 1 for value in coordinates):
                raise ValueError(
                    f"Invalid normalized coordinates in {label_path}"
                )

print("Source dataset validation passed!")

# Create new dataset
print("\nCreating four-class dataset...")

DESTINATION.mkdir(parents=True)

total_images = 0
class_counts = [0, 0, 0, 0]

for split in SPLITS:

    source_images = SOURCE / split / "images"
    source_labels = SOURCE / split / "labels"

    dest_images = DESTINATION / split / "images"
    dest_labels = DESTINATION / split / "labels"

    dest_images.mkdir(parents=True)
    dest_labels.mkdir(parents=True)

    image_files = [
        p for p in source_images.iterdir()
        if p.is_file()
    ]

    for image_path in image_files:

        # Copy original image
        shutil.copy2(
            image_path,
            dest_images / image_path.name
        )

        # Read and convert annotations
        source_label = source_labels / (image_path.stem + ".txt")
        destination_label = dest_labels / source_label.name

        converted_lines = []

        for line in source_label.read_text(
            encoding="utf-8"
        ).splitlines():

            parts = line.split()

            old_class = int(parts[0])
            new_class = CLASS_MAPPING[old_class]

            # Preserve original bounding box coordinates
            converted_lines.append(
                str(new_class) + " " + " ".join(parts[1:])
            )

            class_counts[new_class] += 1

        destination_label.write_text(
            "\n".join(converted_lines) + (
                "\n" if converted_lines else ""
            ),
            encoding="utf-8"
        )

        total_images += 1

    print(f"{split.upper()} completed: {len(image_files)} images")

# Generate data.yaml
yaml_path = DESTINATION / "data.yaml"
dataset_path = DESTINATION.resolve().as_posix()

yaml_content = f"""path: {dataset_path}
train: train/images
val: valid/images
test: test/images

nc: 4
names:
  0: Car
  1: Motorcycle
  2: Van
  3: Other
"""

yaml_path.write_text(yaml_content, encoding="utf-8")

# Final report
print("\n===================================")
print("FOUR-CLASS DATASET CREATED!")
print("===================================")

print("Total images:", total_images)

print("\nClass distribution:")
print("Car:", class_counts[0])
print("Motorcycle:", class_counts[1])
print("Van:", class_counts[2])
print("Other:", class_counts[3])

print("\nDataset location:")
print(DESTINATION.resolve())

print("\ndata.yaml created successfully!")
