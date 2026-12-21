
from pathlib import Path
import shutil
import yaml
from collections import Counter

BASE = Path(__file__).resolve().parent

SOURCE = BASE / "Vehicle Datasets Parking 4-Class - Expanded DLSU-D"
DEST = BASE / "Vehicle Datasets Parking 3-Class"

# Original expanded dataset:
# 0 = Car
# 1 = Motorcycle
# 2 = Van
# 3 = Other

CLASS_MAPPING = {
    0: 0,  # Car
    1: 1,  # Motorcycle
    2: 2,  # Van
}

SPLITS = ["train", "valid", "test"]

if not SOURCE.exists():
    raise FileNotFoundError(f"Source dataset not found: {SOURCE}")

if DEST.exists():
    raise FileExistsError(
        f"Destination already exists: {DEST}\n"
        "Rename or inspect it before running this script again."
    )

print("Source:", SOURCE)
print("Destination:", DEST)
print("\nCreating 3-class dataset...")

try:
    DEST.mkdir(parents=True)

    total_images = 0
    total_annotations = Counter()

    for split in SPLITS:
        source_images = SOURCE / split / "images"
        source_labels = SOURCE / split / "labels"

        dest_images = DEST / split / "images"
        dest_labels = DEST / split / "labels"

        dest_images.mkdir(parents=True)
        dest_labels.mkdir(parents=True)

        if not source_images.exists() or not source_labels.exists():
            raise FileNotFoundError(
                f"Missing images or labels folder for {split}"
            )

        kept_images = 0
        kept_annotations = Counter()

        for image_path in source_images.iterdir():
            if not image_path.is_file():
                continue

            label_path = source_labels / f"{image_path.stem}.txt"

            if not label_path.exists():
                continue

            new_lines = []

            with label_path.open("r", encoding="utf-8") as file:
                for line in file:
                    parts = line.strip().split()

                    if not parts:
                        continue

                    old_class = int(float(parts[0]))

                    if old_class not in CLASS_MAPPING:
                        continue

                    parts[0] = str(CLASS_MAPPING[old_class])
                    new_lines.append(" ".join(parts))

                    kept_annotations[CLASS_MAPPING[old_class]] += 1

            # Skip images without Car, Motorcycle, or Van.
            if not new_lines:
                continue

            shutil.copy2(
                image_path,
                dest_images / image_path.name
            )

            with (dest_labels / label_path.name).open(
                "w", encoding="utf-8"
            ) as output:
                output.write("\n".join(new_lines) + "\n")

            kept_images += 1

        total_images += kept_images
        total_annotations.update(kept_annotations)

        print(f"\n{split.upper()}")
        print("Images kept:", kept_images)
        print("Annotations:", sum(kept_annotations.values()))
        print("Car:", kept_annotations[0])
        print("Motorcycle:", kept_annotations[1])
        print("Van:", kept_annotations[2])

    data_yaml = {
        "path": DEST.as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 3,
        "names": ["Car", "Motorcycle", "Van"],
    }

    with (DEST / "data.yaml").open(
        "w", encoding="utf-8"
    ) as file:
        yaml.safe_dump(
            data_yaml,
            file,
            sort_keys=False
        )

    print("\n" + "=" * 45)
    print("3-CLASS DATASET CREATED SUCCESSFULLY")
    print("=" * 45)
    print("Total images:", total_images)
    print("Total annotations:", sum(total_annotations.values()))
    print("Car:", total_annotations[0])
    print("Motorcycle:", total_annotations[1])
    print("Van:", total_annotations[2])
    print("Dataset:", DEST)

except Exception:
    print("\nDataset creation failed.")
    print("Check the error before trying again.")
    raise
