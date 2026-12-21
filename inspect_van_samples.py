
from pathlib import Path
import random

BASE = Path(__file__).resolve().parent

DATASET = (
    BASE
    / "DLSU-D Vehicle Type Detection.v1-vehicle-class-fit640-rpi-aug3x.yolo26"
)

IMAGE_DIR = DATASET / "train" / "images"
LABEL_DIR = DATASET / "train" / "labels"

CLASS_NAMES = {
    0: "Bicycle",
    1: "Electric Bike",
    2: "Hatchback",
    3: "Large Bus",
    4: "Light Goods Vehicle",
    5: "Medium Goods Vehicle",
    6: "Motorcycle",
    7: "Pickup Truck",
    8: "Public Utility Jeepney",
    9: "Sedan",
    10: "Small Bus",
    11: "Sports Utility Vehicle",
    12: "Tricycle",
    13: "Van",
}

random.seed(42)


def get_objects(label_path):
    objects = []

    for line in label_path.read_text().splitlines():
        parts = line.split()

        if len(parts) != 5:
            continue

        try:
            class_id = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:])
            objects.append((class_id, x, y, w, h))
        except ValueError:
            continue

    return objects


def main():
    if not IMAGE_DIR.exists() or not LABEL_DIR.exists():
        raise FileNotFoundError("DLSU-D dataset folders not found.")

    selected_vans = None

    # Reproduce the original audit's random selection order.
    for class_id in [0, 1, 6, 8, 12, 13]:
        candidates = []

        for label_path in LABEL_DIR.glob("*.txt"):
            objects = get_objects(label_path)

            if any(obj[0] == class_id for obj in objects):
                candidates.append(label_path)

        selected = random.sample(
            candidates,
            min(12, len(candidates))
        )

        if class_id == 13:
            selected_vans = selected

    if not selected_vans:
        raise RuntimeError("Could not reproduce Van samples.")

    OUTPUT_DIR = BASE / "runs" / "van_annotation_inspection"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for sample_number in [2, 11]:
        label_path = selected_vans[sample_number - 1]
        image_stem = label_path.stem

        image_path = None

        for extension in [".jpg", ".png", ".jpeg", ".webp"]:
            candidate = IMAGE_DIR / (image_stem + extension)

            if candidate.exists():
                image_path = candidate
                break

        print("\n" + "=" * 55)
        print(f"VAN SAMPLE {sample_number}")
        print("Image:", image_path)
        print("Label:", label_path)

        print("\nAll annotations:")

        for class_id, x, y, w, h in get_objects(label_path):
            name = CLASS_NAMES.get(class_id, "Unknown")

            print(
                f"{name}: "
                f"class={class_id}, "
                f"x={x:.4f}, y={y:.4f}, "
                f"width={w:.4f}, height={h:.4f}"
            )

        if image_path:
            import shutil
            shutil.copy2(
                image_path,
                OUTPUT_DIR / f"van_sample_{sample_number}{image_path.suffix}"
            )

        shutil.copy2(
            label_path,
            OUTPUT_DIR / f"van_sample_{sample_number}.txt"
        )

    print("\nInspection files saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
