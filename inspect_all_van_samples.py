
from pathlib import Path
import cv2
import random

BASE = Path(__file__).resolve().parent

DATASET = (
    BASE
    / "DLSU-D Vehicle Type Detection.v1-vehicle-class-fit640-rpi-aug3x.yolo26"
)

IMAGE_DIR = DATASET / "train" / "images"
LABEL_DIR = DATASET / "train" / "labels"

OUTPUT_DIR = BASE / "runs" / "van_annotation_inspection" / "all_samples"

CLASS_NAMES = {
    0: "Bicycle",
    1: "Electric Bike",
    2: "Hatchback",
    3: "Large Bus",
    4: "Light Goods Vehicle",
    5: "Medium Goods Vehicle",
    6: "Motorcycle",
    7: "Pickup Truck",
    8: "Jeepney",
    9: "Sedan",
    10: "Small Bus",
    11: "SUV",
    12: "Tricycle",
    13: "Van",
}

CLASS_COLORS = {
    0: (255, 150, 0),
    1: (255, 200, 0),
    6: (0, 200, 255),
    8: (255, 0, 200),
    12: (0, 200, 0),
    13: (0, 0, 255),
}

def read_labels(path):
    objects = []

    for line in path.read_text().splitlines():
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


def find_image(stem):
    for extension in [".jpg", ".png", ".jpeg", ".webp"]:
        path = IMAGE_DIR / f"{stem}{extension}"

        if path.exists():
            return path

    return None


def main():
    if not IMAGE_DIR.exists() or not LABEL_DIR.exists():
        raise FileNotFoundError("DLSU-D dataset folders not found.")

    random.seed(42)

    # Reproduce the original audit's sample selection.
    for class_id in [0, 1, 6, 8, 12, 13]:
        candidates = []

        for label_path in LABEL_DIR.glob("*.txt"):
            objects = read_labels(label_path)

            if any(obj[0] == class_id for obj in objects):
                candidates.append(label_path)

        selected = random.sample(
            candidates,
            min(12, len(candidates))
        )

        if class_id == 13:
            van_samples = selected

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for index, label_path in enumerate(van_samples, start=1):
        image_path = find_image(label_path.stem)

        if image_path is None:
            print("Image missing:", label_path.stem)
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        height, width = image.shape[:2]
        objects = read_labels(label_path)

        for class_id, x, y, w, h in objects:
            x1 = int((x - w / 2) * width)
            y1 = int((y - h / 2) * height)
            x2 = int((x + w / 2) * width)
            y2 = int((y + h / 2) * height)

            color = CLASS_COLORS.get(class_id, (255, 255, 255))
            name = CLASS_NAMES.get(class_id, f"Class {class_id}")

            cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)

            text_y = max(25, y1 - 8)

            cv2.putText(
                image,
                name,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

        output_image = OUTPUT_DIR / f"van_sample_{index:02d}.jpg"
        output_label = OUTPUT_DIR / f"van_sample_{index:02d}.txt"

        cv2.imwrite(str(output_image), image)
        output_label.write_text(label_path.read_text())

        print(f"Sample {index}: {output_image}")
        print("  Original filename:", image_path.name)
        print("  Annotations:")

        for class_id, x, y, w, h in objects:
            print("   ", CLASS_NAMES.get(class_id, class_id))

    print("\nInspection complete!")
    print("Output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
