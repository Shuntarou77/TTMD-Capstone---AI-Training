
from pathlib import Path
import cv2
import random
import math

BASE = Path(__file__).resolve().parent

DATASET = (
    BASE
    / "DLSU-D Vehicle Type Detection.v1-vehicle-class-fit640-rpi-aug3x.yolo26"
)

IMAGE_DIR = DATASET / "train" / "images"
LABEL_DIR = DATASET / "train" / "labels"

OUTPUT_DIR = BASE / "runs" / "dataset_audit"

CLASS_NAMES = {
    0: "Bicycle",
    1: "Electric Bike",
    6: "Motorcycle",
    8: "Public Utility Jeepney",
    12: "Tricycle",
    13: "Van",
}

SAMPLES_PER_CLASS = 12
TILE_WIDTH = 400
TILE_HEIGHT = 280
COLUMNS = 3

random.seed(42)


def get_label_data(label_path):
    objects = []

    if not label_path.exists():
        return objects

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


def create_contact_sheet(class_id, class_name):
    candidates = []

    for label_path in LABEL_DIR.glob("*.txt"):
        objects = get_label_data(label_path)

        if any(obj[0] == class_id for obj in objects):
            image_path = IMAGE_DIR / f"{label_path.stem}.jpg"

            if not image_path.exists():
                for extension in [".png", ".jpeg", ".webp"]:
                    alternative = IMAGE_DIR / (
                        label_path.stem + extension
                    )

                    if alternative.exists():
                        image_path = alternative
                        break

            if image_path.exists():
                candidates.append((image_path, objects))

    if not candidates:
        print(f"No images found for {class_name}")
        return

    selected = random.sample(
        candidates,
        min(SAMPLES_PER_CLASS, len(candidates))
    )

    rows = math.ceil(len(selected) / COLUMNS)

    sheet = 255 * (
        __import__("numpy").ones(
            (rows * TILE_HEIGHT, COLUMNS * TILE_WIDTH, 3),
            dtype="uint8"
        )
    )

    for index, (image_path, objects) in enumerate(selected):
        image = cv2.imread(str(image_path))

        if image is None:
            continue

        original_h, original_w = image.shape[:2]

        scale = min(
            (TILE_WIDTH - 20) / original_w,
            (TILE_HEIGHT - 65) / original_h
        )

        new_w = int(original_w * scale)
        new_h = int(original_h * scale)

        image = cv2.resize(image, (new_w, new_h))

        canvas = 255 * (
            __import__("numpy").ones(
                (TILE_HEIGHT, TILE_WIDTH, 3),
                dtype="uint8"
            )
        )

        x_offset = (TILE_WIDTH - new_w) // 2
        y_offset = 45 + (TILE_HEIGHT - 45 - new_h) // 2

        canvas[
            y_offset:y_offset + new_h,
            x_offset:x_offset + new_w
        ] = image

        for obj_class, x, y, w, h in objects:
            x1 = int((x - w / 2) * original_w * scale) + x_offset
            y1 = int((y - h / 2) * original_h * scale) + y_offset
            x2 = int((x + w / 2) * original_w * scale) + x_offset
            y2 = int((y + h / 2) * original_h * scale) + y_offset

            cv2.rectangle(
                canvas,
                (x1, y1),
                (x2, y2),
                (0, 180, 0),
                2
            )

            label = CLASS_NAMES.get(
                obj_class,
                f"Class {obj_class}"
            )

            cv2.putText(
                canvas,
                label,
                (x1, max(15, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 120, 0),
                1
            )

        cv2.putText(
            canvas,
            f"{class_name} - Sample {index + 1}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            2
        )

        row = index // COLUMNS
        col = index % COLUMNS

        sheet[
            row * TILE_HEIGHT:(row + 1) * TILE_HEIGHT,
            col * TILE_WIDTH:(col + 1) * TILE_WIDTH
        ] = canvas

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"{class_id}_{class_name.replace(' ', '_')}.jpg"

    cv2.imwrite(str(output_path), sheet)

    print(f"Created: {output_path}")
    print(f"Images sampled: {len(selected)}")


def main():
    if not IMAGE_DIR.exists() or not LABEL_DIR.exists():
        raise FileNotFoundError(
            f"DLSU-D training folders not found: {DATASET}"
        )

    print("DLSU-D Dataset Label Audit")
    print("Source:", DATASET)
    print("Output:", OUTPUT_DIR)

    for class_id, class_name in CLASS_NAMES.items():
        print(f"\nInspecting {class_name}...")
        create_contact_sheet(class_id, class_name)

    print("\nAudit complete!")
    print("Check:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
