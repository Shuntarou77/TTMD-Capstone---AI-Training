
from pathlib import Path
import shutil
import yaml

SOURCE = Path("Vehicle Datasets Combined")
OUTPUT = Path("Vehicle Datasets Combined - Fixed")

SPLITS = ["train", "valid", "test"]

def convert_label_file(source_file, output_file):
    converted = 0
    skipped = 0

    output_lines = []

    for line_number, line in enumerate(
        source_file.read_text().splitlines(), start=1
    ):
        parts = line.strip().split()

        if not parts:
            continue

        try:
            class_id = int(parts[0])
            coords = [float(value) for value in parts[1:]]
        except ValueError:
            print(f"Invalid values: {source_file.name}, line {line_number}")
            skipped += 1
            continue

        # Already a standard YOLO bounding box
        if len(coords) == 4:
            x, y, w, h = coords

        # YOLO segmentation polygon
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            xs = coords[0::2]
            ys = coords[1::2]

            x_min = min(xs)
            x_max = max(xs)
            y_min = min(ys)
            y_max = max(ys)

            x = (x_min + x_max) / 2
            y = (y_min + y_max) / 2
            w = x_max - x_min
            h = y_max - y_min

        else:
            print(f"Unsupported format: {source_file.name}, line {line_number}")
            skipped += 1
            continue

        # Validate converted bounding box
        if not (
            0 <= x <= 1 and
            0 <= y <= 1 and
            0 < w <= 1 and
            0 < h <= 1
        ):
            print(f"Invalid coordinates: {source_file.name}, line {line_number}")
            skipped += 1
            continue

        output_lines.append(
            f"{class_id} {x:.8f} {y:.8f} {w:.8f} {h:.8f}"
        )
        converted += 1

    output_file.write_text(
        "\n".join(output_lines) + ("\n" if output_lines else "")
    )

    return converted, skipped


def main():
    print("CONVERTING DATASET TO YOLO BOUNDING BOX FORMAT")
    print("=" * 50)

    if OUTPUT.exists():
        print(f"Output folder already exists: {OUTPUT}")
        print("Rename or remove that folder before running again.")
        return

    shutil.copytree(SOURCE, OUTPUT)

    total_converted = 0
    total_skipped = 0

    for split in SPLITS:
        label_folder = OUTPUT / split / "labels"

        for label_file in label_folder.glob("*.txt"):
            converted, skipped = convert_label_file(
                label_file,
                label_file
            )

            total_converted += converted
            total_skipped += skipped

        print(f"{split.upper()} conversion completed.")

    print("=" * 50)
    print(f"Annotations converted: {total_converted}")
    print(f"Annotations skipped: {total_skipped}")
    print(f"Fixed dataset: {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
