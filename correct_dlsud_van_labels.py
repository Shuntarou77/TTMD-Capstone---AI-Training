
from pathlib import Path
import shutil

BASE = Path(__file__).resolve().parent

SOURCE = (
    BASE
    / "Vehicle Datasets Parking 4-Class - Expanded DLSU-D"
)

DESTINATION = (
    BASE
    / "Vehicle Datasets Parking 4-Class - Expanded DLSU-D - Corrected"
)

LABEL_FILENAME = "dlsud_032794.txt"

TARGETS = [
    (
        0.15585648148148148,
        0.15380208333333334,
        0.23187499999999997,
        0.18343749999999998,
    ),
    (
        0.7554456018518518,
        0.31770833333333337,
        0.3572800925925925,
        0.2773958333333334,
    ),
]

TOLERANCE = 0.00001


def main():
    source_label = SOURCE / "train" / "labels" / LABEL_FILENAME

    if not SOURCE.exists():
        raise FileNotFoundError(f"Source not found: {SOURCE}")

    if not source_label.exists():
        raise FileNotFoundError(f"Annotation not found: {source_label}")

    if DESTINATION.exists():
        raise FileExistsError(
            f"Destination already exists. Nothing was overwritten:\n{DESTINATION}"
        )

    print("Creating a separate corrected dataset copy...")
    print("This may take a while because the dataset contains many images.")

    shutil.copytree(SOURCE, DESTINATION)

    # Update the copied YAML path if it contains the original absolute path.
    yaml_path = DESTINATION / "data.yaml"

    if yaml_path.exists():
        yaml_text = yaml_path.read_text(encoding="utf-8")

        yaml_text = yaml_text.replace(
            str(SOURCE).replace("\\", "/"),
            str(DESTINATION).replace("\\", "/"),
        )

        yaml_text = yaml_text.replace(
            str(SOURCE),
            str(DESTINATION),
        )

        yaml_path.write_text(yaml_text, encoding="utf-8")

    # Edit only the copied annotation file.
    label_path = DESTINATION / "train" / "labels" / LABEL_FILENAME
    lines = label_path.read_text().splitlines()

    corrected_lines = []
    corrected_count = 0

    for line in lines:
        parts = line.split()

        if len(parts) == 5 and parts[0] == "2":
            coordinates = tuple(map(float, parts[1:]))

            if any(
                all(abs(a - b) <= TOLERANCE for a, b in zip(coordinates, target))
                for target in TARGETS
            ):
                parts[0] = "3"
                corrected_count += 1
                line = " ".join(parts)

        corrected_lines.append(line)

    if corrected_count != 2:
        raise RuntimeError(
            f"Expected to correct exactly 2 boxes, but corrected {corrected_count}. "
            "Check the copied annotation before proceeding."
        )

    label_path.write_text(
        "\n".join(corrected_lines) + "\n",
        encoding="utf-8",
    )

    print("\nCorrection successful!")
    print("Corrected annotation:", label_path)
    print("Van boxes changed to Other:", corrected_count)

    print("\nFinal annotation:")
    print(label_path.read_text())

    print("\nOriginal dataset remains untouched.")
    print("Original expanded dataset remains untouched.")
    print("Existing trained models remain untouched.")
    print("\nCorrected dataset:", DESTINATION)


if __name__ == "__main__":
    main()
