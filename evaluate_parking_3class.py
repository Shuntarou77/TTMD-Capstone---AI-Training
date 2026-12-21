
from ultralytics import YOLO
from pathlib import Path
import torch


def main():
    BASE = Path(__file__).resolve().parent

    MODEL_PATH = (
        BASE / "runs" / "ttmd_amd"
        / "parking_3class_yolo26n-7"
        / "weights" / "best.pt"
    )

    DATASET_YAML = (
        BASE / "Vehicle Datasets Parking 3-Class"
        / "data.yaml"
    )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not DATASET_YAML.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_YAML}")

    if not torch.cuda.is_available():
        raise RuntimeError("AMD GPU not detected!")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Model:", MODEL_PATH)
    print("Dataset:", DATASET_YAML)
    print("\nEvaluating on the TEST split...")

    model = YOLO(str(MODEL_PATH))

    results = model.val(
        data=str(DATASET_YAML),
        split="test",
        imgsz=640,
        batch=4,
        workers=0,
        device=0,
        plots=True,
        project=str(BASE / "runs" / "evaluations"),
        name="parking_3class_test",
        exist_ok=True,
    )

    print("\n===== TEST RESULTS =====")
    print("Precision:", results.box.mp)
    print("Recall:", results.box.mr)
    print("mAP50:", results.box.map50)
    print("mAP50-95:", results.box.map)

    print("\nPer-class mAP50:")
    for name, score in zip(
        model.names.values(),
        results.box.ap50
    ):
        print(f"{name}: {score:.4f}")

    print("\nEvaluation complete!")
    print("Results saved at:", results.save_dir)


if __name__ == "__main__":
    main()
