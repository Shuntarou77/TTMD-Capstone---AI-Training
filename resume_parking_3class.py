
from ultralytics import YOLO
from pathlib import Path
import torch
import multiprocessing


def main():
    BASE = Path(__file__).resolve().parent

    CHECKPOINT = (
        BASE
        / "runs"
        / "ttmd_amd"
        / "parking_3class_yolo26n-7"
        / "weights"
        / "last.pt"
    )

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    if not torch.cuda.is_available():
        raise RuntimeError("AMD GPU not detected!")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Checkpoint:", CHECKPOINT)
    print("\nGaming-friendly training settings:")
    print("Batch size: 4")
    print("Image size: 512")
    print("Workers: 0")

    model = YOLO(str(CHECKPOINT))

    results = model.train(
        resume=True,

        # Reduced workload
        batch=4,
        imgsz=512,
        workers=0,

        # Keep GPU training enabled
        device=0,
    )

    print("\nTraining finished!")
    print("Results saved at:", results.save_dir)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
