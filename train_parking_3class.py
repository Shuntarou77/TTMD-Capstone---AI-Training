from ultralytics import YOLO

model = YOLO("C:\\Users\\jhonr\\OneDrive\\Documents\\QCU\\Capstone\\AI Training\\runs\\ttmd_amd\\parking_3class_yolo26n-3\\weights\\last.pt")

from ultralytics import YOLO
from pathlib import Path
import torch
import multiprocessing


def main():
    BASE = Path(__file__).resolve().parent

    DATASET_YAML = (
        BASE / "Vehicle Datasets Parking 3-Class" / "data.yaml"
    )

    if not DATASET_YAML.exists():
        raise FileNotFoundError(DATASET_YAML)

    if not torch.cuda.is_available():
        raise RuntimeError("AMD GPU not detected!")

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Dataset:", DATASET_YAML)

    model = YOLO("yolo26n.pt")

    results = model.train(
        data=str(DATASET_YAML),
        epochs=40,
        imgsz=640,
        batch=22,
        workers=2,
        patience=10,
        device=0,
        amp=False,
        project=str(BASE / "runs" / "ttmd_amd"),
        name="parking_3class_yolo26n",
        plots=True,
        save=True,
        verbose=True,
    )

    print("\nTraining finished!")
    print("Results saved at:", results.save_dir)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
