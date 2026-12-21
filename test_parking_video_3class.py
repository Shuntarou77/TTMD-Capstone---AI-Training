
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

    VIDEO_PATH = (
        BASE / "test_videos"
        / "Crazy Traffic in Manila Philippines.mp4"
    )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    if not torch.cuda.is_available():
        raise RuntimeError("AMD GPU not detected!")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Model:", MODEL_PATH)
    print("Video:", VIDEO_PATH)
    print("\nStarting 3-class video testing...")

    model = YOLO(str(MODEL_PATH))

    results = model.predict(
        source=str(VIDEO_PATH),
        imgsz=640,
        conf=0.25,
        device=0,
        save=True,
        show=False,
        project=str(BASE / "runs" / "video_tests"),
        name="crazy_traffic_3class",
        verbose=True,
    )

    print("\nVideo testing finished!")
    print("Output folder:")
    print(results[0].save_dir)


if __name__ == "__main__":
    main()
