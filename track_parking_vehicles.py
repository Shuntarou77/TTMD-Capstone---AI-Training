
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

    OUTPUT_DIR = BASE / "runs" / "video_tracking"

    # Check required files
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("AMD GPU not detected!")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Model:", MODEL_PATH)
    print("Video:", VIDEO_PATH)

    print("\nStarting ByteTrack vehicle tracking...")
    print("Classes: Car, Motorcycle, Van")

    model = YOLO(str(MODEL_PATH))

    results = model.track(
        source=str(VIDEO_PATH),
        tracker="bytetrack.yaml",
        imgsz=640,
        conf=0.25,
        device=0,
        persist=True,
        stream=True,
        save=True,
        show=False,
        project=str(OUTPUT_DIR),
        name="parking_3class_bytetrack",
        exist_ok=True,
        verbose=False,
    )

    frame_count = 0
    tracked_frames = 0

    for result in results:
        frame_count += 1

        if result.boxes is not None:
            if result.boxes.id is not None:
                tracked_frames += 1

        if frame_count % 300 == 0:
            print(
                f"Processed {frame_count} frames | "
                f"Frames with tracked IDs: {tracked_frames}"
            )

    print("\n===== TRACKING COMPLETE =====")
    print("Total processed frames:", frame_count)
    print("Frames with tracked IDs:", tracked_frames)

    print(
        "Output folder:",
        OUTPUT_DIR / "parking_3class_bytetrack"
    )


if __name__ == "__main__":
    main()
