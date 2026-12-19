
from ultralytics import YOLO

def main():
    model = YOLO("runs/ph_vehicle_yolo26n/weights/best.pt")

    print("Evaluating Philippine vehicle detection model...")

    results = model.val(
        data="Vehicle Detection PH.split/data.yaml",
        split="test",
        imgsz=640,
        batch=4,
        device=0,
        workers=0
    )

    print("\nEVALUATION COMPLETED!")
    print("Precision:", results.box.mp)
    print("Recall:", results.box.mr)
    print("mAP50:", results.box.map50)
    print("mAP50-95:", results.box.map)

if __name__ == "__main__":
    main()
