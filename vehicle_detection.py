
from ultralytics import YOLO

# Load the pretrained YOLO26 Nano model
model = YOLO("yolo26n.pt")

# Vehicle classes in the COCO dataset
vehicle_classes = [2, 3, 5, 7]

# Run detection on the sample image
results = model.predict(
    source="bus.jpg",
    classes=vehicle_classes,
    conf=0.40,
    show=True,
    save=True
)

print("Vehicle detection completed!")
