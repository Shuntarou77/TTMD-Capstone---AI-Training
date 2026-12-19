
from ultralytics import YOLO

# Load the pretrained model
model = YOLO("yolo26n.pt")

# Vehicle classes: car, motorcycle, bus, truck
vehicle_classes = [2, 3, 5, 7]

# Detect vehicles in a video
results = model.predict(
    source="parking_video.mp4",
    classes=vehicle_classes,
    conf=0.40,
    show=True,
    save=True
)

print("Video vehicle detection completed!")
