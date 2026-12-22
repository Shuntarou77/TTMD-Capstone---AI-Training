from pathlib import Path
from ultralytics import YOLO
from PIL import Image, ImageDraw
import math

MODEL = Path(r"C:\Users\jhonr\runs\detect\runs\ttmd_amd\parking_4class_corrected_yolo26n-2\weights\best.pt")
ROOT = Path("Vehicle Datasets Parking 4-Class - Expanded DLSU-D - Corrected")
IMAGES = ROOT / "valid" / "images"
LABELS = ROOT / "valid" / "labels"

model = YOLO(str(MODEL))
candidates = []

print("Checking validation images for possible missing motorcycle labels...")

results = model.predict(
    source=str(IMAGES),
    imgsz=640,
    conf=0.25,
    device=0,
    batch=8,
    stream=True,
    verbose=False
)

for result in results:
    image_path = Path(result.path)
    label_path = LABELS / (image_path.stem + ".txt")

    if not label_path.exists():
        continue

    gt_classes = set()
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts:
            gt_classes.add(int(float(parts[0])))

    predicted_motorcycle = any(
        int(box.cls[0]) == 1 for box in result.boxes
    )

    if predicted_motorcycle and 1 not in gt_classes:
        candidates.append((image_path.name, result.plot()))

    if len(candidates) >= 20:
        break

print(f"\nCandidates found: {len(candidates)}")

if candidates:
    thumb_w, thumb_h = 480, 300
    cols = 2
    rows = math.ceil(len(candidates) / cols)

    sheet = Image.new("RGB", (cols * thumb_w, rows * (thumb_h + 30)), "white")
    draw = ImageDraw.Draw(sheet)

    for i, (name, image) in enumerate(candidates):
        img = Image.fromarray(image[:, :, ::-1])
        img.thumbnail((thumb_w, thumb_h))

        x = (i % cols) * thumb_w
        y = (i // cols) * (thumb_h + 30)

        sheet.paste(img, (x, y + 30))
        draw.text((x + 5, y + 5), name, fill="black")

    output = Path("runs/annotation_check/motorcycle_candidates.jpg")
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=95)

    print(f"Contact sheet saved to: {output.resolve()}")
else:
    print("No candidates found at confidence 0.25.")
