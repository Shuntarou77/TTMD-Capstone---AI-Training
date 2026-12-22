
import os
import csv
import math
from PIL import Image, ImageDraw, ImageFont

# Paths
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIT_DIR = os.path.join(PROJECT_DIR, "runs", "van_audit_report")
CSV_PATH = os.path.join(AUDIT_DIR, "van_audit.csv")
OUTPUT_DIR = os.path.join(AUDIT_DIR, "contact_sheets")

# Contact sheet settings
COLUMNS = 10
ROWS = 10
CELL_WIDTH = 180
CELL_HEIGHT = 150
IMAGE_WIDTH = 170
IMAGE_HEIGHT = 115

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load crop records
with open(CSV_PATH, "r", newline="", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)
    records = list(reader)

print(f"Loaded {len(records)} crop records.")

# Font
try:
    font = ImageFont.truetype("arial.ttf", 12)
except OSError:
    font = ImageFont.load_default()

per_sheet = COLUMNS * ROWS
total_sheets = math.ceil(len(records) / per_sheet)

for sheet_index in range(total_sheets):
    start = sheet_index * per_sheet
    batch = records[start:start + per_sheet]

    sheet = Image.new(
        "RGB",
        (COLUMNS * CELL_WIDTH, ROWS * CELL_HEIGHT),
        "white"
    )
    draw = ImageDraw.Draw(sheet)

    for index, record in enumerate(batch):
        crop_name = record["crop"]
        crop_path = os.path.join(AUDIT_DIR, crop_name)

        x = (index % COLUMNS) * CELL_WIDTH
        y = (index // COLUMNS) * CELL_HEIGHT

        try:
            image = Image.open(crop_path).convert("RGB")
            image.thumbnail((IMAGE_WIDTH, IMAGE_HEIGHT))

            image_x = x + (CELL_WIDTH - image.width) // 2
            image_y = y + 3

            sheet.paste(image, (image_x, image_y))

            # Display crop filename
            label = crop_name
            draw.text(
                (x + 4, y + IMAGE_HEIGHT + 8),
                label[:25],
                fill="black",
                font=font
            )

            draw.text(
                (x + 4, y + IMAGE_HEIGHT + 25),
                f"#{start + index + 1}",
                fill="blue",
                font=font
            )

        except Exception as error:
            draw.text(
                (x + 5, y + 10),
                f"ERROR: {crop_name[:15]}",
                fill="red",
                font=font
            )

    output_path = os.path.join(
        OUTPUT_DIR,
        f"van_contact_sheet_{sheet_index + 1:02d}.jpg"
    )

    sheet.save(output_path, quality=90)

    print(f"Created: {output_path}")

print("\nContact sheet generation complete!")
print(f"Total sheets: {total_sheets}")
print(f"Output folder: {OUTPUT_DIR}")
