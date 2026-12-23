
import cv2
import json
from pathlib import Path

VIDEO_PATH = Path(
    r"test_videos\BLK-HDPTZ12 Security Camera Parkng Lot Surveillance Video.mp4"
)

CONFIG_PATH = Path("config/parking_zones.json")

points = []
display_frame = None


def mouse_callback(event, x, y, flags, param):
    global points, display_frame

    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"Point {len(points)}: ({x}, {y})")

    elif event == cv2.EVENT_RBUTTONDOWN:
        if points:
            removed = points.pop()
            print("Removed point:", removed)


def main():
    global points, display_frame

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {VIDEO_PATH}")

    # Read a frame from the video
    success, frame = cap.read()
    cap.release()

    if not success:
        raise RuntimeError("Could not read a video frame.")

    display_frame = frame.copy()

    window_name = "Parking Zone Drawing"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, mouse_callback)

    print("\n===== PARKING ZONE DRAWING =====")
    print("LEFT CLICK  - Add polygon corner")
    print("RIGHT CLICK - Undo last corner")
    print("S           - Save zone")
    print("R           - Reset points")
    print("Q           - Quit")
    print("\nClick at least 3 corners around the parking area.")

    while True:
        preview = display_frame.copy()

        # Draw polygon points and connecting lines
        for i, point in enumerate(points):
            cv2.circle(preview, point, 6, (0, 255, 255), -1)

            if i > 0:
                cv2.line(
                    preview,
                    points[i - 1],
                    point,
                    (0, 255, 255),
                    2
                )

        # Close polygon preview
        if len(points) >= 3:
            cv2.line(
                preview,
                points[-1],
                points[0],
                (0, 255, 0),
                2
            )

            overlay = preview.copy()
            cv2.fillPoly(
                overlay,
                [__import__("numpy").array(points, dtype="int32")],
                (0, 255, 0)
            )
            preview = cv2.addWeighted(
                overlay, 0.20, preview, 0.80, 0
            )

        cv2.imshow(window_name, preview)

        key = cv2.waitKey(20) & 0xFF

        if key == ord("s"):
            if len(points) < 3:
                print("You need at least 3 points.")
                continue

            CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)

            config = {
                "cameras": [
                    {
                        "camera_id": "parking_camera_01",
                        "camera_name": "Parking Lot Camera",
                        "zones": [
                            {
                                "zone_id": "parking_zone_01",
                                "zone_name": "Parking Area",
                                "zone_type": "parking_allowed",
                                "allowed_classes": [
                                    "Car",
                                    "Motorcycle",
                                    "Van"
                                ],
                                "polygon": [
                                    list(point) for point in points
                                ],
                                "max_parking_duration_seconds": None
                            }
                        ]
                    }
                ]
            }

            with open(CONFIG_PATH, "w", encoding="utf-8") as file:
                json.dump(config, file, indent=4)

            print("\n[SUCCESS] Parking zone saved!")
            print("File:", CONFIG_PATH)
            break

        elif key == ord("r"):
            points.clear()
            print("Points reset.")

        elif key == ord("q"):
            print("Drawing cancelled.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
