
import cv2
from pathlib import Path

video_folder = Path("test_videos")

videos = list(video_folder.glob("*.mp4"))

if not videos:
    print("No MP4 video found!")
    raise SystemExit

video = videos[0]

print("Testing:", video.name)

cap = cv2.VideoCapture(str(video))

print("Video opened:", cap.isOpened())
print("FPS:", cap.get(cv2.CAP_PROP_FPS))
print("Frame count:", cap.get(cv2.CAP_PROP_FRAME_COUNT))
print("Resolution:",
      int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
      "x",
      int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

success, frame = cap.read()

if success:
    print("SUCCESS: First frame read successfully!")
else:
    print("ERROR: Cannot read the first frame.")

cap.release()
