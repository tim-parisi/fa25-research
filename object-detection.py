from asyncio.windows_utils import pipe
import cv2
import pyrealsense2 as rs
import numpy as np
import signal
import argparse

# For running inference on the TF-Hub module.
import ultralytics

# For downloading the image.
import matplotlib.pyplot as plt
import tempfile
from six.moves.urllib.request import urlopen
from six import BytesIO

# For drawing onto the image.
import numpy as np
from PIL import Image
from PIL import ImageColor
from PIL import ImageDraw
from PIL import ImageFont
from PIL import ImageOps

# For measuring the inference time.
import time

parser = argparse.ArgumentParser()
parser.add_argument('--depth', action='store_true', help='Enable depth stream')
args = parser.parse_args()
signal.signal(signal.SIGINT, signal.SIG_DFL)

model = ultralytics.YOLO("yolov8n.pt")  # small model for speed

def start_realsense(width=640, height=480, fps=30):
  # Configure depth and color streams
  pipe = rs.pipeline()
  cfg = rs.config()

  cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
  cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
  profile = pipe.start(cfg)
  
  align_to = rs.stream.color
  align = rs.align(align_to)
  return pipe, align

pipe, align = start_realsense()

try:
  while True:
    frames = pipe.wait_for_frames()
    aligned_frames = align.process(frames)

    depth_frame = aligned_frames.get_depth_frame()
    color_frame = aligned_frames.get_color_frame()

    depth_image = np.asanyarray(depth_frame.get_data())
    color_image = np.asanyarray(color_frame.get_data())
    # Run YOLO object detection
    results = model(color_image)[0]

    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls]

        # Compute object distance using center pixel
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        depth_value = depth_image[cy, cx]  # depth in millimeters
        distance_m = depth_value / 1000.0

        # Draw bounding box
        cv2.rectangle(color_image, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(
            color_image,
            f"{label} {distance_m:.2f}m",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0,255,0),
            2
        )

    cv2.imshow("RGB-D Detection", color_image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

finally:
  pipe.stop()
  cv2.destroyAllWindows()