import cv2
import pyrealsense2 as rs
import numpy as np
import signal
import argparse
from sklearn.cluster import spectral_clustering
from sklearn.datasets import make_blobs

parser = argparse.ArgumentParser()
parser.add_argument('--depth', action='store_true', help='Enable depth stream')
parser.add_argument('--background-removal', action='store_true', help='Enable background removal')
args = parser.parse_args()
signal.signal(signal.SIGINT, signal.SIG_DFL)

# Background Removal Model
print("Background removal model loading...")
fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)
# Configure depth and color streams
pipe = rs.pipeline()
cfg = rs.config()

cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

profile = pipe.start(cfg)
print("RealSense camera starting...")
while True:
  frames = pipe.wait_for_frames()
  depth_frame = frames.get_depth_frame()
  color_frame = frames.get_color_frame()
  depth_image = np.asanyarray(depth_frame.get_data())
  color_image = np.asanyarray(color_frame.get_data())
  depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.5), cv2.COLORMAP_JET)
  
  point_x, point_y = 320, 240
  distance = depth_image[point_y, point_x] * depth_frame.get_units()

  fgmask = fgbg.apply(color_image)

  cv2.circle(color_image, (point_x, point_y), 8, (0, 255, 0), -1)
  cv2.putText(color_image, f"{distance:.2f}m", (point_x + 10, point_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
  
  if(args.background_removal):
    cv2.imshow('rgb', fgmask)
  else:
    cv2.imshow('rgb', color_image)
  if(args.depth):
    cv2.imshow('depth', depth_colormap)

  key = cv2.waitKey(1)
  if key == ord('q'):
    cv2.destroyAllWindows()
    break