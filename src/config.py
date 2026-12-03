import time

DEFAULT_VIDEO_NAME = "group_1_phase3_pan_dynamic_outdoor.mp4"
DEFAULT_SEGMENTATION_METHOD = "DIFF"
DEFAULT_PANO_METHOD = "SIRAN"
DEFAULT_SIZE = (920, 540)
DEFAULT_HEADLESS = False
DEFAULT_OUTPUT_NAME = str(time.strftime("%Y-%m-%d_%H-%M-%S"))
SEGMENTATION_SCALE = 4  # phase 3 segments a canvas of size /SEGMENTATION_SCALE
CYLINDER_FOCAL = 0.85  # focal / image width, best translation fit on the videos
INLIERS_RATIO = 0.5  # minimum ratio of inliers w.r.t. number of features
