import logging
from pathlib import Path

import cv2
import numpy as np

from ..utils import _get_parent_dir

logger = logging.getLogger(__name__)

def _get_video_path(video_name: str) -> str:
    parent_dir = _get_parent_dir()
    path = parent_dir / "data" / Path(video_name)
    return str(path)

def resize_frames(frames, size=(960, 540)):
    return [cv2.resize(frame, size) for frame in frames]
    
def load_vid(
        video_name: str, selected_frames: set[int] | None = None,
        max_frames: int | None = None, step: int = 1
        ) -> list[np.ndarray]:
    """Loads a video and returns a list of frames as numpy arrays.

    Args:
        video_name (str): The name of the video file to load.
        selected_frames (set[int] | None, optional): A set of frame indices to select. If None, all frames are selected. Defaults to None.
        max_frames (int | None, optional): The maximum number of frames to load. If None, all frames are loaded. Defaults to None.
        step (int, optional): The step size for selecting frames. Defaults to 1.

    Returns:
        list[np.ndarray]: A list of frames as numpy arrays.
    """
    path = _get_video_path(video_name)
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    logger.info(f"FPS: {fps}")
    logger.debug(f"Path: {path}")

    if selected_frames is not None:
        last = max(selected_frames)
    else:
        last = None if max_frames is None else max_frames - 1

    def keep(i):
        if selected_frames is not None:
            return i in selected_frames
        return i % step == 0

    frames = []
    idx = 0

    while True:
        if last is not None and idx > last:
            break
        if not capture.grab():
            break
        if keep(idx):
            ret, frame = capture.retrieve()
            if not ret:
                break
            frames.append(frame)
        idx += 1

    capture.release()

    h, w, _ = frames[0].shape
    logger.info(f"Loaded {len(frames)} frames from {video_name} with dimensions {w}x{h}")
    return frames

class Display:
    def __init__(self):
        cv2.namedWindow("Live display", cv2.WINDOW_NORMAL)
    
    def update(self, *images) -> None:
        img = np.hstack(images)
        cv2.resizeWindow("Live display", img.shape[1], img.shape[0])
        cv2.imshow("Live display", img)
        cv2.waitKey(1)

    def close(self) -> None:
        cv2.destroyAllWindows()