import cv2
import numpy as np
from ..utils import resize_gray_f32


def window(pos, ox, oy, w_img, h_img, W, H):
    """
    Return canvas position given relative position to initial frame,
    the slice taken by this frame on the canvas,
    fractional sub pixel alignement,
    None if frame outside of canvas
    """
    px, py = ox + pos[0], oy + pos[1]
    ix, iy = int(np.floor(px)), int(np.floor(py))
    if ix < 0 or iy < 0 or ix + w_img > W or iy + h_img > H:
        return None
    return (
        ix,
        iy,
        (slice(iy, iy + h_img), slice(ix, ix + w_img)),
        (px - ix, py - iy),  # keep fractional sub pixel info from phaseCorrelate
    )


class TrackState:
    def __init__(self):
        # correction between tracker and canvas (updated by canvas)
        self.offset = np.zeros(2, dtype=np.float64)


def track(frames, warp, state, scale=2, min_resp=0.1, spacing=0.1):
    w_img = frames[0].shape[1]
    img = warp(frames[0])
    key_gray = resize_gray_f32(img, scale)
    key_pos = np.zeros(2)

    # the hann function is 1 at the center and 0 at the boundaries
    # needed for the Fourier transform to remove edge effects
    hann = cv2.createHanningWindow(key_gray.shape[::-1], cv2.CV_32F)

    # yield keyword return and restart here, don't need to store anything
    # perfect for incremental algorithm, frame by frame
    yield 0, img, key_pos + state.offset, True

    for idx, frame in enumerate(frames[1:], start=1):
        img = warp(frame)
        gray = resize_gray_f32(img, scale)

        # compare to the last key frame not the direct previous one
        # this avoid errors to sum up
        # returns sub pixel information, i.e., floating translation
        (sx, sy), resp = cv2.phaseCorrelate(key_gray, gray, hann)
        if resp < min_resp:
            continue  # unreliable: retry next frame against the same key

        pos_tracker = key_pos - np.array([sx, sy]) * scale
        # apply feedback from canvas phaseCorrelate
        pos_canvas = pos_tracker + state.offset

        # update key frames when becomes too far from current pos
        # with spacing = 0.1, key updates when less than 90% overlapping
        is_key = np.linalg.norm(pos_tracker - key_pos) >= spacing * w_img

        yield idx, img, pos_canvas, is_key

        if is_key:
            key_gray = gray
            key_pos = pos_tracker
