import cv2
import numpy as np
from .utils import resize_gray_f32
from ..config import CYLINDER_FOCAL


def cylindrical_maps_lookup_tables(w_img, h_img, f) -> tuple[np.ndarray, np.ndarray]:
    """Project image plane onto a cylinder of radius f. Return map of
    coordinate to read on the image plane given coordinates on the cylinder."""
    cx, cy = w_img // 2, h_img // 2
    cols, rows = np.meshgrid(
        np.arange(w_img, dtype=np.float32), np.arange(h_img, dtype=np.float32)
    )
    theta = (cols - cx) / f  # angle of the pixel on the cylinder
    y = rows - cy  # height of the pixel on the cylinder
    map_x = f * np.tan(theta) + cx  # x to read in the flat image
    map_y = y / np.cos(theta) + cy  # y to read in the flat image
    return map_x, map_y


def cylinder_setup(h_img, w_img):
    """Warp function and valid-pixel mask (0/255) of a cylindrically projected frame."""
    f = CYLINDER_FOCAL * w_img
    # get corresponding flat image coordinates
    mx, my = cylindrical_maps_lookup_tables(w_img, h_img, f)

    # optimized representation for remap
    m1, m2 = cv2.convertMaps(mx, my, cv2.CV_16SC2)
    warp = lambda im: cv2.remap(im, m1, m2, cv2.INTER_LINEAR)

    # binary mask
    frame_mask = cv2.remap(
        np.full((h_img, w_img), 255, np.uint8), mx, my, cv2.INTER_NEAREST
    )
    # apply some margins to the mask to avoid too mush deformation at the borders
    inner = cv2.erode(
        frame_mask,
        np.ones((15, 15), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warp, inner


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
