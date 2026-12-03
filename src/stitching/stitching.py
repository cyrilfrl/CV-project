import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

from ..config import CYLINDER_FOCAL, SEGMENTATION_SCALE


def _kernel(size):
    return np.ones((size, size), np.uint8)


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


def get_diapo_dims(w_img, h_img) -> tuple[int, int]:
    """Return width and height of the diaporama based on the size of one image"""
    focal = CYLINDER_FOCAL * w_img  # focal length in pixels
    pano_w = int(2 * np.pi * focal)  # 180 degrees
    pano_h = int(1.5 * h_img)  # vertical oscillations
    return pano_w, pano_h


def get_tiny_diapo_dims(w_img, h_img) -> tuple[int, int]:
    return w_img // SEGMENTATION_SCALE, h_img // SEGMENTATION_SCALE


def get_tracking_dims(w_img, h_img, tracking_scale) -> tuple[int, int]:
    return w_img // tracking_scale, h_img // tracking_scale


def crop_pano(img, direction="both"):
    """Remove the rows / columns that are fully black, keep the others."""
    if direction in ("vertical", "both"):
        rows = []
        for r in range(img.shape[0]):
            if img[r].max() > 0:  # at least one non-black pixel in this row
                rows.append(r)
        img = img[rows]

    if direction in ("horizontal", "both"):
        cols = []
        for c in range(img.shape[1]):
            if img[:, c].max() > 0:  # at least one non-black pixel in this column
                cols.append(c)
        img = img[:, cols]

    return img
