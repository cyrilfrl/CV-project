import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

from ..config import CYLINDER_FOCAL, SEGMENTATION_SCALE
from ..tracking.tracking import SiftTracker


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


def stitch(frames, tracking_scale=1):
    """Panorama of the frames, placed like in phase 3 (cylinder + SIFT shifts), without segmentation.
    Each new frame is pasted over the previous ones."""
    # map images onto a cylinder: turning the phone becomes a shift
    h_img, w_img, _ = frames[0].shape
    f = CYLINDER_FOCAL * w_img
    map_x, map_y = cylindrical_maps_lookup_tables(w_img, h_img, f)
    frames = [
        cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR) for frame in frames
    ]  # INTER_LINEAR: the map positions are not integers
    frame_mask = cv2.remap(
        np.full((h_img, w_img), 255, dtype=np.uint8), map_x, map_y, cv2.INTER_NEAREST
    )  # INTER_NEAREST: no blur in the mask
    inner_frame_mask = cv2.erode(
        frame_mask, _kernel(15), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )  # outer black pixel remove

    # empty canvas
    pano_w, pano_h = get_diapo_dims(w_img, h_img)
    logger.info(f"Canvas size: [{pano_w}, {pano_h}]")
    panorama = np.zeros((pano_h, pano_w, 3), dtype=np.uint8)

    # place frame 0 in the middle of the canvas
    T_offset = np.array(
        [[1, 0, (pano_w - w_img) // 2], [0, 1, (pano_h - h_img) // 2], [0, 0, 1]],
        dtype=np.float64,
    )

    # feature tracking setup
    track_w, track_h = get_tracking_dims(w_img, h_img, tracking_scale)
    S_track = np.array(
        [
            [1.0 / tracking_scale, 0.0, 0.0],
            [0.0, 1.0 / tracking_scale, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    S_track_inv = np.linalg.inv(S_track)
    track_mask = cv2.resize(
        frame_mask, (track_w, track_h), interpolation=cv2.INTER_NEAREST
    )
    tracker = SiftTracker(
        tracking_dims=(track_w, track_h),
        nfeatures=4000,
        mask=track_mask,
        approximate=False,
    )
    features_prev = tracker.track_features(
        frames[0]
    )  # to be matched with the next frame, starting condition

    H_prev = np.eye(3)  # homography of the previous frame, reference frame no offset

    for idx, frame in enumerate(frames):
        logger.info(f"Stitching frame {idx + 1}/{len(frames)}")

        # tracking (chain the homographies)
        if idx > 0:
            features_cur = tracker.track_features(frame)
            shift, inliers = tracker.match_shift(
                features_cur, features_prev
            )  # x_prev = x_cur + shift
            # unreliable features found, skip this frame, the next one is matched to the last good one
            if shift is None or inliers < 12:
                logger.warning(f"Frame {idx + 1}: unreliable shift, skipped")
                continue

            H_step = np.array(
                [[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1]], dtype=np.float64
            )

            # reduce, shift, grow back to full size, shift relative to the previous frame
            H_prev = H_prev @ S_track_inv @ H_step @ S_track
            features_prev = features_cur

        # warp the current frame onto the whole canvas
        H_to_pano = T_offset @ H_prev
        warped_frame = cv2.warpPerspective(frame, H_to_pano, (pano_w, pano_h))
        valid_zone = (
            cv2.warpPerspective(
                inner_frame_mask, H_to_pano, (pano_w, pano_h), flags=cv2.INTER_NEAREST
            )
            > 0
        )

        # paste the valid pixels of the frame over the panorama
        panorama[valid_zone] = warped_frame[valid_zone]

    # crop unused black borders
    return crop_pano(panorama, direction="both")
