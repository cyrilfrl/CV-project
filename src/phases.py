import datetime
import logging

import cv2
import numpy as np

from .config import (
    CYLINDER_FOCAL,
    DEFAULT_HEADLESS,
    DEFAULT_OUTPUT_NAME,
)
from .IO.image import save_output
from .IO.video import Display
from .segmentation.segmentation import SEGMENTERS
from .stitching.stitching import (
    _kernel,
    crop_pano,
    cylindrical_maps_lookup_tables,
    get_diapo_dims,
    get_tracking_dims,
    register,
    stitch,
)
from .tracking.tracking import SiftTracker

logger = logging.getLogger(__name__)


def phase1(
    frames,
    segmentation: str,
    headless: bool = DEFAULT_HEADLESS,
    output_name: str = DEFAULT_OUTPUT_NAME,
):
    segmenter = SEGMENTERS[segmentation](frames[0])
    if headless:
        segmenter.pipeline(frames[1:])
    else:
        display = Display()
        for idx, frame in enumerate(frames):
            logger.info(f"Frame {idx + 1}/{len(frames)}")
            segmenter.segment(frame)
            segmenter.update(frame)
            display.update(frame, segmenter._background())

    background = segmenter._background()
    ghost_image = segmenter.ghosts()

    if display is not None:
        display.close()

    save_output(background, f"background_{output_name}")
    save_output(ghost_image, f"ghost_{output_name}")


def phase2(frames, output_name: str = DEFAULT_OUTPUT_NAME):
    """Create the panorama: same tracking and placement as phase 3
    (cylindrical projection + SIFT + RANSAC), without the segmentation."""
    pano = stitch(frames)  # already cropped
    save_output(pano, f"pano_{output_name}")


def phase3(
    frames,
    segmentation: str,
    headless: bool = False,
    ghostify: bool = False,
    tracking_scale: int = 1,
):
    """Stitch frames of an image and optionally segment the background and add ghosts.

    Args:
        frames (_type_): _description_
        segmentation (str): _description_
        headless (bool, optional): _description_. Defaults to False.
        ghostify (bool, optional): _description_. Defaults to False.
        detail (int, optional): _description_. Defaults to 1.
        robust (bool, optional): _description_. Defaults to False.

    Returns:
        _type_: _description_
    """
    # map images, avoid stretching when rotating phone and get elongated images
    h_img, w_img, _ = frames[0].shape
    f = CYLINDER_FOCAL * w_img
    map_x, map_y = cylindrical_maps_lookup_tables(w_img, h_img, f)
    frames = [
        cv2.remap(f, map_x, map_y, cv2.INTER_LINEAR) for f in frames
    ]  # INTER_LINEAR: the map positions are not integers
    frame_mask = cv2.remap(
        np.full((h_img, w_img), 255, dtype=np.uint8), map_x, map_y, cv2.INTER_NEAREST
    )  # cv2.INTER_NEAREST to avoid interpolation artifacts in the mask
    inner_frame_mask = cv2.erode(
        frame_mask, _kernel(15), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )  # outer black pixel remove

    # panorama size is a full turn at most
    pano_w, pano_h = get_diapo_dims(w_img, h_img)
    logger.info(f"Canvas size: [{pano_w}, {pano_h}]")

    # place frame 0 in the middle of the canvas
    T_offset = np.array(
        [  # homography mapping to the center of the panorama
            [
                1,
                0,
                (pano_w - w_img) // 2,
            ],  # at the center of the panorama, shift by half image width
            [0, 1, (pano_h - h_img) // 2],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    first_warped = cv2.warpPerspective(frames[0], T_offset, (pano_w, pano_h))

    # valid (eroded) area of frame 0 on the canvas
    seen_mask = cv2.warpPerspective(inner_frame_mask, T_offset, (pano_w, pano_h))

    # background
    clean_panorama = first_warped.copy()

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
        inner_frame_mask, (track_w, track_h), interpolation=cv2.INTER_NEAREST
    )  # no keypoint on the black border: same place in every frame, biases to no shift
    tracker = SiftTracker(
        tracking_dims=(track_w, track_h),
        nfeatures=4000,
        mask=track_mask,
        approximate=False,
    )
    features_prev = tracker.track_features(
        frames[0]
    )  # fallback match of the next frame, starting condition

    # homography online estimations
    H_prev = np.eye(3)  # homography of the previous frame, reference frame no offset

    # segmenter
    first_background = first_warped.copy()
    first_background[seen_mask == 0] = (
        0  # frame 0 restricted to its valid (eroded) area: rim and outside = no data
    )
    segmenter = SEGMENTERS[segmentation](
        first_background, ghost_past=40, alpha=0.3
    )  # 40 full-canvas frames in memory, >= step_size; alpha 0.3: average fewer frames, less blur

    # open the display
    display = None if headless else Display()

    for idx, frame in enumerate(frames):
        logger.info(f"Processing frame {idx + 1}/{len(frames)}")

        # tracking (chain the homographies)
        if idx > 0:
            # match the clean background (no people) where the previous frame was placed
            shift, inliers, features_cur = register(
                tracker, frame, clean_panorama, T_offset @ H_prev, features_prev
            )  # x_prev = x_cur + shift
            # unreliable features found, skip and this frame and next matched to the last good one
            if shift is None or inliers < 12:
                logger.warning(f"Frame {idx + 1}: unreliable shift, skipped")
                continue

            H_step = np.array(
                [[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1]], dtype=np.float64
            )

            # reduce, shift, grow back to full size, shift relative to the previous frame
            H_cur = H_prev @ S_track_inv @ H_step @ S_track

            # update prev homography as current for next frame
            H_prev, features_prev = H_cur, features_cur

        # homography to place the current frame on the panorama
        H_to_pano = T_offset @ H_prev

        # warp the current frame onto the whole canvas
        warped_frame = cv2.warpPerspective(frame, H_to_pano, (pano_w, pano_h))
        valid_zone = (
            cv2.warpPerspective(
                inner_frame_mask, H_to_pano, (pano_w, pano_h), flags=cv2.INTER_NEAREST
            )
            > 0
        )
        if not valid_zone.any():  # frame is outside the canvas
            continue

        # black / 0 where the frame is not (removes the eroded rim)
        outside_frame = np.logical_not(valid_zone)  # where the frame has no valid pixel
        warped_frame[outside_frame] = 0
        valid_pano = valid_zone.astype(np.uint8) * 255

        # segment, then update the background with the background pixels only
        segmenter.segment(warped_frame, valid_pano)
        segmenter.update(warped_frame, valid_pano)
        clean_panorama = segmenter._background()

        # display progress
        if display is not None:
            display.update(
                cv2.resize(frame, (w_img, h_img)),
                cv2.resize(clean_panorama, (w_img, h_img)),
            )

    # finished processing all frames, close the display
    logger.debug("Closing the display...")
    if display is not None:
        display.close()

    # build output
    if ghostify:
        logger.info("Adding ghosts...")
        clean_panorama = segmenter.ghosts()

    # crop unused black borders
    clean_panorama = crop_pano(clean_panorama, direction="both")
    save_output(clean_panorama, f"{datetime.datetime.now():%Y-%m-%d_%H-%M-%S}.png")

    return clean_panorama
