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
    cylinder_setup,
    get_diapo_dims,
    get_tracking_dims,
    stitch,
)
from .tracking.tracking import window, track, SiftTracker
from .utils import resize_gray_f32, resize_gray_u8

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


# --- SIMPLE IMPLEMENTATION ---
# def phase2(
#     frames,
#     output_name=DEFAULT_OUTPUT_NAME,
#     ramp=5,
# ):
#     h, w = frames[0].shape[:2]
#     warp, inner = cylinder_setup(h, w)
#     # canvas geometry
#     # (size of canvas) (position of image 0)
#     (H, W), (ox, oy) = (3 * h, 9 * w), (4 * w, h)

#     wgt = np.clip(cv2.distanceTransform(inner, cv2.DIST_L2, 5) / ramp, 0, 1) ** 2
#     wgt = wgt.astype(np.float32)
#     # cv2.imshow("wgt", wgt)

#     acc = np.zeros((H, W, 3), np.float32)  # sum of w * I
#     wsum = np.zeros((H, W), np.float32)  # sum of w
#     x0, y0, x1, y1 = W, H, 0, 0
#     display = Display()

#     for idx, img, pos in track(frames, warp):
#         ix, iy = int(round(ox + pos[0])), int(round(oy + pos[1]))
#         if ix < 0 or iy < 0 or ix + w > W or iy + h > H:
#             continue
#         sl = (slice(iy, iy + h), slice(ix, ix + w))
#         acc[sl] += wgt[..., None] * img
#         wsum[sl] += wgt
#         x0, y0 = min(x0, ix), min(y0, iy)
#         x1, y1 = max(x1, ix + w), max(y1, iy + h)

#         if idx % 3 == 0:
#             view = acc[y0:y1, x0:x1] / np.maximum(wsum[y0:y1, x0:x1], 1e-6)[..., None]
#             display.update(frames[idx], view.astype(np.uint8))

#     display.close()
#     pano = (acc[y0:y1, x0:x1] / np.maximum(wsum[y0:y1, x0:x1], 1e-6)[..., None]).astype(
#         np.uint8
#     )
#     save_output(crop_pano(pano, "both"), f"pano_{output_name}")


def phase2(
    frames,
    output_name: str = DEFAULT_OUTPUT_NAME,
    method: str = "SIRA",
    scale=2,
    min_resp=0.1,
    DIS=True,
):
    """Create panorama

    Args:
        frames
        output_name
        method: "SIRA" (SIFT + RANSAC, same as phase 3 without the segmentation)
            or "FOUR" (Fourier phase correlation + DIS)
        scale: scale reduction for phaseCorrelate and DIS (FOUR only)
        min_resp: minimum response for phaseCorrelate (FOUR only)
        DIS: activate DIS or not (FOUR only)
    """
    if method == "SIRA":
        # same tracking and placement as phase 3, without the segmentation
        pano = stitch(frames)  # already cropped
        save_output(pano, f"pano_{output_name}")

    elif method == "FOUR":
        h_img, w_img = frames[0].shape[:2]
        warp, inner = cylinder_setup(h_img, w_img)
        # canvas geometry
        # (size of canvas) (position of image 0)
        (H, W), (ox, oy) = (3 * h_img, 9 * w_img), (4 * w_img, h_img)

        # weight: 1 at the frame centre, 0 at the corner and outside the valid area
        # information at the center of the frame is more reliable
        yy, xx = np.mgrid[0:h_img, 0:w_img].astype(np.float32)
        # parabolica
        d2 = (xx - w_img / 2) ** 2 + (yy - h_img / 2) ** 2
        # 0 at corners
        wgt = ((d2.max() - d2) / d2.max()).astype(np.float32)
        wgt[inner == 0] = 0  # 0 if outside of mask

        # float32 for the accumulators to absorb the sum and int8 for the display
        acc = np.zeros((H, W, 3), np.float32)  # sum of weights * low frequencies
        wsum = np.zeros((H, W), np.float32)  # sum of weights
        out = np.zeros((H, W, 3), np.uint8)  # acc / wsum, kept up to date for the display

        hi = np.zeros((H, W, 3), np.float32)  # detail layer, taken from the best frame only
        best = np.zeros((H, W), np.float32)  # best weight seen so far per canvas pixel

        sigma = 6  # split between "low" and "detail" (pixels)
        x0, y0, x1, y1 = W, H, 0, 0  # covered area
        display = Display()

        # Dense Inverse Search: find a field of displacement so different for each pixels !
        # Useful for noise and distortions from the camera itself inside a single frame
        # but also for a better integration of neighboring frames
        dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        # need coordinate grid for the remapping transformation
        gx, gy = np.meshgrid(
            np.arange(w_img, dtype=np.float32), np.arange(h_img, dtype=np.float32)
        )

        def local_align(img, ref, cov, smooth=2, max_px=6):
            """
            Warp img so that it matches ref (canvas patch), only where ref is covered.
            """
            # flow : where to look in img to find what is at position (x,y) in ref
            flow = dis.calc(
                resize_gray_u8(ref, scale), resize_gray_u8(img, scale), None
            )  # ref(x) ~ img(x + flow)
            flow = cv2.resize(flow, (w_img, h_img)) * scale  # scale back

            # smooth: only slow variations, flow contains a lot of noise
            # increase smooth if there is still miss alignement
            # decrease smooth if some noise, ondulations appears
            flow = cv2.GaussianBlur(flow, (0, 0), smooth)
            flow = np.clip(flow, -max_px, max_px)  # discard too big displacement, outliers
            # 0 where the canvas is empty
            flow *= cv2.GaussianBlur(cov.astype(np.float32), (0, 0), 10)[..., None]

            # apply the displacement for each pixel
            return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR)

        for idx, img, pos in track(frames, warp, scale, min_resp):
            win = window(pos, ox, oy, w_img, h_img, W, H)
            if win is None:  # check positions
                continue
            ix, iy, sl, (fx, fy) = win

            # consolidation: measure this frame against the canvas itself
            cov = wsum[sl] > 0.05  # not consider pixels with low weights (border)
            if cov.mean() > 0.4:  # enough covering between canvas and frame
                # apply a first wrapAffine to use the sub pixel information
                M = np.float32([[1, 0, fx], [0, 1, fy]])  # create homography matrix
                img = cv2.warpAffine(img, M, (w_img, h_img), flags=cv2.INTER_LINEAR)

                g_canvas = resize_gray_f32(out[sl], scale)
                # put img to 0 where the canvas does not exist
                # phaseCorrelate only on the slice zone
                g_img = resize_gray_f32(img * cov[..., None], scale)

                # see track function
                hann = cv2.createHanningWindow(g_canvas.shape[::-1], cv2.CV_32F)
                (sx, sy), resp = cv2.phaseCorrelate(g_canvas, g_img, hann)
                dx, dy = -sx * scale, -sy * scale  # same sign convention as track()

                # ignore if response too weak or absurd corrections
                if resp > min_resp and abs(dx) < 0.1 * w_img and abs(dy) < 0.1 * h_img:
                    pos = pos + np.array([dx, dy])  # update correct position
                    win = window(pos, ox, oy, w_img, h_img, W, H)
                    if win is None:
                        continue
                    ix, iy, sl, (fx, fy) = win

            # wrapAffine to use sub pixel information
            M = np.float32([[1, 0, fx], [0, 1, fy]])  # content moves by the fractional part
            img = cv2.warpAffine(img, M, (w_img, h_img), flags=cv2.INTER_LINEAR)

            # if enough covering apply DIS
            if cov.mean() > 0.4 and DIS:
                img = local_align(img, out[sl], cov)

            # split between low and high frequency
            f32 = img.astype(np.float32)
            lo = cv2.GaussianBlur(f32, (0, 0), sigma)
            detail = f32 - lo

            # low frequencies: weighted average of every pass
            acc[sl] += wgt[..., None] * lo
            wsum[sl] += wgt  # update map of weights

            # details: keep the details from the frames the most centered
            score = wgt
            better = score > best[sl]
            np.copyto(hi[sl], detail, where=better[..., None])  # update the details
            np.copyto(best[sl], score, where=better)  # update best weight

            # output reconstruction
            low = acc[sl] / np.maximum(wsum[sl], 1e-6)[..., None]
            out[sl] = np.clip(low + hi[sl], 0, 255).astype(np.uint8)

            # update display range
            x0, y0 = min(x0, ix), min(y0, iy)
            x1, y1 = max(x1, ix + w_img), max(y1, iy + h_img)

            display.update(frames[idx], out[y0:y1, x0:x1])

        display.close()
        pano = out[y0:y1, x0:x1]
        save_output(crop_pano(pano, "both"), f"pano_{output_name}")

    else:
        raise ValueError(
            f"Invalid phase 2 method: {method!r}, expected 'SIRA' or 'FOUR'"
        )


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

    # homography online estimations
    H_prev = np.eye(3)  # homography of the previous frame, reference frame no offset

    # segmenter
    first_background = first_warped.copy()
    first_background[seen_mask == 0] = (
        0  # frame 0 restricted to its valid (eroded) area: rim and outside = no data
    )
    segmenter = SEGMENTERS[segmentation](
        first_background, ghost_past=40, alpha=0.1
    )  # 40 full-canvas frames in memory, >= step_size

    # open the display
    display = None if headless else Display()

    for idx, frame in enumerate(frames):
        logger.info(f"Processing frame {idx + 1}/{len(frames)}")

        # tracking (chain the homographies)
        if idx > 0:
            features_cur = tracker.track_features(frame)
            shift, inliers = tracker.match_shift(
                features_cur, features_prev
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
