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


def add_ghosts(bg, archive, x0, y0, wgt, thr=30, min_opacity=0.25, sigma=3):
    """Compose snapshots of the moving subject over the clean background.

    bg      : final panorama (cropped to the covered area), uint8
    archive : list of (aligned frame, ix, iy), chronological, already evenly spaced
    x0, y0  : canvas position of the top-left corner of bg
    wgt     : per-frame weight map (0 outside the valid area, fades towards the border)
    """
    out = bg.astype(np.float32)
    bg_blur = cv2.GaussianBlur(out, (0, 0), sigma)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    edge = np.clip(wgt * 3, 0, 1)  # fades the ghost towards the frame border

    k = len(archive)  # already regularly spaced
    opacity = np.linspace(min_opacity, 1.0, k)  # oldest faint, newest opaque

    for o, (img, ix, iy) in zip(opacity, archive):
        h, w = img.shape[:2]
        sl = (slice(iy - y0, iy - y0 + h), slice(ix - x0, ix - x0 + w))
        p = img.astype(np.float32)

        # foreground mask: |frame - final background|, on blurred images
        d = np.abs(cv2.GaussianBlur(p, (0, 0), sigma) - bg_blur[sl]).max(axis=2)
        m = ((d > thr) & (wgt > 0.05)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open)  # remove noise
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close)  # reconnect pieces

        # fill holes: keep only large blobs, fully filled
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        m = np.zeros_like(m)
        for c in cnts:
            if cv2.contourArea(c) > 800:
                cv2.drawContours(m, [c], -1, 255, cv2.FILLED)

        # soft alpha: (1-a)*dst + a*frame, so a = 0 leaves the background untouched
        a = cv2.GaussianBlur(m, (0, 0), 3).astype(np.float32) / 255 * o * edge
        dst = out[sl]  # view
        dst += a[..., None] * (p - dst)
    return np.clip(out, 0, 255).astype(np.uint8)


def phase2(
    frames, output_name: str = DEFAULT_OUTPUT_NAME, scale=2, min_resp=0.1, DIS=True
):
    """Create panorama

    Args:
        frames
        output_name
        scale: scale reduction for phaseCorrelate and DIS
        min_resp: minimum response for phaseCorrelate
        DIS: activate DIS or not
    """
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
    dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    # need coordinate grid for the remapping transformation
    gx, gy = np.meshgrid(
        np.arange(w_img, dtype=np.float32), np.arange(h_img, dtype=np.float32)
    )

    def local_align(img, ref, cov, smooth=2, max_px=10):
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
        if cov.mean() > 0.2:  # enough covering between canvas and frame
            # apply a first wrapAffine to use the sub pixel information
            M = np.float32([[1, 0, fx], [0, 1, fy]])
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
        if cov.mean() > 0.2 and DIS:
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


def phase3(
    frames, output_name: str = DEFAULT_OUTPUT_NAME, scale=2, min_resp=0.1, DIS=True
):
    """Create panorama

    Args:
        frames
        output_name
        scale: scale reduction for phaseCorrelate and DIS
        min_resp: minimum response for phaseCorrelate
        DIS: activate DIS or not
    """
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

    conf = np.zeros((H, W), np.float32)  # per-pixel background confidence
    thr, c_init, c_max = 15, 1.0, 50.0
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    archive = []  # snapshots for the ghosts
    ghost_window, ghost_number = 100, 10
    snap = set(
        np.round(
            np.linspace(
                max(0, len(frames) - ghost_window), len(frames) - 1, ghost_number
            )
        ).astype(int)
    )

    sigma = 6  # split between "low" and "detail" (pixels)
    x0, y0, x1, y1 = W, H, 0, 0  # covered area
    display = Display()

    # Dense Inverse Search: find a field of displacement so different for each pixels !
    # Useful for noise and distortions from the camera itself inside a single frame
    # but also for a better integration of neighboring frames
    dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    # need coordinate grid for the remapping transformation
    gx, gy = np.meshgrid(
        np.arange(w_img, dtype=np.float32), np.arange(h_img, dtype=np.float32)
    )

    def local_align(img, ref, cov, smooth=6, max_px=10):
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
        if cov.mean() > 0.2:  # enough covering between canvas and frame
            # apply a first wrapAffine to use the sub pixel information
            M = np.float32([[1, 0, fx], [0, 1, fy]])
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
        if cov.mean() > 0.2 and DIS:
            img = local_align(img, out[sl], cov)

        f32 = img.astype(np.float32)
        lo = cv2.GaussianBlur(f32, (0, 0), sigma)
        detail = f32 - lo

        # views on the canvas: writing into them updates it
        acc_s, ws_s, hi_s, best_s, c = acc[sl], wsum[sl], hi[sl], best[sl], conf[sl]

        valid = wgt > 0.05
        seen = ws_s > 0.05
        bg = acc_s / np.maximum(ws_s, 1e-6)[..., None]
        d = np.abs(lo - bg).max(axis=2)  # distance to the background

        # silhouette: differing pixels, cleaned, plus a margin (the blur mixes the edges)
        mism = (valid & seen & (d > thr)).astype(np.uint8)
        mism = cv2.morphologyEx(mism, cv2.MORPH_OPEN, k_open)
        protect = cv2.dilate(mism, k_dil) > 0
        mism = mism > 0

        new = valid & ~seen
        match = valid & seen & ~protect  # clean, coherent pixels

        # confidence: reinforce on match, decrease on mismatch
        c[match] = np.minimum(c[match] + 1, c_max)
        c[mism] -= 1
        replace = mism & (c <= 0)  # confidence exhausted: update background
        acc_s[replace] = 0
        ws_s[replace] = 0
        hi_s[replace] = 0
        best_s[replace] = 0
        c[replace] = c_init
        c[new] = c_init

        # only coherent, new or replaced pixels feed the background (both bands)
        upd = new | match | replace
        w_eff = wgt * upd
        acc_s += w_eff[..., None] * lo
        ws_s += w_eff
        better = upd & (wgt > best_s)
        np.copyto(hi_s, detail, where=better[..., None])
        np.copyto(best_s, wgt, where=better)

        out[sl] = np.clip(
            acc_s / np.maximum(ws_s, 1e-6)[..., None] + hi_s, 0, 255
        ).astype(np.uint8)

        if idx in snap:
            archive.append((img.copy(), ix, iy))

        # update display range
        x0, y0 = min(x0, ix), min(y0, iy)
        x1, y1 = max(x1, ix + w_img), max(y1, iy + h_img)

        display.update(frames[idx], out[y0:y1, x0:x1])

    display.close()
    pano = out[y0:y1, x0:x1]
    save_output(crop_pano(pano, "both"), f"pano_{output_name}")
    ghost = add_ghosts(pano, archive, x0, y0, wgt)
    save_output(crop_pano(ghost, "both"), f"ghost_{output_name}")
