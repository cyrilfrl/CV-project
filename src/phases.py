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
)
from .tracking.tracking import window, track, TrackState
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
        # m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open)  # remove noise
        # m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close)  # reconnect pieces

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


def phase2_3(
    frames,
    phase3,
    output_name: str = DEFAULT_OUTPUT_NAME,
    scale=2,
    min_resp=0.1,
    DIS=True,
    thr=15,
    c_init=10.0,
    c_max=200.0,
    match_gain=2.0,
    mism_decay=1.0,
    ghostify=False,
    ghost_window=20,
    ghost_number=5,
):
    """Create panorama

    Args:
        frames
        output_name
        scale: scale reduction for phaseCorrelate and DIS
        min_resp: minimum response for phaseCorrelate
        DIS: activate DIS or not

        # phase 3
        thr: treshold if the new frame is similar to the canvas or not
        c_init: confidence of a new or replaced pixel
        c_max: confidence ceiling
        match_gain: speed at which confidence growths
        mism_decay: speed at which confidence descreases

        # ghost
        ghostify: create ghost effect
        ghost_window: number of frames used for the ghost effect
        ghost_number: number of ghosts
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

    if phase3:
        conf = np.zeros((H, W), np.float32)  # background confidence for each pixel
        wgt_max = np.zeros(
            (H, W), np.float32
        )  # best weight seen for each pixel, maximal quality

        # cleaner foreground
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

        if ghostify:
            archive = []  # snapshots for the ghosts

            # generate ghost_number of indices evenly spaced over ghost_window
            snap = set(
                np.round(
                    np.linspace(
                        max(0, len(frames) - ghost_window),
                        len(frames) - 1,
                        ghost_number,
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

    def local_align(img, ref, cov, smooth=2, max_px=3):
        """
        Warp img so that it matches ref (canvas patch), only where ref is covered.
        """
        # flow : where to look in img to find what is at position (x,y) in ref
        flow = dis.calc(
            resize_gray_u8(ref, scale), resize_gray_u8(img, scale), None
        )  # ref(x) ~ img(x + flow)  # ty: ignore[no-matching-overload]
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

    state = TrackState()

    for idx, img, pos, is_key in track(frames, warp, state, scale, min_resp):
        win = window(pos, ox, oy, w_img, h_img, W, H)
        if win is None:  # check positions
            continue
        ix, iy, sl, (fx, fy) = win

        # consolidation: measure this frame against the canvas itself
        correction = np.zeros(2)
        cov = wsum[sl] > 0.05  # not consider pixels with low weights (border)
        if cov.mean() > 0.3:  # enough covering between canvas and frame
            # apply a first wrapAffine to use the sub pixel information
            M = np.float32([[1, 0, fx], [0, 1, fy]])  # ty: ignore[invalid-argument-type]
            img = cv2.warpAffine(img, M, (w_img, h_img), flags=cv2.INTER_LINEAR)  # ty: ignore[no-matching-overload]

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
                correction = np.array([dx, dy])
                pos = pos + np.array([dx, dy])  # update correct position
                win = window(pos, ox, oy, w_img, h_img, W, H)
                if win is None:
                    continue
                ix, iy, sl, (fx, fy) = win

        # wrapAffine to use sub pixel information
        M = np.float32([[1, 0, fx], [0, 1, fy]])  # content moves by the fractional part
        img = cv2.warpAffine(img, M, (w_img, h_img), flags=cv2.INTER_LINEAR)

        # if enough covering apply DIS
        if cov.mean() > 0.3 and DIS:
            img = local_align(img, out[sl], cov)

        f32 = img.astype(np.float32)
        lo = cv2.GaussianBlur(f32, (0, 0), sigma)
        detail = f32 - lo

        # views on the canvas: writing into them updates it
        acc_s, ws_s, hi_s, best_s = acc[sl], wsum[sl], hi[sl], best[sl]

        if phase3:
            c = conf[sl]  # get confidence

            # feedback for tracker, only if key frames
            # and if canvas can be trusted
            if is_key and c[cov].mean() > c_init * 3:
                state.offset += correction

            valid = wgt > 0.005  # don't consider borders
            seen = ws_s > 0.05  # pixel with enough weights

            # current canvas background
            bg = acc_s / np.maximum(ws_s, 1e-6)[..., None]

            # distance with current frame (max between channels)
            d_lo = np.abs(lo - bg).max(axis=2)
            d_hi = np.abs(detail - hi_s).max(axis=2)

            # half weight for high frequency to prevent noise impact
            d = np.maximum(d_lo, 0.8 * d_hi)

            # adaptative treshold
            # don't use wgt because it varies from frame to frame at this pixel
            # wgt_max is a stable measure of the construction of the canvas at this pixel
            wgt_max[sl] = np.maximum(wgt_max[sl], wgt)
            # treshold smaller at the center because we can be more confident
            thr_local = thr * np.clip(0.05 / np.maximum(wgt_max[sl], 0.005), 1.0, 4.0)

            # mismatch if difference greater than treshold
            mism = (valid & seen & (d > thr_local)).astype(np.uint8)
            mism = cv2.morphologyEx(mism, cv2.MORPH_OPEN, k_open)  # remove noise
            # dilate to include blurred outline
            protect = cv2.dilate(mism, k_dil) > 0
            mism = mism > 0

            new = valid & ~seen
            match = valid & seen & ~protect  # clean, coherent pixels

            # confidence: reinforce on match, decrease on mismatch
            c[match] = np.minimum(c[match] + match_gain, c_max)
            c[mism] = c[mism] - mism_decay
            replace = mism & (c <= 0)  # confidence exhausted, "new background"

            # smooth replacement of low frequencies
            acc_s[replace] = (
                0.5 * acc_s[replace] + 0.5 * lo[replace] * wgt[replace, None]
            )
            ws_s[replace] = 0.5 * ws_s[replace] + 0.5 * wgt[replace]

            # replace high frequency (no average to keep sharp)
            hi_s[replace] = detail[replace]
            best_s[replace] = wgt[replace]

            # (re)start from c_init to not be too close from 0 and avoid quick replacement
            c[replace] = c_init
            c[new] = c_init

            # only coherent, new or replaced pixels feed the background (both bands)
            # otherwise same as phase 2
            upd = new | match | replace
            w_eff = wgt * upd
            acc_s += w_eff[..., None] * lo
            ws_s += w_eff
            better = upd & (wgt > best_s)
            np.copyto(hi_s, detail, where=better[..., None])
            np.copyto(best_s, wgt, where=better)

            # add frame for ghost effect
            if ghostify and idx in snap:
                archive.append((img.copy(), ix, iy))

        else:
            if is_key:
                state.offset += correction

            # low frequencies: weighted average of every pass
            acc_s += wgt[..., None] * lo
            ws_s += wgt  # update map of weights

            # details: keep the details from the frames the most centered
            score = wgt
            better = score > best_s
            np.copyto(hi_s, detail, where=better[..., None])  # update the details
            np.copyto(best_s, score, where=better)  # update best weight

        # output reconstruction
        low = acc_s / np.maximum(wsum[sl], 1e-6)[..., None]
        out[sl] = np.clip(low + hi[sl], 0, 255).astype(np.uint8)

        # update display range
        x0, y0 = min(x0, ix), min(y0, iy)
        x1, y1 = max(x1, ix + w_img), max(y1, iy + h_img)

        display.update(frames[idx], out[y0:y1, x0:x1])

    display.close()
    pano = out[y0:y1, x0:x1]
    save_output(crop_pano(pano, "both"), f"pano_{output_name}")
    if phase3 and ghostify:
        ghost = add_ghosts(pano, archive, x0, y0, wgt)
        save_output(crop_pano(ghost, "both"), f"ghost_{output_name}")
