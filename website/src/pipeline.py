from collections import deque

import cv2
import numpy as np

MAX_FRAMES = 300
GHOST_NUMBER = 15
CYLINDER_FOCAL = 0.75  # src/config.py

buffer = [] # buffer for images

# ---------------------------------------------------------------------------
# src/utils.py, src/tracking/tracking.py and src/stitching/stitching.py
# ---------------------------------------------------------------------------
def resize_gray_u8(im, scale):
    return cv2.resize(
        cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
        None,
        fx=1 / scale,
        fy=1 / scale,
        interpolation=cv2.INTER_AREA,  # low pass filter
    ).astype(np.uint8)


def resize_gray_f32(im, scale):
    return cv2.resize(
        cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
        None,
        fx=1 / scale,
        fy=1 / scale,
        interpolation=cv2.INTER_AREA,  # low pass filter
    ).astype(np.float32)


def cylinder_setup(h_img, w_img):
    """Warp function, valid-pixel mask and eroded mask (0/255) of a cylindrically
    projected frame. On the cylinder, turning the phone becomes a plain shift."""
    f = CYLINDER_FOCAL * w_img
    cx, cy = w_img // 2, h_img // 2
    cols, rows = np.meshgrid(np.arange(w_img, dtype=np.float32), np.arange(h_img, dtype=np.float32))
    theta = (cols - cx) / f  # angle of the pixel on the cylinder
    map_x = f * np.tan(theta) + cx  # x to read in the flat image
    map_y = (rows - cy) / np.cos(theta) + cy  # y to read in the flat image

    # optimized representation for remap
    m1, m2 = cv2.convertMaps(map_x, map_y, cv2.CV_16SC2)
    warp = lambda im: cv2.remap(im, m1, m2, cv2.INTER_LINEAR)

    frame_mask = cv2.remap(np.full((h_img, w_img), 255, np.uint8), map_x, map_y, cv2.INTER_NEAREST)
    # margins to avoid too much deformation at the borders
    inner = cv2.erode(frame_mask, np.ones((15, 15), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return warp, frame_mask, inner


def window(pos, ox, oy, w_img, h_img, W, H):
    """Canvas position given the position relative to the initial frame, the slice
    taken by this frame on the canvas, the fractional sub pixel part,
    None if the frame is outside of the canvas."""
    px, py = ox + pos[0], oy + pos[1]
    ix, iy = int(np.floor(px)), int(np.floor(py))
    if ix < 0 or iy < 0 or ix + w_img > W or iy + h_img > H:
        return None
    return ix, iy, (slice(iy, iy + h_img), slice(ix, ix + w_img)), (px - ix, py - iy)


def get_diapo_dims(w_img, h_img):
    """Width and height of the diaporama based on the size of one image."""
    focal = CYLINDER_FOCAL * w_img  # focal length in pixels
    return int(2 * np.pi * focal), int(1.5 * h_img)  # full turn, vertical oscillations


def crop_pano(img):
    """Remove the rows / columns that are fully black, keep the others."""
    filled = img.max(axis=2) > 0
    if not filled.any():
        return img
    return img[filled.any(axis=1)][:, filled.any(axis=0)]


# ---------------------------------------------------------------------------
# Segmentation, used by phase 1 and phase 3
# ---------------------------------------------------------------------------
class FrameDifferencing:
    """FrameDifferencing from src/segmentation/segmentation.py, with the valid-area
    mask that phase 3 uses on the panorama canvas."""

    def __init__(self, frame, step_size=100, threshold=5, alpha=0.01, ghost_past=150):
        self.B = frame.astype(np.float32)
        self._mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        self.step_size = step_size
        self.threshold = threshold
        self.alpha = alpha
        self.ghost_past = ghost_past
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        self.buffer = deque([(frame, self._mask)], maxlen=ghost_past)
        self.seen = frame.sum(axis=2) > 0  # if any of the rgb channels is non-zero

    def _background(self):
        return self.B.astype(np.uint8)

    def segment(self, frame, mask=None, roi=(slice(None), slice(None))):
        """roi: part of the canvas covered by the frame, with a margin wider than the
        morphology kernels. Nothing changes outside of it, so the result is the same
        as on the whole canvas, but much faster in the browser."""
        diff_frame = (
            self.buffer[0][0]
            if len(self.buffer) < self.step_size
            else self.buffer[-self.step_size][0]
        )
        frame_roi = frame[roi]
        # does not know which one is the original (symmetric)
        diff = cv2.cvtColor(cv2.absdiff(frame_roi, diff_frame[roi]), cv2.COLOR_BGR2GRAY) > self.threshold
        # so compare also with background
        diff_bg = (
            cv2.cvtColor(cv2.absdiff(frame_roi, self.B[roi].astype(np.uint8)), cv2.COLOR_BGR2GRAY)
            > self.threshold
        )

        mask_fg = (diff & diff_bg).astype(np.uint8) * 255
        if mask is not None:
            mask_fg[mask[roi] == 0] = 0  # outside the warped frame: not foreground
        mask_fg[~self.seen[roi]] = 0  # no background yet: not foreground
        mask_fg = cv2.morphologyEx(mask_fg, cv2.MORPH_OPEN, self.kernel_open)  # remove noise
        mask_fg = cv2.morphologyEx(mask_fg, cv2.MORPH_CLOSE, self.kernel_close)  # fill holes
        self._mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        self._mask[roi] = mask_fg
        return self._mask

    def update(self, frame, mask=None, roi=(slice(None), slice(None))):
        self.buffer.append((frame, self._mask))
        frame_roi, seen = frame[roi], self.seen[roi]  # views: writing them writes the canvas
        valid = np.ones(frame_roi.shape[:2], dtype=bool) if mask is None else mask[roi] > 0

        # first time seen
        new = valid & ~seen
        self.B[roi][new] = frame_roi[new]
        seen[new] = True

        # running average only on valid background pixels already seen before
        dilated = cv2.dilate(self._mask[roi], self.kernel_close)
        keep = valid & ~new & (dilated == 0)
        self.B[roi] = cv2.accumulateWeighted(frame_roi, self.B[roi], self.alpha, mask=keep.astype(np.uint8))

    def ghosts(self, ghost_number=GHOST_NUMBER):
        ghost_img = self.B.copy()
        index = np.linspace(-self.ghost_past, -1, ghost_number, dtype=int)
        index = np.maximum(index, -len(self.buffer))
        opacity = np.linspace(1.0 / ghost_number, 1.0, ghost_number)
        for i, idx in enumerate(index):
            f, m = self.buffer[idx]
            fg_mask = m > 0
            ghost_img[fg_mask] = opacity[i] * f[fg_mask] + (1 - opacity[i]) * ghost_img[fg_mask]
        return ghost_img.astype(np.uint8)


# ---------------------------------------------------------------------------
# Static: phase 1, fixed camera, background and ghosts
# ---------------------------------------------------------------------------
class StaticEngine:
    """phase1 from src/phases.py: frame differencing on the whole frame."""

    def __init__(self, frame):
        # Changed from phase 1 for the phone (about 5 images per second instead of 30):
        # threshold 15 instead of 5: 5 is too low for small noisy phone images (as in phase 3)
        # alpha 0.06 instead of 0.01 and step_size 17 instead of 100: same durations
        # (about 3 s) at 5 images per second, otherwise the background stays blurred
        # ghost_past 150 kept: the ghosts spread over 30 s instead of 5 s
        self.segmenter = FrameDifferencing(frame, threshold=15, alpha=0.06, step_size=17, ghost_past=150)

    def process(self, frame):
        self.segmenter.segment(frame)
        self.segmenter.update(frame)
        return True

    def image(self, ghosts):
        return self.segmenter.ghosts() if ghosts else self.segmenter._background()


# ---------------------------------------------------------------------------
# Personless diaporama: phase 2, panorama of a static scene, Fourier tracking
# ---------------------------------------------------------------------------
class FourierTracker:
    """track() from src/tracking/tracking.py, fed one frame at a time.

    Phase correlation measures each frame against the last key frame, not the
    previous frame, so errors do not sum up. The phone captures about 5 images
    per second instead of 30, so the camera moves more between two images: keys
    are closer (spacing 0.15 instead of 0.3), and when the key is too far the
    frame is measured against the previous one instead."""

    def __init__(self, w_img, scale=2, min_resp=0.1, spacing=0.15):
        self.w_img = w_img
        self.scale = scale
        self.min_resp = min_resp
        self.spacing = spacing
        self.key_gray = self.prev_gray = None
        self.key_pos = self.prev_pos = np.zeros(2)
        self.hann = None

    def _measure(self, ref_gray, ref_pos, gray):
        # returns sub pixel information, i.e., floating translation
        (sx, sy), resp = cv2.phaseCorrelate(ref_gray, gray, self.hann)
        if resp < self.min_resp:
            return None
        return ref_pos - np.array([sx, sy]) * self.scale

    def track(self, img):
        """Position of img (already on the cylinder) relative to frame 0, None if unreliable."""
        gray = resize_gray_f32(img, self.scale)
        if self.key_gray is None:
            # the hann function is 1 at the center and 0 at the boundaries
            # needed for the Fourier transform to remove edge effects
            self.hann = cv2.createHanningWindow(gray.shape[::-1], cv2.CV_32F)
            self.key_gray = self.prev_gray = gray
            return self.key_pos

        pos = self._measure(self.key_gray, self.key_pos, gray)
        if pos is None and self.prev_gray is not self.key_gray:
            # too far from the key: measure against the last tracked frame
            pos = self._measure(self.prev_gray, self.prev_pos, gray)
            if pos is not None:
                self.key_gray, self.key_pos = gray, pos
        if pos is None:
            return None  # unreliable: the next frame retries

        # new key frame when less than 85% overlapping (spacing = 0.15)
        if np.linalg.norm(pos - self.key_pos) >= self.spacing * self.w_img:
            self.key_gray, self.key_pos = gray, pos
        self.prev_gray, self.prev_pos = gray, pos
        return pos


class PanoramaEngine:
    """phase2 from src/phases.py: Fourier tracking, consolidation against the canvas,
    DIS local alignment, low frequencies averaged and details from the most centred frame."""

    def __init__(self, frame, scale=2, min_resp=0.1, DIS=True):
        """scale: scale reduction for phaseCorrelate and DIS, min_resp: minimum
        response for phaseCorrelate, DIS: activate DIS or not"""
        self.h, self.w = frame.shape[:2]
        h_img, w_img = self.h, self.w
        self.scale, self.min_resp, self.DIS = scale, min_resp, DIS
        self.warp, _, inner = cylinder_setup(h_img, w_img)
        self.tracker = FourierTracker(w_img, scale, min_resp)

        # canvas geometry: (size of canvas) (position of image 0)
        (self.H, self.W), (self.ox, self.oy) = (3 * h_img, 9 * w_img), (4 * w_img, h_img)

        # weight: 1 at the frame centre, 0 at the corner and outside the valid area
        # information at the center of the frame is more reliable
        yy, xx = np.mgrid[0:h_img, 0:w_img].astype(np.float32)
        d2 = (xx - w_img / 2) ** 2 + (yy - h_img / 2) ** 2  # parabola
        self.wgt = ((d2.max() - d2) / d2.max()).astype(np.float32)  # 0 at corners
        self.wgt[inner == 0] = 0  # 0 if outside of mask

        # float32 for the accumulators to absorb the sum and uint8 for the display
        H, W = self.H, self.W
        self.acc = np.zeros((H, W, 3), np.float32)  # sum of weights * low frequencies
        self.wsum = np.zeros((H, W), np.float32)  # sum of weights
        self.out = np.zeros((H, W, 3), np.uint8)  # acc / wsum + details
        self.hi = np.zeros((H, W, 3), np.float32)  # detail layer, taken from the best frame only
        self.best = np.zeros((H, W), np.float32)  # best weight seen so far per canvas pixel
        self.sigma = 6  # split between "low" and "detail" (pixels)
        self.x0, self.y0, self.x1, self.y1 = W, H, 0, 0  # covered area

        # Dense Inverse Search: a displacement for each pixel, for the noise and
        # distortions a single shift cannot fix
        self.dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        # coordinate grid for the remapping transformation
        self.gx, self.gy = np.meshgrid(np.arange(w_img, dtype=np.float32), np.arange(h_img, dtype=np.float32))

    def _window(self, pos):
        return window(pos, self.ox, self.oy, self.w, self.h, self.W, self.H)

    def _local_align(self, img, ref, cov, smooth=2, max_px=6):
        """Warp img so that it matches ref (canvas patch), only where ref is covered."""
        # flow: where to look in img to find what is at position (x, y) in ref
        flow = self.dis.calc(resize_gray_u8(ref, self.scale), resize_gray_u8(img, self.scale), None)
        flow = cv2.resize(flow, (self.w, self.h)) * self.scale  # scale back
        # smooth: only slow variations, flow contains a lot of noise
        flow = cv2.GaussianBlur(flow, (0, 0), smooth)
        flow = np.clip(flow, -max_px, max_px)  # discard too big displacements, outliers
        flow *= cv2.GaussianBlur(cov.astype(np.float32), (0, 0), 10)[..., None]  # 0 where the canvas is empty
        return cv2.remap(img, self.gx + flow[..., 0], self.gy + flow[..., 1], cv2.INTER_LINEAR)

    def process(self, frame):
        img = self.warp(frame)
        pos = self.tracker.track(img)
        if pos is None:
            return False  # unreliable shift, skipped
        win = self._window(pos)
        if win is None:
            return False  # outside of the canvas
        ix, iy, sl, (fx, fy) = win

        # consolidation: measure this frame against the canvas itself
        cov = self.wsum[sl] > 0.05  # not consider pixels with low weights (border)
        if cov.mean() > 0.4:  # enough covering between canvas and frame
            # sub pixel part first, the canvas patch starts at an integer position.
            # On a copy: phases.py reuses img here, which shifts it twice.
            M = np.float32([[1, 0, fx], [0, 1, fy]])
            shifted = cv2.warpAffine(img, M, (self.w, self.h), flags=cv2.INTER_LINEAR)
            g_canvas = resize_gray_f32(self.out[sl], self.scale)
            g_img = resize_gray_f32(shifted * cov[..., None], self.scale)  # 0 where the canvas does not exist
            (sx, sy), resp = cv2.phaseCorrelate(g_canvas, g_img, self.tracker.hann)
            dx, dy = -sx * self.scale, -sy * self.scale  # same sign convention as the tracker
            # ignore if response too weak or absurd corrections
            if resp > self.min_resp and abs(dx) < 0.1 * self.w and abs(dy) < 0.1 * self.h:
                win = self._window(pos + np.array([dx, dy]))
                if win is None:
                    return False
                ix, iy, sl, (fx, fy) = win
                cov = self.wsum[sl] > 0.05

        # warpAffine to use the sub pixel information
        M = np.float32([[1, 0, fx], [0, 1, fy]])  # content moves by the fractional part
        img = cv2.warpAffine(img, M, (self.w, self.h), flags=cv2.INTER_LINEAR)
        if self.DIS and cov.mean() > 0.4:
            img = self._local_align(img, self.out[sl], cov)

        # split between low and high frequency
        f32 = img.astype(np.float32)
        lo = cv2.GaussianBlur(f32, (0, 0), self.sigma)
        detail = f32 - lo

        # low frequencies: weighted average of every pass
        self.acc[sl] += self.wgt[..., None] * lo
        self.wsum[sl] += self.wgt

        # details: keep the details from the most centred frame
        better = self.wgt > self.best[sl]
        np.copyto(self.hi[sl], detail, where=better[..., None])
        np.copyto(self.best[sl], self.wgt, where=better)

        # output reconstruction
        low = self.acc[sl] / np.maximum(self.wsum[sl], 1e-6)[..., None]
        self.out[sl] = np.clip(low + self.hi[sl], 0, 255).astype(np.uint8)

        # update covered area
        self.x0, self.y0 = min(self.x0, ix), min(self.y0, iy)
        self.x1, self.y1 = max(self.x1, ix + self.w), max(self.y1, iy + self.h)
        return True

    def image(self, ghosts):
        """Static scene: nothing to remove, so no ghosts in phase 2."""
        return crop_pano(self.out[self.y0:self.y1, self.x0:self.x1])


# ---------------------------------------------------------------------------
# Diaporama: phase 3, clean panorama and ghosts, SIFT/RANSAC tracking
# ---------------------------------------------------------------------------
def ransac_shift(a, b, threshold=2.0, hypotheses=500):
    """Shift t with b = a + t agreed on by most pairs, and how many pairs agree.

    Replaces cv2.estimateTranslation2D, missing from the browser's OpenCV (4.11).
    A shift needs a single pair: each pair proposes its shift, the one most pairs
    agree with (within threshold pixels) wins and is averaged over those pairs."""
    proposals = b - a
    candidates = proposals
    if len(proposals) > hypotheses:  # bound the cost, same draw at every call
        pick = np.random.default_rng(0).choice(len(proposals), hypotheses, replace=False)
        candidates = proposals[pick]
    agree = np.linalg.norm(proposals[None, :, :] - candidates[:, None, :], axis=2) < threshold
    inliers = agree[agree.sum(axis=1).argmax()]
    return proposals[inliers].mean(axis=0).astype(np.float64), int(inliers.sum())


class SiftTracker:
    """SiftTracker from src/tracking/tracking.py, exact matching at tracking scale 1."""

    def __init__(self, nfeatures=4000, mask=None):
        self.sift = cv2.SIFT_create(nfeatures=nfeatures)
        self.mask = mask
        self.lowe_ratio = 0.8  # https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf uses this value
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)  # O(N^2)

    def track_features(self, f):
        return self.sift.detectAndCompute(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), self.mask)

    def match_shift(self, features_a, features_b, threshold=2.0):
        """Shift t with x_b = x_a + t agreed on by most matches, and how many matches agree."""
        (kp_a, des_a), (kp_b, des_b) = features_a, features_b
        if des_a is None or des_b is None or len(des_b) < 2:
            return None, 0
        a, b = [], []  # positions of the same points in frame a and in frame b
        for pair in self.matcher.knnMatch(des_a, des_b, k=2):  # nearest descriptors
            # purpose is to filter not strong matches
            if len(pair) == 2 and pair[0].distance < self.lowe_ratio * pair[1].distance:
                a.append(kp_a[pair[0].queryIdx].pt)
                b.append(kp_b[pair[0].trainIdx].pt)
        if not a:
            return None, 0
        return ransac_shift(np.float32(a), np.float32(b), threshold)


class DiaporamaEngine:
    """phase3 from src/phases.py: SIFT/RANSAC shifts chained frame after frame,
    background and ghosts segmented on the whole panorama."""

    def __init__(self, frame):
        self.h, self.w = frame.shape[:2]
        self.warp, frame_mask, self.inner = cylinder_setup(self.h, self.w)

        # panorama size is a full turn at most, frame 0 in the middle of the canvas
        self.pano_w, self.pano_h = get_diapo_dims(self.w, self.h)
        self.ox, self.oy = (self.pano_w - self.w) // 2, (self.pano_h - self.h) // 2

        # feature tracking: features on the valid area of the cylinder frame only
        self.tracker = SiftTracker(nfeatures=4000, mask=frame_mask)
        self.features_prev = None  # to be matched with the next frame
        self.pos = np.zeros(2)  # position relative to frame 0, reference frame no offset

        # frame 0 restricted to its valid (eroded) area: rim and outside = no data
        first, _ = self._to_canvas(self.warp(frame), self.pos)
        # 40 full-canvas frames in memory. threshold: phase 3 uses 5, too low for
        # small noisy phone images (people stay in the background, sky patches become ghosts)
        self.segmenter = FrameDifferencing(first, ghost_past=40, alpha=0.1, threshold=15)

    def _to_canvas(self, img, pos):
        """Shift a cylinder frame onto the whole canvas, black outside its valid area."""
        M = np.float32([[1, 0, self.ox + pos[0]], [0, 1, self.oy + pos[1]]])
        size = (self.pano_w, self.pano_h)
        warped = cv2.warpAffine(img, M, size, flags=cv2.INTER_LINEAR)
        valid = cv2.warpAffine(self.inner, M, size, flags=cv2.INTER_NEAREST) > 0
        warped[~valid] = 0  # removes the eroded rim
        return warped, valid

    def _roi(self, pos, margin=32):
        """Part of the canvas the frame covers, with a margin for the morphology
        (kernels of 15 and 25 px, and the dilation of the update)."""
        x, y = int(np.floor(self.ox + pos[0])), int(np.floor(self.oy + pos[1]))
        x0, y0 = max(x - margin, 0), max(y - margin, 0)
        x1, y1 = min(x + self.w + margin, self.pano_w), min(y + self.h + margin, self.pano_h)
        return slice(y0, y1), slice(x0, x1)

    def process(self, frame):
        img = self.warp(frame)
        features_cur = self.tracker.track_features(img)
        if self.features_prev is not None:
            shift, inliers = self.tracker.match_shift(features_cur, self.features_prev)  # x_prev = x_cur + shift
            # unreliable features: skip this frame, the next one is matched to the last good one
            if shift is None or inliers < 12:
                return False
            self.pos = self.pos + shift  # chain the shifts
        self.features_prev = features_cur

        warped, valid = self._to_canvas(img, self.pos)
        if not valid.any():
            return False  # frame is outside the canvas

        # segment, then update the background with the background pixels only
        valid_pano = valid.astype(np.uint8) * 255
        roi = self._roi(self.pos)
        self.segmenter.segment(warped, valid_pano, roi)
        self.segmenter.update(warped, valid_pano, roi)
        return True

    def image(self, ghosts):
        pano = self.segmenter.ghosts() if ghosts else self.segmenter._background()
        return crop_pano(pano)  # crop unused black borders


# ---------------------------------------------------------------------------
# Interface called from worker.js
# ---------------------------------------------------------------------------
ENGINES = {"static": StaticEngine, "personless": PanoramaEngine, "diaporama": DiaporamaEngine}
engine = None
mode = "static"
ghosts = False
tracked = True


def _process(frame):
    global engine, tracked
    if engine is None:
        engine = ENGINES[mode](frame)
    tracked = engine.process(frame)


def add_frame(data, width, height):
    """Store one RGBA camera image in the buffer and process it."""
    rgba = np.frombuffer(data.to_bytes(), dtype=np.uint8).reshape(height, width, 4)
    frame = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    buffer.append(frame)
    _process(frame)


def set_options(new_mode, new_ghosts):
    """Returns True when the buffer must be processed again for the new mode."""
    global mode, ghosts, engine
    ghosts = bool(new_ghosts)
    if new_mode == mode:
        return False
    mode = new_mode
    engine = None
    return len(buffer) > 0


def restart():
    global engine
    engine = None


def replay_frame(index):
    _process(buffer[index])


def reset_buffer():
    global engine, tracked
    buffer.clear()
    engine = None
    tracked = True


def buffer_size():
    return len(buffer)


def is_tracked():
    return bool(tracked)


def render():
    """Returns (rgba_bytes, width, height), or None while the buffer is empty."""
    if engine is None:
        return None
    image = engine.image(ghosts)
    rgba = cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)
    return rgba.tobytes(), image.shape[1], image.shape[0]
