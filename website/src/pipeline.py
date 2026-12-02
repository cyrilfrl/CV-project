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
        self._setup(frame)

        # frame 0 restricted to its valid (eroded) area: rim and outside = no data
        first, _ = self._to_canvas(self.warp(frame), self.pos)
        # 40 full-canvas frames in memory. threshold: phase 3 uses 5, too low for
        # small noisy phone images (people stay in the background, sky patches become ghosts)
        self.segmenter = FrameDifferencing(first, ghost_past=40, alpha=0.1, threshold=15)

    def _setup(self, frame):
        """Cylinder projection, canvas and SIFT tracker, shared with phase 2."""
        self.h, self.w = frame.shape[:2]
        self.warp, frame_mask, self.inner = cylinder_setup(self.h, self.w)

        # panorama size is a full turn at most, frame 0 in the middle of the canvas
        self.pano_w, self.pano_h = get_diapo_dims(self.w, self.h)
        self.ox, self.oy = (self.pano_w - self.w) // 2, (self.pano_h - self.h) // 2

        # feature tracking: features on the valid area of the cylinder frame only
        self.tracker = SiftTracker(nfeatures=4000, mask=frame_mask)
        self.features_prev = None  # to be matched with the next frame
        self.pos = np.zeros(2)  # position relative to frame 0, reference frame no offset

    def _track(self, img):
        """Chain the SIFT/RANSAC shift of img (on the cylinder) onto self.pos,
        False if unreliable."""
        features_cur = self.tracker.track_features(img)
        if self.features_prev is not None:
            shift, inliers = self.tracker.match_shift(features_cur, self.features_prev)  # x_prev = x_cur + shift
            # unreliable features: skip this frame, the next one is matched to the last good one
            if shift is None or inliers < 12:
                return False
            self.pos = self.pos + shift  # chain the shifts
        self.features_prev = features_cur
        return True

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
        if not self._track(img):
            return False  # unreliable shift, skipped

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
# Personless diaporama: phase 2, panorama of a static scene, SIFT/RANSAC tracking
# ---------------------------------------------------------------------------
class PanoramaEngine(DiaporamaEngine):
    """phase2 from src/phases.py (stitch() in src/stitching/stitching.py): same
    SIFT/RANSAC tracking and placement as phase 3, without the segmentation.
    Each new frame is pasted over the previous ones."""

    def __init__(self, frame):
        self._setup(frame)
        self.panorama = np.zeros((self.pano_h, self.pano_w, 3), np.uint8)

    def process(self, frame):
        img = self.warp(frame)
        if not self._track(img):
            return False  # unreliable shift, skipped
        warped, valid = self._to_canvas(img, self.pos)
        if not valid.any():
            return False  # frame is outside the canvas
        self.panorama[valid] = warped[valid]  # paste over the previous frames
        return True

    def image(self, ghosts):
        """Static scene: nothing to remove, so no ghosts in phase 2."""
        return crop_pano(self.panorama)  # crop unused black borders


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
