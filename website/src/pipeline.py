from collections import deque

import cv2
import numpy as np

MAX_FRAMES = 300
GHOST_NUMBER = 15
CYLINDER_FOCAL = 0.75  # src/config.py: opening angle of the camera / 100

# Every captured image, in BGR like the original pipeline.
buffer = []


# ---------------------------------------------------------------------------
# Static camera: frame differencing
# ---------------------------------------------------------------------------
class FrameDifferencing:
    def __init__(self, frame, step_size=30, threshold=15, alpha=0.05, ghost_past=150):
        self.B = frame.astype(np.float32)
        self._mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        self.step_size = step_size
        self.threshold = threshold
        self.alpha = alpha
        self.ghost_past = ghost_past
        self.buffer = deque([(frame, self._mask)], maxlen=ghost_past)

    def _background(self):
        return self.B.astype(np.uint8)

    def segment(self, frame):
        diff_frame = (
            self.buffer[0][0]
            if len(self.buffer) < self.step_size
            else self.buffer[-self.step_size][0]
        )
        # does not know which one is the original (symmetric)
        diff = cv2.cvtColor(cv2.absdiff(frame, diff_frame), cv2.COLOR_BGR2GRAY) > self.threshold
        # so compare also with background
        diff_bg = (
            cv2.cvtColor(cv2.absdiff(frame, self.B.astype(np.uint8)), cv2.COLOR_BGR2GRAY)
            > self.threshold
        )
        self._mask = (diff & diff_bg).astype(np.uint8) * 255
        return self._mask

    def update(self, frame):
        self.buffer.append((frame, self._mask))
        candidate_B = self.alpha * frame + (1 - self.alpha) * self.B
        keep = self._mask == 0
        self.B[keep] = candidate_B[keep]

    def ghosts(self, ghost_number=GHOST_NUMBER):
        ghost_img = self.B.copy()
        # The original indexes -ghost_past, which fails until the buffer is full.
        past = len(self.buffer)
        index = np.linspace(-past, -1, ghost_number, dtype=int)
        opacity = np.linspace(1.0 / ghost_number, 1.0, ghost_number)
        for i, idx in enumerate(index):
            f, m = self.buffer[idx]
            fg_mask = m > 0
            ghost_img[fg_mask] = opacity[i] * f[fg_mask] + (1 - opacity[i]) * ghost_img[fg_mask]
        return ghost_img.astype(np.uint8)


class StaticEngine:
    def __init__(self, frame):
        self.segmenter = FrameDifferencing(frame)

    def process(self, frame):
        self.segmenter.segment(frame)
        self.segmenter.update(frame)
        return True

    def image(self, ghosts):
        return self.segmenter.ghosts() if ghosts else self.segmenter._background()


# ---------------------------------------------------------------------------
# Diaporama helpers, from src/utils.py and src/stitching/stitching.py
# ---------------------------------------------------------------------------
def resize_gray_f32(im, scale):
    return cv2.resize(
        cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
        None,
        fx=1 / scale,
        fy=1 / scale,
        interpolation=cv2.INTER_AREA,  # low pass filter
    ).astype(np.float32)


def cylinder_setup(h_img, w_img):
    """Warp function and valid-pixel mask (0/255) of a cylindrically projected frame.
    On the cylinder, turning the phone becomes a plain shift."""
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
    return warp, inner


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
# Diaporama: Fourier tracking (phase 2), clean panorama (phase 3)
# ---------------------------------------------------------------------------
class FourierTracker:
    """track() from src/tracking/tracking.py, fed one frame at a time.

    Phase correlation measures each frame against the last key frame, not the
    previous frame, so errors do not sum up. The camera is captured at about
    5 images per second instead of 30, so the camera moves more between two
    images: keys are closer (spacing 0.15 instead of 0.3), and when the key is
    too far the frame is measured against the previous one instead."""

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


class PanoramaDifferencing:
    """FrameDifferencing from src/segmentation/segmentation.py, the version with a
    valid-area mask that phase 3 runs on the whole panorama canvas."""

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

    def segment(self, frame, mask=None):
        diff_frame = (
            self.buffer[0][0]
            if len(self.buffer) < self.step_size
            else self.buffer[-self.step_size][0]
        )
        # does not know which one is the original (symmetric)
        diff = cv2.cvtColor(cv2.absdiff(frame, diff_frame), cv2.COLOR_BGR2GRAY) > self.threshold
        # so compare also with background
        diff_bg = (
            cv2.cvtColor(cv2.absdiff(frame, self.B.astype(np.uint8)), cv2.COLOR_BGR2GRAY)
            > self.threshold
        )

        mask_fg = (diff & diff_bg).astype(np.uint8) * 255
        if mask is not None:
            mask_fg[mask == 0] = 0  # outside the warped frame: not foreground
        mask_fg[~self.seen] = 0  # no background yet: not foreground
        self._mask = cv2.morphologyEx(mask_fg, cv2.MORPH_OPEN, self.kernel_open)  # remove noise
        self._mask = cv2.morphologyEx(self._mask, cv2.MORPH_CLOSE, self.kernel_close)  # fill holes
        return self._mask

    def update(self, frame, mask=None):
        self.buffer.append((frame, self._mask))
        valid = np.ones(frame.shape[:2], dtype=bool) if mask is None else mask > 0

        # first time seen
        new = valid & ~self.seen
        self.B[new] = frame[new]
        self.seen[new] = True

        # running average only on valid background pixels already seen before
        dilated = cv2.dilate(self._mask, self.kernel_close)
        keep = valid & ~new & (dilated == 0)
        cv2.accumulateWeighted(frame, self.B, self.alpha, mask=keep.astype(np.uint8))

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


class DiaporamaEngine:
    """phase3 from src/phases.py, with the Fourier tracking of phase2 in place of SIFT."""

    def __init__(self, frame, scale=2, min_resp=0.1):
        """scale: scale reduction for phaseCorrelate, min_resp: its minimum response"""
        self.h, self.w = frame.shape[:2]
        self.warp, self.inner = cylinder_setup(self.h, self.w)

        # panorama size is a full turn at most, frame 0 in the middle of the canvas
        self.pano_w, self.pano_h = get_diapo_dims(self.w, self.h)
        self.ox, self.oy = (self.pano_w - self.w) // 2, (self.pano_h - self.h) // 2

        self.tracker = FourierTracker(self.w, scale, min_resp)
        # frame 0 restricted to its valid (eroded) area: rim and outside = no data
        first, _ = self._to_canvas(self.warp(frame), np.zeros(2))
        # 40 full-canvas frames in memory. threshold 15 instead of 5: the small
        # browser camera images are noisier, 5 turns noise into foreground
        self.segmenter = PanoramaDifferencing(first, ghost_past=40, alpha=0.1, threshold=15)

    def _to_canvas(self, img, pos):
        """Shift a cylinder frame onto the whole canvas, black outside its valid area."""
        M = np.float32([[1, 0, self.ox + pos[0]], [0, 1, self.oy + pos[1]]])  # keeps the sub-pixel part
        size = (self.pano_w, self.pano_h)
        warped = cv2.warpAffine(img, M, size, flags=cv2.INTER_LINEAR)
        valid = cv2.warpAffine(self.inner, M, size, flags=cv2.INTER_NEAREST) > 0
        warped[~valid] = 0  # removes the eroded rim
        return warped, valid

    def process(self, frame):
        img = self.warp(frame)
        pos = self.tracker.track(img)
        if pos is None:
            return False  # unreliable shift, skipped

        warped, valid = self._to_canvas(img, pos)
        if not valid.any():
            return False  # frame is outside the canvas

        # segment, then update the background with the background pixels only
        valid_pano = valid.astype(np.uint8) * 255
        self.segmenter.segment(warped, valid_pano)
        self.segmenter.update(warped, valid_pano)
        return True

    def image(self, ghosts):
        pano = self.segmenter.ghosts() if ghosts else self.segmenter._background()
        return crop_pano(pano)  # crop unused black borders


# ---------------------------------------------------------------------------
# Interface called from worker.js
# ---------------------------------------------------------------------------
ENGINES = {"static": StaticEngine, "diaporama": DiaporamaEngine}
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
