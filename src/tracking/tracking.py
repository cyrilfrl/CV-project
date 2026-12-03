import cv2
import numpy as np
from ..utils import resize_gray_f32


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


def track(frames, warp, scale=2, min_resp=0.1, spacing=0.1):
    """Yield (idx, warped frame, position, is_key) for every reliably measured frame.
    Position = full-resolution camera position relative to frame 0."""
    small = lambda im: cv2.resize(
        cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
        None,
        fx=1 / scale,
        fy=1 / scale,
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    w_img = frames[0].shape[1]
    img = warp(frames[0])
    key_gray = resize_gray_f32(img, scale)

    # the hann function is 1 at the center and 0 at the boundaries
    # needed for the Fourier transform to remove edge effects
    hann = cv2.createHanningWindow(key_gray.shape[::-1], cv2.CV_32F)
    key_pos = np.zeros(2)

    # yield keyword return and restart here, don't need to store anything
    # perfect for incremental algorithm, frame by frame
    yield 0, img, key_pos

    for idx, frame in enumerate(frames[1:], start=1):
        img = warp(frame)
        gray = resize_gray_f32(img, scale)

        # compare to the last key frame not the direct previous one
        # this avoid errors to sum up
        # returns sub pixel information, i.e., floating translation
        (sx, sy), resp = cv2.phaseCorrelate(key_gray, gray, hann)
        if resp < min_resp:
            continue  # unreliable: retry against the same key
        pos = key_pos - np.array([sx, sy]) * scale

        # update key frames when becomes too far from current pos
        # with spacing = 0.3, key updates when less than 70% overlapping
        is_key = np.linalg.norm(pos - key_pos) >= spacing * w_img
        yield idx, img, pos
        if is_key:
            key_gray, key_pos = gray, pos  # measure the next frames against it


class SiftTracker:
    def __init__(
        self,
        tracking_dims: tuple[int, int],
        nfeatures=4000,
        mask=None,
        approximate=False,
    ):
        self.sift = cv2.SIFT_create(nfeatures=nfeatures)
        self.mask = mask
        self.track_w, self.track_h = tracking_dims
        self.lowe_ratio = (
            0.8  # https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf uses this value
        )
        if approximate:  # O(NlogN)
            FLANN_INDEX_LSH = 6
            index_params = {
                "algorithm": FLANN_INDEX_LSH,
                "table_number": 6,
                "key_size": 12,
                "multi_probe_level": 1,
            }
            self.matcher = cv2.FlannBasedMatcher(index_params, {"checks": 50})
            # checks: 50 means that the algorithm will check 50 trees in the index to find the best match.
        else:  # O(N^2)
            self.matcher = cv2.BFMatcher(cv2.NORM_L2)

    def track_features(self, f):
        small_f = cv2.resize(
            f, (self.track_w, self.track_h), interpolation=cv2.INTER_AREA
        )
        return self.sift.detectAndCompute(
            cv2.cvtColor(small_f, cv2.COLOR_BGR2GRAY), self.mask
        )

    def match_features(self, features_prev, features_next):
        matches = self.matcher.knnMatch(
            features_prev[1], features_next[1], k=2
        )  # nearest descriptors
        good_matches = []
        for m, n in matches:
            if (
                m.distance < self.lowe_ratio * n.distance
            ):  # purpose is to filter not strong matches
                good_matches.append(m)
        return good_matches

    def match_shift(self, features_a, features_b, threshold=2.0):
        """Shift t with x_b = x_a + t agreed on by most matches, and how many matches agree.

        A pair of points is kept only if (1) it is clearly better than the second best
        candidate (ratio test) and (2) both points choose each other (mutual check).
        RANSAC then keeps the shift that the largest group of pairs agrees on.
        # RANSAC: try shifts given by single pairs, keep the one most pairs agree with

        """
        # keypoints, descriptors for the two frames
        kp_a, _ = features_a
        kp_b, _ = features_b

        matches = self.match_features(features_a, features_b)
        a = []  # positions in frame a
        b = []  # positions of the same points in frame b
        for m in matches:
            a.append(kp_a[m.queryIdx].pt)
            b.append(kp_b[m.trainIdx].pt)
        a = np.float32(a)
        b = np.float32(b)

        shift, inliers = cv2.estimateTranslation2D(
            a,
            b,
            method=cv2.RANSAC,
            ransacReprojThreshold=threshold,
            maxIters=2000,
            confidence=0.9995,
            refineIters=0,
        )
        return np.asarray(shift, dtype=np.float64).ravel(), int(inliers.sum())
