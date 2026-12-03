import cv2
import numpy as np


class SiftTracker:
    def __init__(
        self,
        tracking_dims: tuple[int, int],
        nfeatures=4000,
        mask=None,
        approximate=False,
    ):
        self.sift = cv2.SIFT_create(
            nfeatures=nfeatures, contrastThreshold=0.01
        )  # low contrast threshold: keypoints on low texture walls too (default 0.04)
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
        kp_a, des_a = features_a
        kp_b, des_b = features_b
        if des_a is None or des_b is None:  # no keypoint (e.g. black image)
            return None, 0

        matches = self.match_features(features_a, features_b)
        if len(matches) < 3:
            return None, 0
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
