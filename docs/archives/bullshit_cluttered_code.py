import logging

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr

logger = logging.getLogger(__name__)

from ..config import CYLINDER_FOCAL, SEGMENTATION_SCALE


def cylindrical_maps_lookup_tables(w_img, h_img, f) -> tuple[np.ndarray, np.ndarray]:
    """Project image plane onto a cylinder of radius f. Return map of 
    coordinate to read on the image plane given coordinates on the cylinder."""
    cx, cy = w_img // 2, h_img // 2
    cols, rows = np.meshgrid(np.arange(w_img, dtype=np.float32), np.arange(h_img, dtype=np.float32))
    theta = (cols - cx) / f          # angle of the pixel on the cylinder
    y = rows - cy                    # height of the pixel on the cylinder
    map_x = f * np.tan(theta) + cx   # x to read in the flat image
    map_y = y / np.cos(theta) + cy   # y to read in the flat image
    return map_x, map_y

def get_diapo_dims(w_img, h_img) -> tuple[int, int]:
    """Return width and height of the diaporama based on the size of one image"""
    focal = CYLINDER_FOCAL * w_img  # focal length in pixels
    pano_w = int(1 * np.pi * focal) # 180 degrees
    pano_h = int(1.5 * h_img)       # vertical oscillations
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

def _kernel(size):
    return np.ones((size, size), np.uint8)


############ TO UNDERSTAND ############
def frame_roi(H, w_img, h_img, pano_w, pano_h, grid):
    """Bounding box of a warped frame on the canvas, aligned on multiples of grid."""
    corners = np.float32([[0, 0], [w_img, 0], [w_img, h_img], [0, h_img]]).reshape(-1, 1, 2)
    points = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    x0 = max(int(np.floor(points[:, 0].min())) // grid * grid, 0)
    y0 = max(int(np.floor(points[:, 1].min())) // grid * grid, 0)
    # clip to the grid-aligned canvas so the ROI never shrinks to 0 px on the small canvas
    x1 = min(-(-int(np.ceil(points[:, 0].max())) // grid) * grid, pano_w // grid * grid)
    y1 = min(-(-int(np.ceil(points[:, 1].max())) // grid) * grid, pano_h // grid * grid)
    flag_outside = x1 <= x0 or y1 <= y0 # flag if outside (or only a sliver inside)
    return x0, y0, x1, y1, flag_outside


def estimate_drift(warped, reference, overlap, scale=0.5, max_shift=12.0, min_correlation=0.6) -> tuple[float, float]:
    """Small (dx, dy) moving warped onto reference, or (0, 0) if the estimate is unreliable."""
    if cv2.countNonZero(overlap) < 0.2 * overlap.size:
        return 0.0, 0.0

    size = (max(int(overlap.shape[1] * scale), 1), max(int(overlap.shape[0] * scale), 1))
    current =cv2.cvtColor(cv2.resize(warped, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    target = cv2.cvtColor(cv2.resize(reference, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    small_overlap = cv2.resize(overlap, size, interpolation=cv2.INTER_NEAREST)

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-4)
    try:
        correlation, W = cv2.findTransformECC(target, current, np.eye(2, 3, dtype=np.float32),
                                            cv2.MOTION_TRANSLATION, criteria, small_overlap, 5)
    except cv2.error:
        return 0.0, 0.0

    # W maps the reference to the current frame, so the frame moves by the opposite shift
    dx, dy = -float(W[0, 2]) / scale, -float(W[1, 2]) / scale
    if correlation < min_correlation or abs(dx) > max_shift or abs(dy) > max_shift:
        return 0.0, 0.0
    return dx, dy

# def segment_roi(segmenter, frame, roi):
#     """Segment and update the segmenter only on roi = (x0, y0, x1, y1) of the canvas; returns the full-size mask.

#     Frame differencing is done here on the region only, with the segmenter's own state (B, buffer, threshold,
#     alpha). Other segmenters cannot be restricted from outside and run on the whole canvas.
#     """
#     if not isinstance(segmenter, FrameDifferencing):
#         mask = segmenter.segment(frame)
#         segmenter.update(frame)
#         return mask

#     x0, y0, x1, y1 = roi
#     sl = np.s_[y0:y1, x0:x1]
#     region = frame[sl]
#     buffer = segmenter.buffer
#     diff_frame = buffer[0][0] if len(buffer) < segmenter.step_size else buffer[-segmenter.step_size][0]

#     # moving pixels differ from a past frame and from the background
#     diff = cv2.cvtColor(cv2.absdiff(region, diff_frame[sl]), cv2.COLOR_BGR2GRAY) > segmenter.threshold
#     diff_bg = cv2.cvtColor(cv2.absdiff(region, segmenter.B[sl].astype(np.uint8)), cv2.COLOR_BGR2GRAY) > segmenter.threshold
#     mask = np.zeros(frame.shape[:2], dtype=np.uint8)  # new array: the buffer keeps a reference to it
#     mask[sl] = (diff & diff_bg).astype(np.uint8) * 255

#     # update: B = alpha * frame + (1 - alpha) * B, in float, only on background pixels of the region
#     segmenter._mask = mask
#     buffer.append((frame, mask))
#     segmenter.B[sl] = cv2.accumulateWeighted(region, segmenter.B[sl], segmenter.alpha, mask=(mask[sl] == 0).astype(np.uint8))
#     return mask



# This code is inspired by the example on this page:
# https://www.geeksforgeeks.org/python/opencv-panorama-stitching/
# accessed on the 10-11-2026
# def stitching_built_in(frames):
#     stitchy = cv2.Stitcher.create(cv2.STITCHER_PANORAMA)
#     # Parameters given by gemini
#     stitchy.setPanoConfidenceThresh(0.5)
#     stitchy.setRegistrationResol(0.25)
#     stitchy.setSeamEstimationResol(0.1)
#     stitchy.setCompositingResol(-1)
#     stitchy.setWaveCorrection(True)

#     (dummy, panorama) = stitchy.stitch(frames)
#     if dummy == cv2.STITCHER_OK:
#         frames_in = stitchy.component()
#         print(frames_in.flatten())
#     else:
#         print(dummy)
#         print("Problem: sticher failed")
    
#     return panorama

# The two following function drawn inspiration from the three following website.
# https://blog.thoughtsre.com/p/codewalkthrough-image-stitching-with
# https://www.opencvhelp.org/tutorials/advanced/image-stitching/
# accessed on the 12-11-2026
# https://www.geeksforgeeks.org/data-science/feature-matching-in-opencv/
# accessed on the 19-11-2026
# def get_homeography(current, previous, nfeatures=4000, k=2, Lowe_threshold=0.75, Ransac_threshold=5.0):
#     orb = cv2.ORB_create(nfeatures=nfeatures)

#     FLANN_INDEX_LSH = 6
#     index_params = dict(algorithm=FLANN_INDEX_LSH, table_number=6, key_size=12, multi_probe_level=1)
#     flann = cv2.FlannBasedMatcher(indexParams=index_params, searchParams=dict(checks=50))

#     # Feature detection
#     kp_previous, des_previous = orb.detectAndCompute(previous, None)
#     kp_current, des_current = orb.detectAndCompute(current, None)
   
#     if des_previous is None or des_current is None or len(des_previous) < 4 or len(des_current) < 4:
#         return np.eye(3, dtype=np.float32)

#     # Matching
#     matches = flann.knnMatch(des_previous, des_current, k=k)
#     good_matches = []
#     for match in matches:
#         if len(match) == 2:
#             m, n = match
#             if m.distance < Lowe_threshold * n.distance:
#                 good_matches.append(m)
    
#     if len(good_matches) < 4:
#         return np.eye(3, dtype=np.float32)

#     # Homography
#     src_pts = np.float32([kp_current[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
#     dst_pts = np.float32([kp_previous[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
#     M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=Ransac_threshold)
#     if M is None:
#         return np.eye(3, dtype=np.float32)

#     H = np.eye(3, dtype=np.float32)
#     H[:2, :] = M
#     return H



def _is_valid_homography(H, inliers, total, min_inliers=30, min_ratio=0.3):
    if H is None or inliers < min_inliers or inliers / total < min_ratio:
        return False
    det = np.linalg.det(H[:2, :2])          # Local scale change
    perspective = np.abs(H[2, :2]).max()    # Perspective change
    return 0.7 < det < 1.4 and perspective < 1e-3

# REMOVE THIS
def _detect_features(frame, sift, mask=None):
    return sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), mask)


def get_homeography(current, previous, nfeatures=4000, ratio=0.75, threshold=3.0):
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    return _estimate_homography(_detect_features(current, sift), _detect_features(previous, sift),
                                ratio, threshold)


def _estimate_homography(features_cur, features_prev, ratio=0.75, threshold=3.0, similarity=False):
    kp_cur, des_cur = features_cur
    kp_prev, des_prev = features_prev
    if des_cur is None or des_prev is None or len(des_cur) < 4 or len(des_prev) < 4:
        return np.eye(3)

    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    good = [p[0] for p in flann.knnMatch(des_cur, des_prev, k=2)
            if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < 4:
        return np.eye(3)

    src = np.float32([kp_cur[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_prev[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    if not similarity:
        H, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, threshold,
                                     maxIters=10000, confidence=0.999)
        if mask is not None and _is_valid_homography(H, int(mask.sum()), len(good)):
            return H

    # Fallback: the more stable similarity model
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                       ransacReprojThreshold=threshold)
    if M is None:
        return np.eye(3)
    return np.vstack([M, [0, 0, 1]])


def is_warp_safe(H, w_img, h_img, min_depth_ratio=0.4):
    """Reject warps that mirror a frame (w <= 0) or stretch it too strongly."""
    corners = np.array([[0, 0, 1], [w_img, 0, 1], [w_img, h_img, 1], [0, h_img, 1]], dtype=np.float64).T
    depths = (np.asarray(H, dtype=np.float64) @ corners)[2]
    if depths.min() <= 0:
        return False
    return depths.min() / depths.max() >= min_depth_ratio




def _differs_from(gray, reference, valid, kernel, threshold):
    """Pixels of gray matching no value of reference in a small neighborhood."""
    gain = np.median(reference[valid]) / max(np.median(gray[valid]), 1.0)  # exposure change
    adjusted = cv2.convertScaleAbs(gray, alpha=float(gain))
    brighter = cv2.subtract(adjusted, cv2.dilate(reference, kernel))
    darker = cv2.subtract(cv2.erode(reference, kernel), adjusted)
    return cv2.max(brighter, darker) > threshold


def foreground_mask(gray, before, after, valid, threshold=25, tolerance=7,
                    min_area_ratio=0.0015, max_area_ratio=0.15, detail=1):
    """Three-frame differencing: moving pixels differ from both a past and a future frame."""
    if not valid.any():
        return np.zeros_like(valid)
    kernel = _kernel(tolerance)
    moving = (_differs_from(gray, before, valid, kernel, threshold)
              & _differs_from(gray, after, valid, kernel, threshold) & valid)

    mask = moving.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel(15))

    # Drop small noise and large exposure changes
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = (areas >= min_area_ratio * mask.size) & (areas <= max_area_ratio * mask.size)
    keep[0] = False

    # Recover the outline lost to the neighborhood tolerance
    outline = cv2.dilate(keep[labels].astype(np.uint8), _kernel(5))
    return (outline > 0) & valid


def add_ghosts(panorama, frames, placements, inner_mask, ghost_number=15, gap=3, detail=1):
    """Overlay evenly spaced moving objects, from faint (oldest) to solid (newest)."""
    valid_mask = cv2.erode(inner_mask, _kernel(9),
                           borderType=cv2.BORDER_CONSTANT, borderValue=0)

    def cutout(position):
        idx, x0, y0, x1, y1, H_roi = placements[position]
        size = (x1 - x0, y1 - y0)
        warped = cv2.warpPerspective(frames[idx], H_roi, size)
        valid = cv2.warpPerspective(valid_mask, H_roi, size, flags=cv2.INTER_NEAREST) > 0

        # Bring the frames just before and after into the same region
        neighbors = []
        for other in (position - gap, position + gap):
            other_idx, other_x0, other_y0, _, _, other_H = placements[other]
            shift = np.array([[1, 0, other_x0 - x0], [0, 1, other_y0 - y0], [0, 0, 1]], dtype=np.float64)
            H_here = shift @ other_H
            neighbors.append(cv2.cvtColor(cv2.warpPerspective(frames[other_idx], H_here, size),
                                          cv2.COLOR_BGR2GRAY))
            valid &= cv2.warpPerspective(valid_mask, H_here, size, flags=cv2.INTER_NEAREST) > 0

        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        return warped, foreground_mask(gray, neighbors[0], neighbors[1], valid, detail=detail)

    # Only sample frames which actually contain a moving object
    positions = range(gap, len(placements) - gap)
    candidates = [position for position in positions if cutout(position)[1].any()]
    if not candidates:
        return panorama

    picks = np.unique(np.linspace(0, len(candidates) - 1, ghost_number, dtype=int))
    opacities = np.linspace(1.0 / len(picks), 1.0, len(picks))

    ghost_img = panorama.astype(np.float32)
    for pick, opacity in zip(picks, opacities):
        position = candidates[pick]
        warped, foreground = cutout(position)
        _, x0, y0, x1, y1, _ = placements[position]
        region = ghost_img[y0:y1, x0:x1]
        region[foreground] = opacity * warped[foreground] + (1 - opacity) * region[foreground]
    return ghost_img.astype(np.uint8)






def _match_shift(features_a, features_b, matcher, ratio=0.75, threshold=2.0):
    """Shift t with x_b = x_a + t agreed on by most matches, and how many matches agree.

    A pair of points is kept only if (1) it is clearly better than the second best
    candidate (ratio test) and (2) both points choose each other (mutual check).
    RANSAC then keeps the shift that the largest group of pairs agrees on.
    """
    kp_a, des_a = features_a
    kp_b, des_b = features_b
    if des_a is None or des_b is None or len(des_a) < 4 or len(des_b) < 4:
        return None, 0, 0

    # (1) ratio test: a -> b, the best match must beat the second best by a margin
    forward = [p[0] for p in matcher.knnMatch(des_a, des_b, k=2)
               if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    # (2) mutual check: b -> a must point back to the same point of a
    backward = {m.queryIdx: m.trainIdx for (m,) in matcher.knnMatch(des_b, des_a, k=1)}
    good = [m for m in forward if backward.get(m.trainIdx) == m.queryIdx]
    if len(good) < 4:
        return None, 0, len(good)

    a = np.float32([kp_a[m.queryIdx].pt for m in good])
    b = np.float32([kp_b[m.trainIdx].pt for m in good])

    # RANSAC: try shifts given by single pairs, keep the one most pairs agree with
    # (within threshold pixels), then refit it on those inliers only
    shift, inliers = cv2.estimateTranslation2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=threshold,
                                              maxIters=2000, confidence=0.999, refineIters=0)
    if inliers is None or np.isnan(shift[0]):
        return None, 0, len(good)
    return np.asarray(shift, dtype=np.float64).ravel(), int(inliers.sum()), len(good)


def _solve_positions(count, constraints, iterations=5):
    """Camera positions best agreeing with all measured shifts (p_a = p_b + t), robust to outliers."""
    a = np.array([c[0] for c in constraints])
    b = np.array([c[1] for c in constraints])
    t = np.array([c[2] for c in constraints], dtype=np.float64)
    base = np.sqrt(np.array([c[3] for c in constraints], dtype=np.float64))
    rows = np.arange(len(constraints))
    positions = np.zeros((count, 2))

    weights = base.copy()
    for _ in range(iterations):
        # The first frame is fixed at the origin by the large weight on the last row
        row_idx = np.concatenate([rows, rows, [len(constraints)]])
        col_idx = np.concatenate([a, b, [0]])
        values = np.concatenate([weights, -weights, [1e3]])
        A = sparse.csr_matrix((values, (row_idx, col_idx)), shape=(len(constraints) + 1, count))
        for axis in range(2):
            rhs = np.append(weights * t[:, axis], 0.0)
            positions[:, axis] = lsqr(A, rhs, atol=1e-8, btol=1e-8, iter_lim=2000)[0]

        # Huber weights: measurements far from the solution count less
        residual = np.linalg.norm(positions[a] - positions[b] - t, axis=1)
        weights = base * np.minimum(1.0, 2.0 / np.maximum(residual, 1e-6))
    return positions


def _track_translations(frames, feature_mask, track_size, track_scale):
    """Camera shift of each frame, corrected with frames that revisit the same view."""
    sift = cv2.SIFT_create(nfeatures=4000)
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    mask = feature_mask
    if track_scale > 1 and feature_mask is not None:
        mask = cv2.resize(feature_mask, track_size, interpolation=cv2.INTER_NEAREST)

    features = []
    for frame in frames:
        small = frame if track_scale == 1 else cv2.resize(frame, track_size, interpolation=cv2.INTER_AREA)
        features.append(_detect_features(small, sift, mask))

    # Consecutive frames give a first estimate of the camera path
    constraints = []
    path = np.zeros((len(frames), 2))
    velocity = np.zeros(2)
    for i in range(1, len(frames)):
        shift, inliers, _ = _match_shift(features[i], features[i - 1], flann)
        if shift is None or inliers < 12:  # unreliable: assume the camera kept its speed
            constraints.append((i, i - 1, velocity.copy(), 0.5))
            path[i] = path[i - 1] + velocity
            continue
        velocity = shift.astype(np.float64)
        constraints.append((i, i - 1, velocity.copy(), float(inliers)))
        path[i] = path[i - 1] + velocity

    # Frames looking at the same place again remove the accumulated drift
    w_track, h_track = track_size
    for i in range(0, len(frames), 3):
        earlier = [j for j in range(max(i - 8, 0) + 1) if j <= i - 8
                   and np.abs(path[i, 0] - path[j, 0]) < 0.6 * w_track
                   and np.abs(path[i, 1] - path[j, 1]) < 0.4 * h_track]
        if not earlier:
            continue
        for pick in np.unique(np.linspace(0, len(earlier) - 1, 3, dtype=int)):
            j = earlier[pick]
            shift, inliers, total = _match_shift(features[i], features[j], flann)
            if shift is None or inliers < 20 or inliers < 0.35 * total:
                continue
            predicted = path[i] - path[j]
            if np.abs(shift - predicted).max() > 0.25 * w_track:  # false match on a similar texture
                continue
            constraints.append((i, j, shift.astype(np.float64), float(inliers)))

    positions = _solve_positions(len(frames), constraints) * track_scale
    positions -= positions[0]
    return [np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], dtype=np.float64) for x, y in positions]


def median_composite(frames, placements, inner_mask, fallback, samples=51, strip=128, patch=31, center_weight=60.0):
    """Background as the per-pixel median of the frames: objects passing through vanish.

    center_weight: extra cost (same unit as a color difference summed over B, G, R) for taking a
    pixel at the left/right edge of a frame instead of its center. Frame centers have the least
    parallax and lens error, and neighbours then come from the same frame: no patchwork.
    """
    result = fallback.copy()
    pano_h, pano_w = fallback.shape[:2]
    h_frame, w_frame = inner_mask.shape[:2]
    frame_center = np.array([w_frame / 2, h_frame / 2, 1.0])

    for left in range(0, pano_w, strip):
        right = min(left + strip, pano_w)
        covering = [p for p in placements if p[1] < right and p[3] > left]
        if not covering:
            continue
        top = min(p[2] for p in covering)
        bottom = min(max(p[4] for p in covering), pano_h)
        size = (right - left, bottom - top)
        picks = np.unique(np.linspace(0, len(covering) - 1, samples, dtype=int))

        # 256 marks "no value": it sorts after every real pixel
        stack = np.full((len(picks), size[1], size[0], 3), 256, dtype=np.uint16)
        centers_x = np.empty(len(picks), dtype=np.float32)  # column of each frame's center in the strip
        for k, pick in enumerate(picks):
            idx, x0, y0, _, _, H_roi = covering[pick]
            shift = np.array([[1, 0, x0 - left], [0, 1, y0 - top], [0, 0, 1]], dtype=np.float64)
            H_strip = shift @ H_roi
            center = H_strip @ frame_center
            centers_x[k] = center[0] / center[2]
            warped = cv2.warpPerspective(frames[idx], H_strip, size)
            valid = cv2.warpPerspective(inner_mask, H_strip, size, flags=cv2.INTER_NEAREST) > 0
            stack[k][valid] = warped[valid]

        # The median and the choice of frame only use every other pixel (4x less sorting):
        # the choice is averaged over a whole patch anyway, so no visible detail is lost
        coarse = stack[:, ::2, ::2]
        counts = (coarse[..., 0] < 256).sum(axis=0)
        middle = np.maximum(counts - 1, 0) // 2
        median = np.take_along_axis(np.sort(coarse, axis=0), middle[None, ..., None].repeat(3, axis=-1), axis=0)[0]

        # The median removes people but is soft: use it as a guide and copy each area
        # from the real frame closest to it, which keeps the original sharpness.
        # Among frames that agree with the median, prefer the one whose center is nearest.
        coarse_patch = patch // 2 + 1
        columns = np.arange(0, size[0], 2, dtype=np.float32)  # strip column of each coarse pixel
        costs = np.empty((len(picks),) + median.shape[:2], dtype=np.float32)
        for k in range(len(picks)):
            difference = np.abs(coarse[k].astype(np.int16) - median.astype(np.int16)).sum(axis=2).astype(np.float32)
            difference[coarse[k, ..., 0] == 256] = 1e4
            off_center = np.abs(columns - centers_x[k]) / (w_frame / 2)  # 0 at the center, 1 at the edge
            costs[k] = cv2.blur(difference, (coarse_patch, coarse_patch)) + center_weight * off_center[None, :]

        def full_size(a, size=size):  # back to every pixel of the strip
            return a.repeat(2, axis=0).repeat(2, axis=1)[:size[1], :size[0]]

        best = full_size(costs.argmin(axis=0))
        sharp = np.take_along_axis(stack, best[None, ..., None].repeat(3, axis=-1), axis=0)[0]
        missing = sharp[..., 0] == 256
        sharp[missing] = full_size(median)[missing]

        seen = sharp[..., 0] < 256  # pixels still without a value keep the fallback
        result[top:bottom, left:right][seen] = sharp[seen].astype(np.uint8)
    return result


def plan_canvas(frames, max_w, max_h, min_depth_ratio=0.1, feature_mask=None, similarity=False, track_scale=1,
                robust=False):
    """Track all frames first, then build the smallest canvas that holds the usable ones.

    Tracking runs on frames track_scale times smaller, the result is scaled back to full size.
    """
    h_img, w_img = frames[0].shape[:2]
    track_size = (w_img // track_scale, h_img // track_scale)
    S = np.diag([1 / track_scale, 1 / track_scale, 1.0])
    S_inv = np.diag([float(track_scale), float(track_scale), 1.0])
    track_mask = feature_mask
    if track_scale > 1 and feature_mask is not None:
        track_mask = cv2.resize(feature_mask, track_size, interpolation=cv2.INTER_NEAREST)

    def features(frame):
        small = frame if track_scale == 1 else cv2.resize(frame, track_size, interpolation=cv2.INTER_AREA)
        return _detect_features(small, sift, track_mask)

    # Reuse each frame's features for the next pair instead of computing them twice
    sift = cv2.SIFT_create(nfeatures=4000)
    if robust:
        Hs = _track_translations(frames, feature_mask, track_size, track_scale)
    else:
        Hs = [np.eye(3)]
        features_prev = features(frames[0])
        for idx in range(1, len(frames)):
            features_cur = features(frames[idx])
            H_step = _estimate_homography(features_cur, features_prev, similarity=similarity)
            Hs.append(Hs[-1] @ (S_inv @ H_step @ S))
            features_prev = features_cur
    usable =[is_warp_safe(H, w_img, h_img, min_depth_ratio) for H in Hs]

    corners = np.float32([[0, 0], [w_img, 0], [w_img, h_img], [0, h_img]]).reshape(-1, 1, 2)
    points = np.vstack([cv2.perspectiveTransform(corners, H) for H, ok in zip(Hs, usable) if ok])
    x_min, y_min = np.floor(points.min(axis=(0, 1))).astype(int)
    x_max, y_max = np.ceil(points.max(axis=(0, 1))).astype(int)

    # Never exceed the maximum canvas, centered on frame 0
    margin_x, margin_y = (max_w - w_img) // 2, (max_h - h_img) // 2
    x_min, x_max = max(x_min, -margin_x), min(x_max, w_img + margin_x)
    y_min, y_max = max(y_min, -margin_y), min(y_max, h_img + margin_y)

    T_offset = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float64)
    return Hs, usable, T_offset, int(x_max - x_min), int(y_max - y_min)


def stitch(frames):
    ## Initialization
    h_img, w_img = frames[0].shape[:2]
    # Panorama size
    pano_w, pano_h = w_img * 4, int(h_img * 1.5)

    # Placement of the 1st frame on the left of the panorama
    # T_offset = np.array([
    #     [1, 0, w_img // 2],
    #     [0, 1,  h_img // 4],
    #     [0, 0, 1]
    # ], dtype=np.float32)
    T_offset = np.array([
        [1, 0, 3 * w_img // 2],
        [0, 1, h_img // 4],
        [0, 0, 1]
    ], dtype=np.float32)

    # Set 1st frame on the panorama
    first_warped = cv2.warpPerspective(frames[0], T_offset, (pano_w, pano_h))
    seen_mask = cv2.warpPerspective(
        np.ones((h_img, w_img), dtype=np.uint8) * 255, T_offset, (pano_w, pano_h)
    )

    # Background
    clean_panorama = first_warped.copy()

    # 1st Homoegraphy matrix
    H_t_to_0 = np.eye(3, dtype=np.float32)

    # inner_mask = cv2.erode(
    #     np.ones((h_img, w_img), dtype=np.uint8) * 255,
    #     np.ones((15, 15), np.uint8)
    # )
    inner_mask = cv2.erode(
        np.ones((h_img, w_img), dtype=np.uint8) * 255,
        np.ones((5, 5), np.uint8),
        # borderType=cv2.BORDER_CONSTANT,
        # borderValue=0
    )

    for idx, frame in enumerate(frames):
        print(f"Frame {idx + 1}/{len(frames)}")

        # Get the homeography matrix 
        if idx > 0:
            H_step = get_homeography(frame, frames[idx - 1])
            H_t_to_0 = H_t_to_0 @ H_step
        H_to_pano = T_offset @ H_t_to_0
        # Warp the current frame
        warped_frame = cv2.warpPerspective(frame, H_to_pano, (pano_w, pano_h))

        # Zone where we can blend the frame safely, flags=cv2.INTER_NEAREST remove some black lines
        valid_zone = cv2.warpPerspective(inner_mask, H_to_pano, (pano_w, pano_h), flags=cv2.INTER_NEAREST)
        
        clean_panorama[valid_zone > 0] = warped_frame[valid_zone > 0]
        
        # Update pixels seen in the mask
        seen_mask[valid_zone > 0] = 255

    # Crop the panorama to only keep the part with an actual image
    coords = cv2.findNonZero(seen_mask)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        clean_panorama = clean_panorama[y:y+h, x:x+w]

    return clean_panorama 

def fill_small_holes(panorama, seen_mask, max_gap=15, radius=3):
    """Inpaint small unseen gaps without modifying seen_mask."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max_gap, max_gap))
    closed = cv2.morphologyEx(seen_mask, cv2.MORPH_CLOSE, kernel)
    holes = cv2.bitwise_and(closed, cv2.bitwise_not(seen_mask))

    if not holes.any():
        return panorama
    return cv2.inpaint(panorama, holes, radius, cv2.INPAINT_TELEA)


def _live_view(panorama, warped, valid, x0, y0, width):
    """Whole panorama with the current frame on top, above the clean background."""
    h_pano, w_pano = panorama.shape[:2]
    zoom = width / w_pano
    size = (width, max(round(h_pano * zoom), 1))
    background = cv2.resize(panorama, size, interpolation=cv2.INTER_AREA)
    current = background.copy()

    left, top = min(round(x0 * zoom), width - 1), min(round(y0 * zoom), size[1] - 1)
    frame_w = min(max(round(warped.shape[1] * zoom), 1), width - left)
    frame_h = min(max(round(warped.shape[0] * zoom), 1), size[1] - top)
    small_frame = cv2.resize(warped, (frame_w, frame_h), interpolation=cv2.INTER_AREA)
    small_valid = cv2.resize(valid.astype(np.uint8), (frame_w, frame_h), interpolation=cv2.INTER_NEAREST) > 0
    region = current[top:top + frame_h, left:left + frame_w]
    region[small_valid] = small_frame[small_valid]
    return np.vstack([current, background])

def estimate_panorama_dims(frames: list[np.ndarray]) -> tuple[int, int, np.ndarray]:
    h_img, w_img, _ = frames[0].shape
    f = CYLINDER_FOCAL * w_img
    pano_w = int(2 * np.pi * f)
    pano_h = int(1.5 * h_img)

    return pano_w, pano_h