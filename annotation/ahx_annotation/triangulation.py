"""Temporal filtering of 2D keypoints and confidence-weighted triangulation."""

from typing import Tuple

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_coeffs


def interpolate_black_frames(
    keypoints: np.ndarray, scores: np.ndarray, black: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Replace the detections of black (all-zero) frames of one view.

    A black frame is linearly interpolated between the nearest valid frames
    before and after it, or copied from the nearest valid frame at the start
    and the end of the sequence.

    Args:
        keypoints: (T, J, 2) 2D keypoints.
        scores: (T, J) keypoint confidences.
        black: (T,) boolean mask of the black frames.
    """
    keypoints, scores = keypoints.copy(), scores.copy()
    valid = np.flatnonzero(~black)
    if len(valid) == 0:
        return keypoints, scores
    for i in np.flatnonzero(black):
        before, after = valid[valid < i], valid[valid > i]
        if len(before) == 0:
            keypoints[i], scores[i] = keypoints[after[0]], scores[after[0]]
        elif len(after) == 0:
            keypoints[i], scores[i] = keypoints[before[-1]], scores[before[-1]]
        else:
            prev, next_ = before[-1], after[0]
            alpha = (i - prev) / (next_ - prev)
            keypoints[i] = (1 - alpha) * keypoints[prev] + alpha * keypoints[next_]
            scores[i] = (1 - alpha) * scores[prev] + alpha * scores[next_]
    return keypoints, scores


def adaptive_savgol(
    signal: np.ndarray, scores: np.ndarray, w_min: int = 3, w_max: int = 15, polyorder: int = 2
) -> np.ndarray:
    """Savitzky-Golay filter whose window grows as the confidence drops.

    The window length at frame t is ``w_min + (1 - scores[t]) * (w_max - w_min)``,
    truncated, raised to at least ``polyorder + 2`` and forced odd. Frames
    closer to either end of the sequence than half their window are kept as is.

    Args:
        signal: (T,) one coordinate of one keypoint over time.
        scores: (T,) confidence of that keypoint.
    """
    num_frames = len(signal)
    windows = (w_min + (1 - scores) * (w_max - w_min)).astype(int)
    windows = np.maximum(windows, polyorder + 2)
    windows += windows % 2 == 0

    out = signal.copy()
    frames = np.arange(num_frames)
    for window in np.unique(windows):
        half = window // 2
        if num_frames < window:
            continue
        filtered = np.correlate(signal, savgol_coeffs(window, polyorder)[::-1], mode="valid")
        selected = (windows == window) & (frames >= half) & (frames < num_frames - half)
        out[selected] = filtered[frames[selected] - half]
    return out


def triangulate(
    projections: np.ndarray, points: np.ndarray, confidences: np.ndarray
) -> np.ndarray:
    """Confidence-weighted linear triangulation (DLT).

    Each view contributes the two rows ``c * (u * P[2] - P[0])`` and
    ``c * (v * P[2] - P[1])``; the 3D point is the right singular vector of the
    smallest singular value.

    Args:
        projections: (V, 3, 4) projection matrices.
        points: (V, ..., 2) 2D points in pixels.
        confidences: (V, ...) confidence of each 2D point.

    Returns:
        (..., 3) triangulated points, in the world units of the projections.
    """
    num_views = len(projections)
    P = projections.reshape((num_views,) + (1,) * (points.ndim - 2) + (3, 4))
    A = confidences[..., None, None] * (points[..., None] * P[..., 2:3, :] - P[..., :2, :])
    A = np.moveaxis(A, 0, -3)  # (..., V, 2, 4)
    A = A.reshape(A.shape[:-3] + (2 * num_views, 4))
    point = np.linalg.svd(A, full_matrices=False)[2][..., 3, :]
    return point[..., :3] / point[..., 3:]


def hampel_filter(
    points: np.ndarray, window: int = 7, num_sigmas: float = 3.0, min_distance: float = 10.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Replace the temporal outliers of 3D trajectories (Hampel filter).

    A point is an outlier when its distance to the running median of its
    trajectory exceeds ``num_sigmas`` robust standard deviations (1.4826 times
    the running median of that distance) and ``min_distance``. Outliers are
    linearly interpolated from the other frames of the trajectory.

    Args:
        points: (T, J, 3) trajectories of J points.
        window: length of the running median in frames (odd).
        min_distance: smallest deviation treated as an outlier, in the units of ``points``.

    Returns:
        The filtered (T, J, 3) trajectories and the (T, J) boolean outlier mask.
    """
    median = median_filter(points, size=(window, 1, 1), mode="nearest")
    distance = np.linalg.norm(points - median, axis=-1)
    scale = 1.4826 * median_filter(distance, size=(window, 1), mode="nearest")
    outliers = distance > np.maximum(num_sigmas * scale, min_distance)

    filtered = points.copy()
    frames = np.arange(len(points))
    for joint in np.flatnonzero(outliers.any(axis=0)):
        bad = outliers[:, joint]
        if bad.all():
            continue
        for coord in range(points.shape[-1]):
            filtered[bad, joint, coord] = np.interp(
                frames[bad], frames[~bad], points[~bad, joint, coord])
    return filtered, outliers
