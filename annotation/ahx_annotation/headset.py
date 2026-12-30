"""Headset coordinate frame defined by the headset camera positions.

Three of the four headset cameras are used (seen from the front)::

    e2 (right ear side) ------ e1 (left ear side)
    |                          |
    e3 ----------------------- e4 (not used)

    origin  midpoint of e1 and e2
    z-axis  from e1 to e2
    y-axis  from e3 to e2, orthogonalized against the z-axis
    x-axis  y cross z (pointing forward)

The same construction with (left ear, right ear, jaw) in place of (e1, e2, e3)
gives a head frame from three head keypoints.
"""

from typing import Dict, Set, Tuple

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ahx.constants import FRAME_STEP

from .io import camera_center
from .keypoints import HEADSET_CAMERAS


def frame_to_world(e1: np.ndarray, e2: np.ndarray, e3: np.ndarray) -> np.ndarray:
    """(4, 4) transform from the frame defined by three points to world coordinates."""
    z_axis = (e2 - e1) / np.linalg.norm(e2 - e1)
    y_axis = e2 - e3
    y_axis = y_axis - np.dot(y_axis, z_axis) * z_axis
    y_axis = y_axis / np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)

    transform = np.eye(4)
    transform[:3, :3] = np.stack([x_axis, y_axis, z_axis], axis=1)
    transform[:3, 3] = (e1 + e2) / 2.0
    return transform


def world_to_frame(e1: np.ndarray, e2: np.ndarray, e3: np.ndarray) -> np.ndarray:
    """(4, 4) transform from world coordinates to the frame defined by three points."""
    return np.linalg.inv(frame_to_world(e1, e2, e3))


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a (4, 4) rigid transform to (..., 3) points."""
    return points @ transform[:3, :3].T + transform[:3, 3]


def interpolate_pose(pose1: np.ndarray, pose2: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Interpolate two (4, 4) rigid transforms: SLERP for rotation, linear for translation."""
    rotations = Rotation.from_matrix([pose1[:3, :3], pose2[:3, :3]])
    pose = np.eye(4)
    pose[:3, :3] = Slerp([0.0, 1.0], rotations)([alpha]).as_matrix()[0]
    pose[:3, 3] = (1.0 - alpha) * pose1[:3, 3] + alpha * pose2[:3, 3]
    return pose


def headset_to_world(extrinsics: Dict[str, np.ndarray]) -> np.ndarray:
    """Headset pose of one frame from its headset camera extrinsics ``{camera: (3, 4)}``."""
    centers = {}
    for camera in sorted(extrinsics):
        for group, cameras in HEADSET_CAMERAS.items():
            if camera in cameras:
                centers[group] = camera_center(extrinsics[camera])
    missing = sorted(set(HEADSET_CAMERAS) - set(centers))
    if missing:
        raise ValueError(f"No headset camera for {missing}; available: {sorted(extrinsics)}")
    return frame_to_world(centers["e1"], centers["e2"], centers["e3"])


def invalid_pose_frames(
    positions: Dict[str, np.ndarray], max_step: float = 100.0, min_run: int = 15
) -> Set[str]:
    """Frames whose headset pose is a tracking failure.

    The headset tracking occasionally returns a wrong pose for a few frames
    (for example a reset to the identity pose), which shows up as a jump of
    the headset position: the head cannot move more than ``max_step`` [mm] in
    one frame. The frames are cut into runs at these jumps. Runs of at least
    ``min_run`` frames are trusted. A shorter run is trusted only if it
    continues a trusted run, i.e. it lies within ``max_step`` per frame (at
    most twice ``max_step``) of the closest frame of that run; the other short
    runs are reported.

    Args:
        positions: ``{frame_id: (3,)}`` headset positions [mm] of the frames with a pose.
    """
    frame_ids = sorted(positions)
    if len(frame_ids) < 2:
        return set()
    numbers = np.array([int(f) for f in frame_ids]) // FRAME_STEP
    points = np.stack([positions[f] for f in frame_ids])
    speed = np.linalg.norm(np.diff(points, axis=0), axis=1) / np.diff(numbers)
    runs = np.split(np.arange(len(frame_ids)), np.flatnonzero(speed > max_step) + 1)
    trusted = [len(run) >= min_run for run in runs]
    if not any(trusted):
        return set()

    def continues(run, other):
        """Whether the facing ends of two runs are within reach of each other."""
        i, j = (run[-1], other[0]) if run[0] < other[0] else (run[0], other[-1])
        reach = max_step * min(abs(numbers[i] - numbers[j]), 2)
        return np.linalg.norm(points[i] - points[j]) <= reach

    changed = True
    while changed:
        changed = False
        for k, run in enumerate(runs):
            if trusted[k]:
                continue
            before = next((runs[m] for m in range(k - 1, -1, -1) if trusted[m]), None)
            after = next((runs[m] for m in range(k + 1, len(runs)) if trusted[m]), None)
            if any(other is not None and continues(run, other) for other in (before, after)):
                trusted[k] = changed = True
    return {frame_ids[i] for k, run in enumerate(runs) if not trusted[k] for i in run}


def drop_invalid_poses(
    ego_extrinsics: Dict[str, Dict[str, np.ndarray]]
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Set[str]]:
    """Empty the camera dict of the frames with a wrong headset pose.

    Returns the cleaned ``{frame_id: {camera: (3, 4)}}`` and the dropped frame ids.
    Frames without all the cameras that define the headset frame are left as they are.
    """
    positions = {}
    for frame_id, extrinsics in ego_extrinsics.items():
        try:
            positions[frame_id] = headset_to_world(extrinsics)[:3, 3]
        except ValueError:
            continue
    invalid = invalid_pose_frames(positions)
    cleaned = {f: ({} if f in invalid else e) for f, e in ego_extrinsics.items()}
    return cleaned, invalid


def headset_poses(
    ego_extrinsics: Dict[str, Dict[str, np.ndarray]], max_gap: int = 15
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Headset poses of a sequence and the state of the frames without a measured one.

    Wrong poses (see :func:`invalid_pose_frames`) are treated as missing. A gap
    of up to ``max_gap`` frames between two measured poses is filled by
    interpolating them.

    Args:
        ego_extrinsics: ``{frame_id: {camera: (3, 4)}}``; the camera dict of a
            frame is empty when the headset pose is not available.

    Returns:
        poses: ``{frame_id: (4, 4)}`` headset-to-world transform of the frames
            with a measured or an interpolated pose.
        missing: ``{frame_id: state}`` for the frames without a measured pose.
            State 1: the pose was interpolated. State 2: no pose.
    """
    ego_extrinsics, _ = drop_invalid_poses(ego_extrinsics)
    frame_ids = sorted(ego_extrinsics)
    poses = {f: headset_to_world(ego_extrinsics[f]) for f in frame_ids if len(ego_extrinsics[f]) > 0}
    measured = [i for i, f in enumerate(frame_ids) if f in poses]
    missing = {f: 2 for f in frame_ids if f not in poses}
    for before, after in zip(measured[:-1], measured[1:]):
        if not 1 < after - before <= max_gap + 1:
            continue
        for i in range(before + 1, after):
            alpha = (i - before) / (after - before)
            poses[frame_ids[i]] = interpolate_pose(
                poses[frame_ids[before]], poses[frame_ids[after]], alpha)
            missing[frame_ids[i]] = 1
    return poses, missing
