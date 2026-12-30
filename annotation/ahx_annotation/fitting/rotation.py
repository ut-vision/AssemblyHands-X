"""Rotation conversions used by the SMPL-X fitting."""

import numpy as np
from pytorch3d.transforms import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)
from scipy.spatial.transform import Rotation, Slerp


def axis_angle_to_rotation_6d(axis_angle):
    """(..., 3) axis-angle tensor -> (..., 6) continuous 6D rotation."""
    return matrix_to_rotation_6d(axis_angle_to_matrix(axis_angle))


def rotation_6d_to_axis_angle(rotation_6d):
    """(..., 6) continuous 6D rotation tensor -> (..., 3) axis-angle."""
    return matrix_to_axis_angle(rotation_6d_to_matrix(rotation_6d))


def slerp_axis_angle(a: np.ndarray, b: np.ndarray, ratio: float) -> np.ndarray:
    """Spherical interpolation between axis-angle arrays of shape (3,) or (J, 3)."""
    out = np.empty_like(a).reshape(-1, 3)
    for j, (a_j, b_j) in enumerate(zip(a.reshape(-1, 3), b.reshape(-1, 3))):
        slerp = Slerp([0, 1], Rotation.from_rotvec([a_j, b_j]))
        out[j] = slerp([ratio]).as_rotvec()[0]
    return out.reshape(a.shape)
