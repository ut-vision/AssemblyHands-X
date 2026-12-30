"""Exocentric camera calibration and pinhole projection.

The exocentric videos released with AssemblyHands are rectified, so a plain
pinhole model (no distortion) is used everywhere.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np


@dataclass
class Camera:
    """A calibrated pinhole camera.

    Attributes:
        name: camera name, e.g. ``C10118_rgb``.
        K: (3, 3) intrinsics in pixels.
        R: (3, 3) world-to-camera rotation.
        t: (3,) world-to-camera translation in **meters**.
    """

    name: str
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray

    def world_to_camera(self, points: np.ndarray) -> np.ndarray:
        """Transform (..., 3) world points [m] into the camera frame [m]."""
        return points @ self.R.T + self.t

    def project(self, points_cam: np.ndarray) -> np.ndarray:
        """Project (..., 3) camera-frame points to (..., 2) pixel coordinates."""
        uvw = points_cam @ self.K.T
        return uvw[..., :2] / uvw[..., 2:3]

    def world_to_image(self, points: np.ndarray) -> np.ndarray:
        """Project (..., 3) world points [m] to (..., 2) pixel coordinates."""
        return self.project(self.world_to_camera(points))


def load_calib(calib_txt_path) -> Dict[str, Camera]:
    """Parse an AssemblyHands ``calib.txt`` into ``{camera_name: Camera}``.

    Each camera is described by a block of the form::

        [camera_name]
        [fx   0  cx]      # intrinsics K
        [0   fy  cy]
        [0    0   1]
        [0  0  0  0  0 ]  # ignored
        [R11 R12 R13 t1]  # extrinsics R|t (world -> camera, t in millimeters)
        [R21 R22 R23 t2]
        [R31 R32 R33 t3]

    The translation is converted from millimeters to meters so that it matches
    the SMPL-X annotations. Only the exocentric cameras are returned (headset
    cameras, whose names start with ``HMC``, are skipped).
    """
    lines = [ln.strip() for ln in Path(calib_txt_path).read_text().splitlines()]
    lines = [ln for ln in lines if ln]
    if len(lines) % 8 != 0:
        raise ValueError(f"Unexpected calib.txt layout: {calib_txt_path}")

    cameras = {}
    for i in range(0, len(lines), 8):
        name = lines[i]
        if name.startswith("HMC"):
            continue
        K = np.array([ln.split() for ln in lines[i + 1 : i + 4]], dtype=np.float64)
        Rt = np.array([ln.split() for ln in lines[i + 5 : i + 8]], dtype=np.float64)
        cameras[name] = Camera(name=name, K=K, R=Rt[:, :3], t=Rt[:, 3] / 1000.0)
    return cameras
