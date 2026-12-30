"""Mesh rendering (pyrender) and 2D keypoint drawing (OpenCV)."""

import os

import cv2
import numpy as np
import trimesh

from .camera import Camera
from .constants import ARM_JOINTS, HAND_JOINTS, VIS_BONES

MESH_COLOR = (1.0, 193 / 255, 193 / 255, 1.0)  # RGBA, light pink
MESH_ALPHA = 0.8
BONE_COLOR = (255, 255, 255)  # BGR
JOINT_COLOR = (0, 60, 0)  # BGR
# OpenCV camera (x right, y down, z forward) -> OpenGL camera (y up, z backward)
_OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0])


class MeshRenderer:
    """Offscreen renderer that overlays a mesh onto an image.

    pyrender chooses its OpenGL backend at import time, so it is imported here
    after ``PYOPENGL_PLATFORM`` is set (``egl`` unless already specified;
    use ``PYOPENGL_PLATFORM=osmesa`` on machines without a GPU).
    """

    def __init__(self, faces: np.ndarray, egl_device_id=None):
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        if egl_device_id is not None:
            os.environ["EGL_DEVICE_ID"] = str(egl_device_id)
        import pyrender

        self._pyrender = pyrender
        self._faces = faces
        self._renderer = None
        self._size = None
        self._material = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.3, alphaMode="OPAQUE", baseColorFactor=MESH_COLOR
        )

    def overlay(self, image_bgr, vertices_cam, camera: Camera, alpha=MESH_ALPHA):
        """Alpha-blend the mesh (camera-frame vertices, meters) onto ``image_bgr``."""
        pyrender = self._pyrender
        height, width = image_bgr.shape[:2]
        if self._size != (width, height):
            self.close()
            self._renderer = pyrender.OffscreenRenderer(width, height)
            self._size = (width, height)

        mesh = pyrender.Mesh.from_trimesh(
            trimesh.Trimesh(vertices_cam, self._faces, process=False),
            material=self._material,
        )
        K = camera.K
        scene = pyrender.Scene(bg_color=(0, 0, 0, 0), ambient_light=(0.3, 0.3, 0.3))
        scene.add(
            pyrender.IntrinsicsCamera(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2]),
            pose=_OPENCV_TO_OPENGL,
        )
        scene.add(
            pyrender.DirectionalLight(color=np.ones(3), intensity=2.0),
            pose=_OPENCV_TO_OPENGL,
        )
        scene.add(mesh)

        color, _ = self._renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
        color = color.astype(np.float32) / 255.0
        mask = (color[:, :, 3:] > 0) * alpha
        blended = color[:, :, 2::-1] * mask + (image_bgr / 255.0) * (1 - mask)
        return (blended * 255).astype(np.uint8)

    def close(self):
        if self._renderer is not None:
            self._renderer.delete()
            self._renderer = None
            self._size = None


def draw_keypoints(image_bgr, joints_2d, bones=VIS_BONES, scale=None):
    """Draw arm and hand joints of the SMPL-X skeleton.

    Args:
        image_bgr: image to draw on (modified in place and returned).
        joints_2d: (144, 2) projected SMPL-X joints in pixels.
        bones: pairs of SMPL-X joint indices to connect.
        scale: size multiplier; defaults to image height / 1080.
    """
    if scale is None:
        scale = image_bgr.shape[0] / 1080
    pts = np.round(joints_2d).astype(int)
    thickness = max(1, round(2 * scale))
    for a, b in bones:
        cv2.line(image_bgr, tuple(pts[a]), tuple(pts[b]), BONE_COLOR, thickness, cv2.LINE_AA)
    for j in dict.fromkeys(ARM_JOINTS + HAND_JOINTS):
        radius = max(1, round((6 if j in ARM_JOINTS else 4) * scale))
        cv2.circle(image_bgr, tuple(pts[j]), radius, JOINT_COLOR, -1, cv2.LINE_AA)
    return image_bgr
