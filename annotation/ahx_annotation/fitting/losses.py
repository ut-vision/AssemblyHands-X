"""Silhouette loss between the rendered SMPL-X mesh and the SAM2 person masks."""

import numpy as np
import torch
from pytorch3d.renderer import (
    BlendParams,
    MeshRasterizer,
    MeshRenderer,
    RasterizationSettings,
    SoftSilhouetteShader,
)
from pytorch3d.structures import Meshes
from pytorch3d.utils import cameras_from_opencv_projection


def faces_without_body_parts(model, excluded_joints) -> torch.Tensor:
    """Mesh faces (F, 3) int64 without the body parts of the given joints.

    A vertex belongs to the joint with its largest skinning weight; a face is
    dropped when one of its vertices belongs to an excluded joint.
    """
    faces = torch.from_numpy(model.faces.astype(np.int64))
    if not excluded_joints:
        return faces
    vertex_joint = model.lbs_weights.argmax(dim=1).cpu()
    excluded = torch.isin(vertex_joint[faces], torch.tensor(list(excluded_joints))).any(dim=1)
    return faces[~excluded]


class SilhouetteLoss:
    """One-sided silhouette loss over all views of a batch of frames.

    The mesh is rendered into the person box of every view (resized to a square
    image) and only the rendered pixels that fall outside the mask are penalised,
    because the mask may miss occluded body parts. Body parts that are hidden
    in most views (the legs under the table) are left out of ``faces``, see
    :func:`faces_without_body_parts`; otherwise the loss pushes them, and the
    torso with them, into the mask.

    Args:
        faces: (F, 3) int64 mesh faces.
        cameras: ``{view: ahx.camera.Camera}``.
        bboxes: ``{view: (B, 4)}`` person boxes ``x1, y1, x2, y2`` in pixels.
        masks: ``{view: (B, S, S)}`` person masks (0/1) cropped to the boxes.
        cfg: renderer settings (``image_size``, ``sigma``, ``gamma``,
            ``background_color``, ``faces_per_pixel``, ``bin_size``).
    """

    def __init__(self, faces, cameras, bboxes, masks, cfg, device):
        size = cfg["image_size"]
        self.num_views = len(bboxes)

        K, R, T, background = [], [], [], []
        for view, view_bboxes in bboxes.items():
            camera = cameras[view]
            for (x1, y1, x2, y2), mask in zip(view_bboxes.tolist(), masks[view]):
                # Intrinsics of the box crop resized to (size, size).
                scale_x = float(size) / max(x2 - x1, 1.0)
                scale_y = float(size) / max(y2 - y1, 1.0)
                k = camera.K.copy()
                k[0, 2] -= x1
                k[1, 2] -= y1
                k[0, 0] *= scale_x
                k[1, 1] *= scale_y
                k[0, 2] *= scale_x
                k[1, 2] *= scale_y
                K.append(k)
                R.append(camera.R)
                T.append(camera.t * 1000.0)  # the mesh is rendered in millimeters
                background.append(1 - mask)

        def to_tensor(arrays):
            return torch.tensor(np.stack(arrays), dtype=torch.float32, device=device)

        self.background = torch.stack(background).to(device)
        num_images = len(K)
        pytorch3d_cameras = cameras_from_opencv_projection(
            R=to_tensor(R),
            tvec=to_tensor(T),
            camera_matrix=to_tensor(K),
            image_size=torch.tensor([[size, size]], dtype=torch.float32, device=device).repeat(num_images, 1),
        )
        self.renderer = MeshRenderer(
            rasterizer=MeshRasterizer(
                cameras=pytorch3d_cameras,
                raster_settings=RasterizationSettings(
                    image_size=(size, size),
                    blur_radius=np.log(1.0 / cfg["sigma"] - 1.0) * cfg["sigma"],
                    faces_per_pixel=cfg["faces_per_pixel"],
                    bin_size=cfg["bin_size"],
                ),
            ),
            shader=SoftSilhouetteShader(
                blend_params=BlendParams(
                    sigma=cfg["sigma"],
                    gamma=cfg["gamma"],
                    background_color=cfg["background_color"],
                )
            ),
        )
        self.faces = faces.to(device).expand(num_images, -1, -1)

    def __call__(self, vertices):
        """vertices: (B, V, 3) in meters, world coordinates."""
        verts = (vertices * 1000.0).repeat(self.num_views, 1, 1)
        silhouettes = self.renderer(Meshes(verts=verts, faces=self.faces))[..., 3]
        return ((silhouettes * self.background) ** 2).sum() / self.background.numel()
