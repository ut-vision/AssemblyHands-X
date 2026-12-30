"""SMPL-X body model helpers."""

import numpy as np
import smplx
import torch

from .constants import NUM_BETAS
from .io import SmplxSequence


def build_smplx_model(model_path, device="cpu"):
    """Create the SMPL-X model with the settings used by the annotations.

    ``model_path`` is the path to ``SMPLX_NEUTRAL.npz`` (or ``.pkl``).
    The model outputs 10475 vertices and 144 joints.
    """
    return smplx.create(
        str(model_path),
        "smplx",
        gender="neutral",
        num_betas=NUM_BETAS,
        use_pca=False,
        flat_hand_mean=False,
        use_face_contour=True,
        batch_size=1,
    ).to(device)


@torch.no_grad()
def forward_smplx(body_model, seq: SmplxSequence, batch_size: int = 64):
    """Run SMPL-X on every frame of ``seq``.

    Returns:
        vertices: (N, 10475, 3) float32, world coordinates in meters.
        joints: (N, 144, 3) float32, world coordinates in meters.
    """
    device = next(body_model.parameters()).device
    vertices, joints = [], []
    for start in range(0, len(seq), batch_size):
        chunk = {
            k: torch.from_numpy(v[start : start + batch_size]).to(device)
            for k, v in seq.params.items()
        }
        b = len(chunk["transl"])
        zeros = torch.zeros((b, 3), device=device)
        output = body_model(
            betas=torch.from_numpy(seq.betas).to(device).expand(b, -1),
            # Face and eyes are not annotated: jaw, eyes and expression are zero.
            jaw_pose=zeros,
            leye_pose=zeros,
            reye_pose=zeros,
            expression=torch.zeros((b, 10), device=device),
            **chunk,
        )
        vertices.append(output.vertices.cpu().numpy())
        joints.append(output.joints.cpu().numpy())
    return np.concatenate(vertices), np.concatenate(joints)
