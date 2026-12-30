"""Per-sequence SMPL-X refinement: shared shape and temporally smooth motion."""

import json

import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_quaternion
from scipy.ndimage import median_filter

from ahx.constants import SMPLX_PARAM_SHAPES

from .rotation import axis_angle_to_rotation_6d, rotation_6d_to_axis_angle, slerp_axis_angle

ROTATIONS = ("global_orient", "body_pose", "left_hand_pose", "right_hand_pose")
PARAM_SHAPES = {"betas": (10,), **SMPLX_PARAM_SHAPES}
# First finger joint of each hand and the fingertips, in the order of the fingers
# in the hand pose (index, middle, pinky, ring, thumb, three joints each).
FIRST_FINGER_JOINT = {"left_hand_pose": 25, "right_hand_pose": 40}
FINGERTIPS = {"left_hand_pose": [67, 68, 70, 69, 66], "right_hand_pose": [72, 73, 75, 74, 71]}


def split_ranges(num_frames: int, num_splits: int, overlap: int = 0):
    """Contiguous ``(start, end)`` ranges; the first splits take the remainder.

    With ``overlap``, consecutive ranges share this many frames (half taken
    from each side of the cut).
    """
    size, remainder = divmod(num_frames, num_splits)
    ranges, start = [], 0
    for i in range(num_splits):
        end = start + size + (1 if i < remainder else 0)
        ranges.append((max(start - overlap // 2, 0), min(end + overlap - overlap // 2, num_frames)))
        start = end
    return ranges


def merge_parts(parts, ranges, num_frames):
    """Join the results of consecutive parts of a sequence: ``{name: (N, ...) float32}``.

    In the frames shared by two parts, the parameters are interpolated
    (linearly, or spherically for rotations) with a ratio that moves from the
    earlier part to the later part across the shared frames.
    """
    merged = {k: np.empty((num_frames,) + shape, dtype=np.float32) for k, shape in SMPLX_PARAM_SHAPES.items()}
    for index, (part, (start, end)) in enumerate(zip(parts, ranges)):
        for k in merged:
            merged[k][start:end] = part[k]
        if index == 0:
            continue
        previous, (previous_start, previous_end) = parts[index - 1], ranges[index - 1]
        for i in range(start, previous_end):
            ratio = (i - start + 1) / (previous_end - start + 1)
            for k in merged:
                a, b = previous[k][i - previous_start], part[k][i - start]
                merged[k][i] = slerp_axis_angle(a, b, ratio) if k in ROTATIONS else a * (1 - ratio) + b * ratio
    return merged


def load_per_frame_params(directory, frame_ids):
    """Stack the per-frame fitting results: ``{name: (N, ...) float32}``."""
    params = {k: np.empty((len(frame_ids),) + shape, dtype=np.float32) for k, shape in PARAM_SHAPES.items()}
    for i, frame_id in enumerate(frame_ids):
        with open(directory / f"{frame_id}.json") as f:
            frame = json.load(f)
        for k, shape in PARAM_SHAPES.items():
            params[k][i] = np.asarray(frame[k], dtype=np.float32).reshape(shape)
    return params


def repair_nan_frames(params, loaded):
    """Replace the frames that contain NaN, in place.

    Every parameter of such a frame is interpolated between the nearest
    previous and next frames whose value of that parameter in ``loaded`` is
    valid (linearly, or spherically for rotations), or copied when only one of
    them exists.
    """
    num_frames = len(params["transl"])
    valid = {k: ~np.isnan(v.reshape(num_frames, -1)).any(axis=1) for k, v in loaded.items()}
    has_nan = np.zeros(num_frames, dtype=bool)
    for v in params.values():
        has_nan |= np.isnan(v.reshape(num_frames, -1)).any(axis=1)

    for i in np.flatnonzero(has_nan):
        for k in params:
            previous = np.flatnonzero(valid[k][:i])
            following = np.flatnonzero(valid[k][i + 1:]) + i + 1
            if len(previous) == 0 and len(following) == 0:
                continue
            if len(previous) == 0:
                params[k][i] = loaded[k][following[0]]
            elif len(following) == 0:
                params[k][i] = loaded[k][previous[-1]]
            else:
                p, n = previous[-1], following[0]
                ratio = float(i - p) / float(n - p)
                if k in ROTATIONS:
                    params[k][i] = slerp_axis_angle(loaded[k][p], loaded[k][n], ratio)
                else:
                    params[k][i] = loaded[k][p] * (1 - ratio) + loaded[k][n] * ratio
    return int(has_nan.sum())


@torch.no_grad()
def smplx_joints_mm(model, params, batch_size=512):
    """SMPL-X joints (N, 144, 3) in millimeters of axis-angle ``params`` tensors."""
    joints = []
    for start in range(0, len(params["transl"]), batch_size):
        chunk = {k: v[start:start + batch_size] for k, v in params.items()}
        zeros = torch.zeros_like(chunk["transl"])
        output = model(jaw_pose=zeros, leye_pose=zeros, reye_pose=zeros,
                       expression=torch.zeros_like(chunk["betas"]), **chunk)
        joints.append(output.joints * 1000.0)
    return torch.cat(joints)


def find_outlier_frames(model, params, cfg, device):
    """Frames whose per-frame fit jumped away from the fits of the neighbouring frames.

    The per-frame optimisation occasionally converges to a different solution
    than in the neighbouring frames. A frame is an outlier when one of the
    joints ``cfg["keypoints"]`` is farther than ``cfg["max_distance"]`` [mm]
    from the median of its positions over ``cfg["window"]`` frames.

    Args:
        params: per-frame fitting results without NaN, ``{name: (N, ...) array}``.

    Returns:
        (N,) boolean mask.
    """
    tensors = {k: torch.from_numpy(v).to(device) for k, v in params.items()}
    joints = smplx_joints_mm(model, tensors)[:, cfg["keypoints"]].cpu().numpy()
    median = median_filter(joints, size=(cfg["window"], 1, 1), mode="nearest")
    return np.linalg.norm(joints - median, axis=-1).max(axis=1) > cfg["max_distance"]


def hand_pose_means(model):
    """Mean hand poses of SMPL-X, which the model adds to the hand poses: ``{name: (15, 3)}``."""
    return {"left_hand_pose": model.left_hand_mean.detach().reshape(15, 3),
            "right_hand_pose": model.right_hand_mean.detach().reshape(15, 3)}


def finger_bone_axes(model):
    """Unit vector from each finger joint to the next one in the flat hand: ``{name: (15, 3)}``."""
    means = hand_pose_means(model)
    device = means["left_hand_pose"].device
    zeros = {k: torch.zeros((1,) + shape, device=device) for k, shape in PARAM_SHAPES.items()}
    zeros.update({k: -v[None] for k, v in means.items()})
    joints = smplx_joints_mm(model, zeros)[0].detach()
    axes = {}
    for name, first in FIRST_FINGER_JOINT.items():
        chains = torch.tensor([[first + 3 * finger + i for i in range(3)] + [FINGERTIPS[name][finger]]
                               for finger in range(5)], device=device)
        bones = (joints[chains[:, 1:]] - joints[chains[:, :-1]]).reshape(15, 3)
        axes[name] = bones / bones.norm(dim=-1, keepdim=True)
    return axes


def finger_twist(axis_angle, axes):
    """Sine of half the twist angle of each finger joint about its bone."""
    quaternion = axis_angle_to_quaternion(axis_angle)
    real, along = quaternion[..., 0], (quaternion[..., 1:] * axes).sum(dim=-1)
    return along * torch.sign(real + 1e-12) / torch.sqrt(along ** 2 + real ** 2 + 1e-8)


def fit_sequence(model, per_frame, keypoints_mm, cfg, device, fixed_betas=None):
    """Refine the per-frame fits of consecutive frames jointly.

    Args:
        model: SMPL-X body model.
        per_frame: per-frame fitting results ``{name: (N, ...) float32 array}``
            (axis-angle rotations), may contain NaN frames. NaN frames and
            outlier frames (see :func:`find_outlier_frames`) are interpolated
            from their neighbours before the optimisation.
        keypoints_mm: (N, 144, 3) keypoints in millimeters; only the joints
            ``cfg["anchors"]["keypoints_3d"]`` are used.
        cfg: settings (see ``configs/fit_per_sequence.yaml``).
        fixed_betas: (10,) shape to keep fixed, e.g. the result of the previous
            part of a long sequence; by default the shape is optimised starting
            from the mean of the per-frame shapes.

    Returns:
        ``betas`` (10,) and the per-frame ``transl`` (N, 3), ``global_orient``
        (N, 3), ``body_pose`` (N, 21, 3), ``left_hand_pose`` / ``right_hand_pose``
        (N, 15, 3) as float32 arrays, and the number of interpolated frames
        (NaN frames and outlier frames).
    """
    params = {k: v.copy() for k, v in per_frame.items()}
    if fixed_betas is not None:
        params["betas"][:] = fixed_betas
    num_repaired = repair_nan_frames(params, per_frame)
    if cfg.get("outlier_frames"):
        outliers = find_outlier_frames(model, params, cfg["outlier_frames"], device)
        without_outliers = {k: v.copy() for k, v in params.items()}
        for v in without_outliers.values():
            v[outliers] = np.nan
        params = {k: v.copy() for k, v in without_outliers.items()}
        num_repaired += repair_nan_frames(params, without_outliers)
    init = {k: torch.from_numpy(v).to(device) for k, v in params.items()}
    num_frames = len(init["transl"])

    # Anchors: the joints of the per-frame fits, or the 3D keypoints for some joints. Some joints have none.
    from_keypoints = cfg["anchors"]["keypoints_3d"]
    targets = smplx_joints_mm(model, init)
    targets[:, from_keypoints] = torch.from_numpy(keypoints_mm[:, from_keypoints]).to(device, torch.float32)
    anchored = torch.ones(targets.shape[1], device=device)
    anchored[cfg["anchors"]["excluded"]] = 0

    if fixed_betas is not None:
        betas = torch.as_tensor(fixed_betas, dtype=torch.float32, device=device).reshape(1, 10).clone()
    else:
        betas = init["betas"].mean(dim=0, keepdim=True)
    betas_init = betas.clone()
    betas.requires_grad_(fixed_betas is None)
    transl = init["transl"].clone().requires_grad_(True)
    rotations = {k: axis_angle_to_rotation_6d(init[k]).requires_grad_(True) for k in ROTATIONS}
    body_pose_init = rotation_6d_to_axis_angle(rotations["body_pose"].detach())

    weights = cfg["loss_weights"]
    strong_joints = torch.tensor(cfg["strongly_smoothed_keypoints"], device=device)
    strong_coefficient = cfg["strongly_smoothed_coefficient"]
    hand_means = hand_pose_means(model)
    bone_axes = finger_bone_axes(model)
    mean_twist = {k: finger_twist(hand_means[k], bone_axes[k]) for k in hand_means}
    zeros = torch.zeros(num_frames, 3, device=device)
    expression = torch.zeros(num_frames, 10, device=device)

    optimized = ([betas] if fixed_betas is None else []) + [transl, *rotations.values()]
    optimizer = torch.optim.Adam(optimized, lr=cfg["learning_rate"])
    for _ in range(cfg["num_iterations"]):
        optimizer.zero_grad()
        theta = {k: rotation_6d_to_axis_angle(v) for k, v in rotations.items()}
        output = model(betas=betas.expand(num_frames, -1), transl=transl, jaw_pose=zeros,
                       leye_pose=zeros, reye_pose=zeros, expression=expression, **theta)
        joints = output.joints * 1000.0

        loss_keypoints = (((joints - targets) ** 2) * anchored[None, :, None]).mean()
        velocity = joints[1:] - joints[:-1]
        loss_smooth = (velocity ** 2).mean()
        loss_smooth = loss_smooth + (strong_coefficient - 1.0) * (velocity[:, strong_joints] ** 2).mean()
        loss_theta = ((theta["body_pose"] - body_pose_init) ** 2).mean()
        loss_hand_pose = sum((theta[k] ** 2).mean() for k in hand_means)
        loss_hand_twist = sum(((finger_twist(theta[k] + hand_means[k], bone_axes[k]) - mean_twist[k]) ** 2).mean()
                              for k in hand_means)
        loss = (weights["keypoints_anchor"] * loss_keypoints
                + weights["keypoints_smoothness"] * loss_smooth
                + weights["theta_init"] * loss_theta
                + weights["hand_pose"] * loss_hand_pose
                + weights["hand_twist"] * loss_hand_twist)
        if fixed_betas is None:
            loss = loss + weights["beta_init"] * ((betas - betas_init) ** 2).mean()

        loss.backward()
        optimizer.step()

    result = {"betas": betas.detach()[0], "transl": transl.detach()}
    result.update({k: rotation_6d_to_axis_angle(v.detach()) for k, v in rotations.items()})
    return {k: v.cpu().numpy() for k, v in result.items()}, num_repaired
