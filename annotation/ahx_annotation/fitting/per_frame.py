"""Per-frame SMPL-X optimisation in several phases."""

import torch

from .rotation import rotation_6d_to_axis_angle

SHAPE_AND_POSE = ("betas", "transl", "global_orient", "body_pose", "left_hand_pose", "right_hand_pose")
ROTATIONS = ("global_orient", "body_pose", "left_hand_pose", "right_hand_pose")
FACE = ("jaw_pose", "leye_pose", "reye_pose")


def optimize_phase(model, params, keypoints, phase, silhouette_loss=None):
    """Run one optimisation phase on a batch of frames.

    Args:
        model: SMPL-X body model.
        params: ``betas`` (B, 10), ``transl`` (B, 3) and the rotations
            ``global_orient`` (B, 6), ``body_pose`` (B, 21, 6),
            ``left_hand_pose`` / ``right_hand_pose`` (B, 15, 6) in 6D.
        keypoints: (B, 144, 3) target keypoints in meters.
        phase: phase settings (``optimize``, ``num_iterations``,
            ``learning_rate``, ``keypoints``, ``loss_weights``).
        silhouette_loss: callable on the (B, V, 3) vertices, used when the
            ``mask`` weight is not zero.

    Returns:
        The optimised ``params``, plus the axis-angle ``jaw_pose``,
        ``leye_pose`` and ``reye_pose`` (B, 3), which start from zero.
    """
    names = phase["optimize"]
    weights = phase["loss_weights"]
    joints = phase["keypoints"]
    batch_size, device = len(keypoints), keypoints.device

    # The shape and body pose are regularised towards their values at the start of the phase.
    betas_init, body_pose_init = params["betas"], params["body_pose"]

    params = {k: params[k].clone().detach().requires_grad_(k in names) for k in SHAPE_AND_POSE}
    for k in FACE:
        params[k] = torch.zeros(batch_size, 3, device=device, requires_grad=k in names)
    expression = torch.zeros(batch_size, 10, device=device)

    optimizer = torch.optim.Adam([p for p in params.values() if p.requires_grad], lr=phase["learning_rate"])
    for _ in range(phase["num_iterations"]):
        optimizer.zero_grad()
        output = model(
            betas=params["betas"],
            transl=params["transl"],
            expression=expression,
            **{k: rotation_6d_to_axis_angle(params[k]) for k in ROTATIONS},
            **{k: params[k] for k in FACE},
        )

        loss = 0.0
        if weights["keypoints"] != 0.0:
            error = output.joints[:, joints] - keypoints[:, joints]
            loss = loss + weights["keypoints"] * torch.mean(error ** 2)
        if weights["beta_init"] != 0.0:
            loss = loss + weights["beta_init"] * torch.mean((params["betas"] - betas_init) ** 2)
        if weights["theta_init"] != 0.0:
            loss = loss + weights["theta_init"] * torch.mean((params["body_pose"] - body_pose_init) ** 2)
        if weights["mask"] != 0.0:
            loss = loss + weights["mask"] * silhouette_loss(output.vertices)

        loss.backward()
        optimizer.step()

    return {k: v.detach() for k, v in params.items()}


def fit_frames(model, init, keypoints, phases, silhouette_loss):
    """Fit SMPL-X to a batch of frames by running all phases in order.

    Returns axis-angle parameters: ``betas`` (B, 10), ``transl`` (B, 3),
    ``global_orient`` (B, 3), ``body_pose`` (B, 21, 3), ``left_hand_pose`` /
    ``right_hand_pose`` (B, 15, 3), ``jaw_pose`` / ``leye_pose`` / ``reye_pose`` (B, 3).
    """
    params = init
    for phase in phases:
        params = optimize_phase(model, params, keypoints, phase, silhouette_loss)
    return {k: rotation_6d_to_axis_angle(v) if k in ROTATIONS else v for k, v in params.items()}
