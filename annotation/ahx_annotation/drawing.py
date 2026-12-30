"""Drawing of the intermediate results of the pipeline on images (OpenCV, BGR)."""

from typing import Optional

import cv2
import numpy as np

from ahx.constants import HAND_BONES, HAND_JOINTS

from .keypoints import JAW, LEFT_EAR, RIGHT_EAR, TRIANGULATED_SMPLX

# BGR colors
SUBJECT_BOX_COLOR = (0, 255, 0)     # green, as in MMPose
OTHER_BOX_COLOR = (255, 255, 255)   # white; differs from the subject in lightness, not only in hue
BOX_THICKNESS = 2
TORSO_COLOR = (255, 200, 0)
LEFT_ARM_COLOR = (50, 255, 50)
RIGHT_ARM_COLOR = (200, 0, 255)
HEAD_COLOR = (255, 255, 255)
HAND_BONE_COLOR = (200, 200, 200)
BODY_JOINT_COLOR = (255, 0, 0)  # blue
HAND_JOINT_COLOR = (0, 60, 0)   # dark green
MASK_COLOR = (0, 255, 0)

# Bones of the 3D keypoints (SMPL-X joint indices) and their colors.
KEYPOINT_3D_BONES = (
    [((16, 17), TORSO_COLOR), ((1, 16), TORSO_COLOR), ((2, 17), TORSO_COLOR), ((1, 2), TORSO_COLOR),
     ((16, 18), LEFT_ARM_COLOR), ((18, 20), LEFT_ARM_COLOR),
     ((17, 19), RIGHT_ARM_COLOR), ((19, 21), RIGHT_ARM_COLOR),
     ((LEFT_EAR, JAW), HEAD_COLOR), ((RIGHT_EAR, JAW), HEAD_COLOR)]
    + [(bone, HAND_BONE_COLOR) for bone in HAND_BONES]
)
# Colors of the 2D keypoints and their links, as in the COCO-WholeBody visualization of MMPose (BGR).
_BLUE, _GREEN, _ORANGE, _WHITE = (255, 153, 51), (0, 255, 0), (0, 128, 255), (255, 255, 255)
_FINGER_COLORS = (_ORANGE, (255, 153, 255), (255, 178, 102), (51, 51, 255), _GREEN)  # thumb to pinky


def _coco_wholebody_color(index: int):
    """Color of a COCO-WholeBody keypoint: head, left / right body, feet, face, hands."""
    if index <= 4:
        return _BLUE
    if index <= 16:
        return _GREEN if index % 2 else _ORANGE
    if index <= 22:
        return _ORANGE
    if index <= 90:
        return _WHITE
    joint = (index - 91) % 21  # 0 is the wrist, then four joints per finger
    return _WHITE if joint == 0 else _FINGER_COLORS[(joint - 1) // 4]


KEYPOINT_2D_COLORS = tuple(_coco_wholebody_color(i) for i in range(133))
KEYPOINT_2D_LINKS = (
    [((15, 13), _GREEN), ((13, 11), _GREEN), ((5, 7), _GREEN), ((7, 9), _GREEN),
     ((16, 14), _ORANGE), ((14, 12), _ORANGE), ((6, 8), _ORANGE), ((8, 10), _ORANGE),
     ((15, 17), _GREEN), ((15, 18), _GREEN), ((15, 19), _GREEN),
     ((16, 20), _ORANGE), ((16, 21), _ORANGE), ((16, 22), _ORANGE)]
    + [(link, _BLUE) for link in ((11, 12), (5, 11), (6, 12), (5, 6), (1, 2), (0, 1), (0, 2),
                                  (1, 3), (2, 4), (3, 5), (4, 6))]
    + [((wrist + (0 if k == 0 else 4 * f + k), wrist + 4 * f + k + 1), _FINGER_COLORS[f])
       for wrist in (91, 112) for f in range(5) for k in range(4)]
)


def _point(xy) -> tuple:
    return tuple(int(round(float(v))) for v in xy)


def _drawable(*points, limit: float = 1.0e5) -> bool:
    """False for points that are not finite or far outside any image."""
    return all(np.isfinite(p).all() and np.abs(p).max() < limit for p in points)


def draw_label(image, text: str, origin, color=(255, 255, 255), scale: float = 1.0) -> None:
    """Draw text with a dark outline so that it stays readable on any background."""
    font_scale, thickness = 0.7 * scale, max(1, round(2 * scale))
    origin = _point(origin)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0),
                thickness + 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color,
                thickness, cv2.LINE_AA)


def draw_detections(image, boxes: np.ndarray, selected: Optional[int], scale: float = 1.0) -> None:
    """Draw every detected person box with its index.

    The box used as the subject is green, as in MMPose, and the others are white.

    Args:
        boxes: (P, 4) ``x1, y1, x2, y2`` in pixels, in the order of the stage-1 file.
        selected: index of the box used as the subject, or None if there is none.
    """
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        is_subject = index == selected
        color = SUBJECT_BOX_COLOR if is_subject else OTHER_BOX_COLOR
        cv2.rectangle(image, _point((x1, y1)), _point((x2, y2)), color,
                      max(1, round(BOX_THICKNESS * scale)), cv2.LINE_AA)
        label = f"{index} (subject)" if is_subject else str(index)
        draw_label(image, label, (x1 + 8 * scale, min(y1 + 32 * scale, image.shape[0] - 8)), scale=1.2 * scale)


def draw_keypoints_2d(image, keypoints: np.ndarray, scores: np.ndarray,
                      min_score: float = 0.3, scale: float = 1.0) -> None:
    """Draw the whole-body keypoints of one detected person in the colors of MMPose.

    Keypoints whose confidence is below ``min_score`` are left out.

    Args:
        keypoints: (133, 2) COCO-WholeBody keypoints in pixels.
        scores: (133,) keypoint confidences.
    """
    valid = scores >= min_score
    thickness = max(1, round(2 * scale))
    for (a, b), color in KEYPOINT_2D_LINKS:
        if valid[a] and valid[b] and _drawable(keypoints[a], keypoints[b]):
            cv2.line(image, _point(keypoints[a]), _point(keypoints[b]), color, thickness, cv2.LINE_AA)
    for index in np.flatnonzero(valid):
        if _drawable(keypoints[index]):
            radius = max(1, round((5 if index <= 22 else 3) * scale))
            cv2.circle(image, _point(keypoints[index]), radius, KEYPOINT_2D_COLORS[index], -1, cv2.LINE_AA)


def draw_keypoints_3d(image, joints_2d: np.ndarray, valid: np.ndarray, scale: float = 1.0) -> None:
    """Draw projected 3D keypoints and the bones between them.

    The torso, the two arms, and the head have their own bone colors; the
    triangulated joints are large dots and the hand joints small ones.

    Args:
        joints_2d: (144, 2) projected keypoints in pixels (SMPL-X joint order).
        valid: (144,) bool, False for the joints that are not set.
    """
    thickness = max(1, round(2 * scale))
    for (a, b), color in KEYPOINT_3D_BONES:
        if valid[a] and valid[b] and _drawable(joints_2d[a], joints_2d[b]):
            cv2.line(image, _point(joints_2d[a]), _point(joints_2d[b]), color, thickness, cv2.LINE_AA)
    hand_joints = [j for j in HAND_JOINTS if j not in TRIANGULATED_SMPLX]  # the wrists are body joints
    for joints, color, radius in ((hand_joints, HAND_JOINT_COLOR, 4), (TRIANGULATED_SMPLX, BODY_JOINT_COLOR, 7)):
        for j in joints:
            if valid[j] and _drawable(joints_2d[j]):
                cv2.circle(image, _point(joints_2d[j]), max(1, round(radius * scale)), color, -1, cv2.LINE_AA)


def draw_mask_contour(image, mask: np.ndarray, color=MASK_COLOR, scale: float = 1.0) -> None:
    """Draw the outline of a binary mask of the same size as the image."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, color, max(1, round(2 * scale)), cv2.LINE_AA)
