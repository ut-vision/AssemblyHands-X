"""Readers for the pipeline inputs: 2D detections and AssemblyHands annotations."""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from .paths import HEAD_KEYPOINTS_PATH, PERSON_INDEX_PATH, DataPaths

EXO_IMAGE_SIZE = (1920, 1080)  # width, height of the exocentric images
NUM_COCO_WHOLEBODY_KEYPOINTS = 133


PERSON_INDEX_HEADER = """\
# Index of the subject among the people detected in a frame (sorted by detection score).
# Frames that are not listed: the subject is the first detection (index 0).
# null: the subject is not among the detections of the frame.
"""


def load_person_index(path=PERSON_INDEX_PATH) -> dict:
    """Load ``{sequence: {view: {frame_id: index}}}``.

    The 2D pose estimator may detect several people in a frame. The subject is
    the first detection (index 0) unless this file lists another index.
    ``null`` means that the subject is not among the detections of the frame.
    """
    path = Path(path)
    if not path.is_file():
        return {}
    person_index = yaml.safe_load(path.read_text()) or {}
    for sequence, views in person_index.items():
        for view, frames in views.items():
            for frame_id in frames:
                # An unquoted frame id such as 006784 is read as a number by YAML.
                if not (isinstance(frame_id, str) and re.fullmatch(r"\d{6}", frame_id)):
                    raise ValueError(f"{path}: frame id {frame_id!r} of {sequence} {view} "
                                     "must be a quoted 6-digit string")
    return person_index


def save_person_index(path, person_index: dict) -> None:
    """Write ``{sequence: {view: {frame_id: index}}}`` in the format of ``load_person_index``."""
    lines = [PERSON_INDEX_HEADER.rstrip("\n")]
    for sequence, views in person_index.items():
        if not any(views.values()):
            continue
        lines.append(f"{sequence}:")
        for view, frames in views.items():
            if not frames:
                continue
            lines.append(f"  {view}:")
            for frame_id, index in sorted(frames.items()):
                lines.append(f'    "{frame_id}": {"null" if index is None else index}')
    Path(path).write_text("\n".join(lines) + "\n")


def load_head_keypoints(sequence: str, path=HEAD_KEYPOINTS_PATH) -> np.ndarray:
    """(3, 3) right ear, left ear and jaw of the subject of a sequence in headset coordinates [mm]."""
    keypoints = yaml.safe_load(Path(path).read_text())[sequence]
    return np.array([keypoints[name] for name in ("right_ear", "left_ear", "jaw")], dtype=float)


def person_index_of(person_index: dict, sequence: str, view: str,
                    frame_id: str) -> Optional[int]:
    """Index of the subject among the detections of a frame, or None when it is not detected."""
    return person_index.get(sequence, {}).get(view, {}).get(frame_id, 0)


def list_frame_ids(directory) -> List[str]:
    """Sorted frame ids (file stems) of the per-frame files in a directory."""
    return sorted(p.stem for p in Path(directory).iterdir() if p.suffix in (".json", ".jpg", ".png"))


def load_pose_instance(json_path, index: Optional[int] = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one detected person from a stage-1 keypoint file.

    When ``index`` is None (the subject is not detected), the box is the whole
    image and the keypoints have zero confidence.

    Returns:
        bbox: (4,) ``x1, y1, x2, y2`` in pixels.
        keypoints: (133, 2) COCO-WholeBody keypoints in pixels.
        scores: (133,) keypoint confidences.
    """
    if index is None:
        return (np.array([0.0, 0.0, *EXO_IMAGE_SIZE]),
                np.zeros((NUM_COCO_WHOLEBODY_KEYPOINTS, 2)),
                np.zeros(NUM_COCO_WHOLEBODY_KEYPOINTS))
    with open(json_path) as f:
        instance = json.load(f)["instance_info"][index]
    return (
        np.asarray(instance["bbox"], dtype=np.float64).reshape(4),
        np.asarray(instance["keypoints"], dtype=np.float64),
        np.asarray(instance["keypoint_scores"], dtype=np.float64),
    )


def load_hand_keypoints_3d(paths: DataPaths) -> Dict[str, np.ndarray]:
    """AssemblyHands 3D hand keypoints: ``{frame_id: (42, 3)}`` in world coordinates [mm]."""
    with open(paths.assemblyhands_annotation("joint_3d")) as f:
        annotations = json.load(f)["annotations"][paths.sequence]
    return {frame_id: np.asarray(a["world_coord"]) for frame_id, a in annotations.items()}


def load_ego_extrinsics(paths: DataPaths) -> Dict[str, Dict[str, np.ndarray]]:
    """Per-frame extrinsics of the headset cameras: ``{frame_id: {camera: (3, 4)}}``.

    Extrinsics map world to camera coordinates with the translation in millimeters.
    A camera is missing from a frame when the headset pose is not available.
    """
    with open(paths.assemblyhands_annotation("ego_calib")) as f:
        extrinsics = json.load(f)["calibration"][paths.sequence]["extrinsics"]
    return {
        frame_id: {camera: np.asarray(Rt) for camera, Rt in cameras.items()}
        for frame_id, cameras in sorted(extrinsics.items())
    }


def camera_center(extrinsics: np.ndarray) -> np.ndarray:
    """Camera position in world coordinates from a (3, 4) world-to-camera matrix."""
    return -extrinsics[:3, :3].T @ extrinsics[:3, 3]
