"""Per-frame inputs of the SMPL-X fitting, read directly from the pipeline outputs."""

import json

import cv2
import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_rotation_6d
from torch.utils.data import Dataset

from ahx.constants import EXO_VIEW_NAMES

from ..io import load_pose_instance, person_index_of
from ..paths import DataPaths
from .rotation import axis_angle_to_rotation_6d

# SMPL-X joints whose mean initialises the translation.
LEFT_HIP, RIGHT_HIP, LEFT_SHOULDER, RIGHT_SHOULDER = 1, 2, 16, 17


def load_keypoints_3d(path) -> np.ndarray:
    """Read (144, 3) keypoints in world coordinates [mm]."""
    with open(path) as f:
        return np.asarray(json.load(f), dtype=np.float64)


def load_person_mask(paths: DataPaths, view: str, frame_id: str, bbox: np.ndarray, size: int) -> np.ndarray:
    """Union of the two SAM2 masks, cropped to the person box and resized to (size, size).

    Returns a uint8 array with values 0/1.
    """
    masks = []
    for mask_dir in (paths.mask_bbox_dir, paths.mask_ego_points_dir):
        path = mask_dir / view / f"{frame_id}.png"
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(path)
        masks.append(mask > 0)
    mask = (masks[0] | masks[1]).astype(np.uint8)

    height, width = mask.shape
    x1, y1 = max(0, int(bbox[0])), max(0, int(bbox[1]))
    x2, y2 = min(int(bbox[2]), width), min(int(bbox[3]), height)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid person box for {paths.sequence}/{view}/{frame_id}: {bbox}")
    return cv2.resize(mask[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_NEAREST)


class FrameDataset(Dataset):
    """Initial SMPL-X parameters, target keypoints, person boxes and masks of each frame.

    Rotations are returned in the 6D representation, keypoints in meters. The
    global orientation estimated in the camera frame of ``init_view`` is moved
    to world coordinates, and the translation is initialised with the mean of
    the hip and shoulder keypoints.
    """

    def __init__(self, paths: DataPaths, frame_ids, cameras, init_view: str,
                 person_index: dict, mask_size: int):
        self.paths = paths
        self.frame_ids = list(frame_ids)
        self.init_view = init_view
        self.init_rotation = torch.from_numpy(cameras[init_view].R.T)
        self.person_index = person_index
        self.mask_size = mask_size

    def __len__(self):
        return len(self.frame_ids)

    def __getitem__(self, idx):
        paths, frame_id = self.paths, self.frame_ids[idx]

        with open(paths.smplx_init_dir / self.init_view / f"{frame_id}.json") as f:
            init = {k: torch.tensor(v, dtype=torch.float64) for k, v in json.load(f)["smplx"].items()}
        global_orient = self.init_rotation @ axis_angle_to_matrix(init["global_orient"].reshape(3))

        keypoints = load_keypoints_3d(paths.keypoints_3d_head_replaced_dir / f"{frame_id}.json") / 1000.0
        transl = (keypoints[LEFT_HIP] + keypoints[RIGHT_HIP]
                  + keypoints[LEFT_SHOULDER] + keypoints[RIGHT_SHOULDER]) / 4.0

        bboxes, masks = {}, {}
        for view in EXO_VIEW_NAMES:
            index = person_index_of(self.person_index, paths.sequence, view, frame_id)
            bbox, _, _ = load_pose_instance(paths.keypoints_2d_dir / view / f"{frame_id}.json", index)
            bboxes[view] = bbox
            masks[view] = load_person_mask(paths, view, frame_id, bbox, self.mask_size)

        return {
            "betas": init["betas"].reshape(10).numpy(),
            "transl": transl,
            "global_orient": matrix_to_rotation_6d(global_orient).numpy(),
            "body_pose": axis_angle_to_rotation_6d(init["body_pose"].reshape(21, 3)).numpy(),
            "left_hand_pose": axis_angle_to_rotation_6d(init["left_hand_pose"].reshape(15, 3)).numpy(),
            "right_hand_pose": axis_angle_to_rotation_6d(init["right_hand_pose"].reshape(15, 3)).numpy(),
            "keypoints_3d": keypoints,
            "bbox": bboxes,
            "mask": masks,
        }
