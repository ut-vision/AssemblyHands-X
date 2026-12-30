"""Stage 4: segment the subject in the exocentric images with SAM 2.

Reads   <data-dir>/images/exo_images_rectified/<sequence>/<view>/<frame_id>.jpg
        <data-dir>/intermediate/keypoints_2d/<sequence>/<view>/<frame_id>.json   (stage 1)
        <data-dir>/videos/exo_videos/<sequence>/calib.txt
        <data-dir>/annotations/assemblyhands/<split>/assemblyhands_<split>_ego_calib_v1-1.json
        <data-dir>/checkpoints/sam2/sam2.1_hiera_large.pt
Writes  <data-dir>/intermediate/masks/bbox/<sequence>/<view>/<frame_id>.png
        <data-dir>/intermediate/masks/ego_points/<sequence>/<view>/<frame_id>.png

Two masks are predicted per image, each the best of the three SAM 2 proposals:

- ``bbox``: prompted with the bounding box of the subject from stage 1 (the
  whole image if nobody was detected).
- ``ego_points``: prompted with the positions of the four headset cameras
  projected into the image. The mask is empty when the headset pose is missing
  for one of the cameras or wrong (a tracking failure, see
  ``ahx_annotation.headset.invalid_pose_frames``), or when all four points fall
  outside the image.

Masks are single-channel PNG files with values 0 and 255.

Run in the ``sam2`` environment (annotation/envs/sam2). SAM 2 and its model
config are taken from the ``annotation/third_party/sam2`` submodule, which this
script puts on ``sys.path``.

Example:
    uv run --project annotation/envs/sam2 python annotation/4_smplx_fitting/estimate_masks.py \
        --sequences nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from ahx.camera import Camera, load_calib
from ahx.constants import EXO_VIEW_NAMES, SEQUENCES
from ahx_annotation.headset import drop_invalid_poses
from ahx_annotation.io import (
    camera_center,
    list_frame_ids,
    load_ego_extrinsics,
    load_person_index,
    load_pose_instance,
    person_index_of,
)
from ahx_annotation.paths import ANNOTATION_ROOT, PERSON_INDEX_PATH, DataPaths

sys.path.insert(0, str(ANNOTATION_ROOT / "third_party" / "sam2"))

from sam2.build_sam import build_sam2  # noqa: E402
from sam2.sam2_image_predictor import SAM2ImagePredictor  # noqa: E402

MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
NUM_HEADSET_CAMERAS = 4


def best_mask(masks: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """The highest-scoring mask proposal as a 0/255 image."""
    return (masks[np.argmax(scores)] > 0.5).astype(np.uint8) * 255


def project_headset_cameras(ego_extrinsics: dict, camera: Camera):
    """Project the headset camera centers into an exocentric view.

    Returns the (4, 2) pixel coordinates, or None if a headset camera has no pose.
    """
    if len(ego_extrinsics) != NUM_HEADSET_CAMERAS:
        return None
    centers = np.stack([camera_center(ego_extrinsics[name]) for name in sorted(ego_extrinsics)])
    return camera.world_to_image(centers / 1000.0)  # mm -> m


def main():
    all_sequences = [s for sequences in SEQUENCES.values() for s in sequences]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--sequences", nargs="+", default=all_sequences, help="default: all")
    parser.add_argument("--views", nargs="+", default=list(EXO_VIEW_NAMES),
                        choices=EXO_VIEW_NAMES, metavar="VIEW", help="default: all 8 views")
    parser.add_argument("--person-index", type=Path, default=PERSON_INDEX_PATH)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="default: <data-dir>/checkpoints/sam2/sam2.1_hiera_large.pt")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    checkpoint = args.checkpoint or args.data_dir / "checkpoints" / "sam2" / "sam2.1_hiera_large.pt"
    predictor = SAM2ImagePredictor(build_sam2(MODEL_CONFIG, str(checkpoint), device=args.device))
    person_index = load_person_index(args.person_index)

    for sequence in args.sequences:
        paths = DataPaths(args.data_dir, sequence)
        cameras = load_calib(paths.calib)
        ego_extrinsics, _ = drop_invalid_poses(load_ego_extrinsics(paths))
        for view in args.views:
            (paths.mask_bbox_dir / view).mkdir(parents=True, exist_ok=True)
            (paths.mask_ego_points_dir / view).mkdir(parents=True, exist_ok=True)
            for frame_id in tqdm(list_frame_ids(paths.image_dir / view),
                                 desc=f"{sequence[:45]} {view}"):
                image = cv2.cvtColor(cv2.imread(str(paths.image(view, frame_id))),
                                     cv2.COLOR_BGR2RGB)
                height, width = image.shape[:2]
                try:
                    bbox, _, _ = load_pose_instance(
                        paths.keypoints_2d_dir / view / f"{frame_id}.json",
                        person_index_of(person_index, sequence, view, frame_id))
                except IndexError:  # nobody was detected
                    bbox = np.array([0.0, 0.0, width, height])
                points = project_headset_cameras(ego_extrinsics.get(frame_id, {}), cameras[view])

                with torch.inference_mode():
                    predictor.set_image(image)
                    masks, scores, _ = predictor.predict(
                        box=bbox.astype(np.float32), multimask_output=True)
                    mask_bbox = best_mask(masks, scores)

                    mask_ego_points = np.zeros((height, width), dtype=np.uint8)
                    if points is not None and np.any(
                            (points >= 0).all(axis=1) & (points < (width, height)).all(axis=1)):
                        masks, scores, _ = predictor.predict(
                            point_coords=points, point_labels=np.ones(len(points), dtype=np.int64),
                            multimask_output=True)
                        mask_ego_points = best_mask(masks, scores)

                cv2.imwrite(str(paths.mask_bbox_dir / view / f"{frame_id}.png"), mask_bbox)
                cv2.imwrite(str(paths.mask_ego_points_dir / view / f"{frame_id}.png"),
                            mask_ego_points)


if __name__ == "__main__":
    main()
