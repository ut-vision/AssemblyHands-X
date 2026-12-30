"""Stage 1: detect people and estimate their whole-body 2D keypoints with MMPose.

Reads   <data-dir>/images/exo_images_rectified/<sequence>/<view>/<frame_id>.jpg
        <data-dir>/checkpoints/mmpose/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth
        <data-dir>/checkpoints/mmpose/dw-ll_ucoco_384.pth
Writes  <data-dir>/intermediate/keypoints_2d/<sequence>/<view>/<frame_id>.json

People are detected with RTMDet-m and their 133 COCO-WholeBody keypoints are
estimated with DWPose-l (384x288), following the top-down demo of MMPose. Each
output file lists every detected person, sorted by detection score::

    {"instance_info": [{"keypoints": (133, 2), "keypoint_scores": (133,),
                        "bbox": [[x1, y1, x2, y2]], "bbox_score": float}, ...]}

Run in the ``mmpose`` environment (annotation/envs/mmpose). MMPose and the
model configs are taken from the ``annotation/third_party/mmpose`` submodule,
which this script puts on ``sys.path``.

Example:
    uv run --project annotation/envs/mmpose python annotation/1_keypoints_2d/detect_and_estimate_pose.py \
        --sequences nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ahx.constants import EXO_VIEW_NAMES, SEQUENCES
from ahx_annotation.io import list_frame_ids
from ahx_annotation.paths import ANNOTATION_ROOT, DataPaths

MMPOSE_ROOT = ANNOTATION_ROOT / "third_party" / "mmpose"
sys.path.insert(0, str(MMPOSE_ROOT))

from mmdet.apis import inference_detector, init_detector  # noqa: E402
from mmpose.apis import inference_topdown, init_model  # noqa: E402
from mmpose.evaluation.functional import nms  # noqa: E402
from mmpose.structures import merge_data_samples, split_instances  # noqa: E402
from mmpose.utils import adapt_mmdet_pipeline  # noqa: E402

DETECTOR_CONFIG = MMPOSE_ROOT / "demo/mmdetection_cfg/rtmdet_m_640-8xb32_coco-person.py"
POSE_CONFIG = (MMPOSE_ROOT / "configs/wholebody_2d_keypoint/rtmpose/ubody"
               / "rtmpose-l_8xb32-270e_coco-ubody-wholebody-384x288.py")
PERSON_CATEGORY = 0
BBOX_SCORE_THRESHOLD = 0.3
NMS_IOU_THRESHOLD = 0.3


def estimate_instances(detector, pose_estimator, image_path: Path) -> list:
    """Detect the people in one image and estimate their keypoints."""
    detections = inference_detector(detector, str(image_path)).pred_instances.cpu().numpy()
    bboxes = np.concatenate((detections.bboxes, detections.scores[:, None]), axis=1)
    bboxes = bboxes[(detections.labels == PERSON_CATEGORY)
                    & (detections.scores > BBOX_SCORE_THRESHOLD)]
    bboxes = bboxes[nms(bboxes, NMS_IOU_THRESHOLD), :4]

    poses = merge_data_samples(inference_topdown(pose_estimator, str(image_path), bboxes))
    instances = split_instances(poses.get("pred_instances", None))
    for instance in instances:
        instance["bbox_score"] = float(instance["bbox_score"])
    return instances


def main():
    all_sequences = [s for sequences in SEQUENCES.values() for s in sequences]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--sequences", nargs="+", default=all_sequences, help="default: all")
    parser.add_argument("--views", nargs="+", default=list(EXO_VIEW_NAMES),
                        choices=EXO_VIEW_NAMES, metavar="VIEW", help="default: all 8 views")
    parser.add_argument("--detector-checkpoint", type=Path, default=None,
                        help="default: <data-dir>/checkpoints/mmpose/"
                             "rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth")
    parser.add_argument("--pose-checkpoint", type=Path, default=None,
                        help="default: <data-dir>/checkpoints/mmpose/dw-ll_ucoco_384.pth")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    checkpoint_dir = args.data_dir / "checkpoints" / "mmpose"
    detector_checkpoint = args.detector_checkpoint or (
        checkpoint_dir / "rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth")
    pose_checkpoint = args.pose_checkpoint or checkpoint_dir / "dw-ll_ucoco_384.pth"

    detector = init_detector(str(DETECTOR_CONFIG), str(detector_checkpoint), device=args.device)
    detector.cfg = adapt_mmdet_pipeline(detector.cfg)
    pose_estimator = init_model(str(POSE_CONFIG), str(pose_checkpoint), device=args.device)

    for sequence in args.sequences:
        paths = DataPaths(args.data_dir, sequence)
        for view in args.views:
            output_dir = paths.keypoints_2d_dir / view
            output_dir.mkdir(parents=True, exist_ok=True)
            for frame_id in tqdm(list_frame_ids(paths.image_dir / view),
                                 desc=f"{sequence[:45]} {view}"):
                instances = estimate_instances(detector, pose_estimator,
                                               paths.image(view, frame_id))
                with open(output_dir / f"{frame_id}.json", "w") as f:
                    json.dump({"instance_info": instances}, f, indent="\t")


if __name__ == "__main__":
    main()
