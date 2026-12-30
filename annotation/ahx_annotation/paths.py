"""Locations of the inputs, intermediate results and outputs of the pipeline.

Everything lives under one data directory (``data`` by default)::

    data
    ├── videos/exo_videos/<sequence>/{<view>.mp4, calib.txt, crop_bbox.json}   input
    ├── annotations/assemblyhands/<split>/assemblyhands_<split>_*_v1-1.json    input
    ├── body_models/smplx/SMPLX_NEUTRAL.npz                                    input
    ├── checkpoints/{mmpose,smplest_x,sam2}/                                   input
    ├── images/exo_images_rectified/<sequence>/<view>/<frame_id>.jpg           toolkit/scripts/extract_frames.py
    ├── intermediate
    │   ├── keypoints_2d/<sequence>/<view>/<frame_id>.json                     stage 1
    │   ├── black_frames/<sequence>.yaml                                       stage 2
    │   ├── keypoints_3d/<sequence>/<frame_id>.json                            stage 2
    │   ├── keypoints_3d_head_replaced/<sequence>/<frame_id>.json              stage 3 (stage 2 with the ears and jaw replaced)
    │   ├── smplx_init/<sequence>/<view>/<frame_id>.json                       stage 4
    │   ├── masks/{bbox,ego_points}/<sequence>/<view>/<frame_id>.png           stage 4
    │   └── smplx_per_frame/<sequence>/<frame_id>.json                         stage 4
    └── annotations/smplx_pipeline/<sequence>.npz                              final output
"""

from pathlib import Path

from ahx.constants import SEQUENCES

ANNOTATION_ROOT = Path(__file__).resolve().parents[1]
PERSON_INDEX_PATH = ANNOTATION_ROOT / "manual" / "person_index.yaml"
HEAD_KEYPOINTS_PATH = ANNOTATION_ROOT / "manual" / "head_keypoints.yaml"


def split_of(sequence: str) -> str:
    """Return the split (train/val/test) of a sequence."""
    for split, sequences in SEQUENCES.items():
        if sequence in sequences:
            return split
    raise KeyError(f"Unknown sequence: {sequence}")


class DataPaths:
    """Paths of one sequence under the data directory."""

    def __init__(self, data_dir, sequence: str):
        self.data_dir = Path(data_dir)
        self.sequence = sequence
        inter = self.data_dir / "intermediate"

        # inputs
        self.video_dir = self.data_dir / "videos" / "exo_videos" / sequence
        self.calib = self.video_dir / "calib.txt"
        self.image_dir = self.data_dir / "images" / "exo_images_rectified" / sequence
        self.smplx_model = self.data_dir / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz"

        # intermediate results
        self.keypoints_2d_dir = inter / "keypoints_2d" / sequence
        self.black_frames = inter / "black_frames" / f"{sequence}.yaml"
        self.keypoints_3d_dir = inter / "keypoints_3d" / sequence
        self.keypoints_3d_head_replaced_dir = inter / "keypoints_3d_head_replaced" / sequence
        self.smplx_init_dir = inter / "smplx_init" / sequence
        self.mask_bbox_dir = inter / "masks" / "bbox" / sequence
        self.mask_ego_points_dir = inter / "masks" / "ego_points" / sequence
        self.smplx_per_frame_dir = inter / "smplx_per_frame" / sequence

        # final output
        self.smplx_npz = self.data_dir / "annotations" / "smplx_pipeline" / f"{sequence}.npz"

    def assemblyhands_annotation(self, name: str) -> Path:
        """Path of an AssemblyHands annotation file; ``name`` is ``joint_3d`` or ``ego_calib``."""
        split = split_of(self.sequence)
        return (self.data_dir / "annotations" / "assemblyhands" / split
                / f"assemblyhands_{split}_{name}_v1-1.json")

    def image(self, view: str, frame_id: str) -> Path:
        return self.image_dir / view / f"{frame_id}.jpg"
