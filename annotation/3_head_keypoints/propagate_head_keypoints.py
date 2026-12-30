"""Stage 3: replace the head keypoints using the headset pose.

Reads   <data-dir>/intermediate/keypoints_3d/<sequence>/<frame_id>.json   (stage 2)
        <data-dir>/annotations/assemblyhands/<split>/assemblyhands_<split>_ego_calib_v1-1.json
        annotation/manual/head_keypoints.yaml
Writes  <data-dir>/intermediate/keypoints_3d_head_replaced/<sequence>/<frame_id>.json

The head keypoint file holds the right ear, left ear and jaw of the subject of
each sequence in headset coordinates [mm]. The headset is rigidly
attached to the head, so these three points are moved to world coordinates
with the headset pose of every frame and overwrite the triangulated ears and
jaw. A headset pose that jumps away for a few frames is a tracking failure and
is treated as missing. Frames without a headset pose are handled as follows:

- gaps of up to 15 frames: the poses before and after the gap are interpolated;
- longer gaps: the three points are rigidly aligned to the head frame given by
  the triangulated ears and jaw of that frame.

Example:
    python annotation/3_head_keypoints/propagate_head_keypoints.py \
        --sequences nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345
"""

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ahx.constants import SEQUENCES
from ahx_annotation.headset import (
    frame_to_world,
    headset_poses,
    transform_points,
    world_to_frame,
)
from ahx_annotation.io import list_frame_ids, load_ego_extrinsics, load_head_keypoints
from ahx_annotation.keypoints import HEAD_JOINTS
from ahx_annotation.paths import HEAD_KEYPOINTS_PATH, DataPaths


def process_sequence(paths: DataPaths, head_keypoints_path: Path) -> None:
    head_keypoints = load_head_keypoints(paths.sequence, head_keypoints_path)
    right_ear, left_ear, jaw = head_keypoints
    head_keypoints_in_head_frame = transform_points(
        world_to_frame(left_ear, right_ear, jaw), head_keypoints
    )

    poses, missing = headset_poses(load_ego_extrinsics(paths))

    paths.keypoints_3d_head_replaced_dir.mkdir(parents=True, exist_ok=True)
    frame_ids = list_frame_ids(paths.keypoints_3d_dir)
    for frame_id in tqdm(frame_ids, desc=paths.sequence[:45]):
        with open(paths.keypoints_3d_dir / f"{frame_id}.json") as f:
            keypoints_3d = np.array(json.load(f))  # (144, 3)

        if frame_id in poses:
            head = transform_points(poses[frame_id], head_keypoints)
        elif frame_id not in missing:
            raise KeyError(f"{paths.sequence}: frame {frame_id} has no headset calibration")
        else:
            right_ear, left_ear, jaw = keypoints_3d[list(HEAD_JOINTS)]
            head = transform_points(
                frame_to_world(left_ear, right_ear, jaw), head_keypoints_in_head_frame
            )

        keypoints_3d[list(HEAD_JOINTS)] = head
        with open(paths.keypoints_3d_head_replaced_dir / f"{frame_id}.json", "w") as f:
            json.dump(keypoints_3d.tolist(), f)

    counts = {state: sum(missing.get(f) == state for f in frame_ids) for state in (1, 2)}
    print(f"{paths.keypoints_3d_head_replaced_dir}: {len(frame_ids)} frames "
          f"(headset pose interpolated: {counts[1]}, head frame from triangulation: {counts[2]})")


def main():
    all_sequences = [s for sequences in SEQUENCES.values() for s in sequences]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--sequences", nargs="+", default=all_sequences, help="default: all")
    parser.add_argument("--head-keypoints", type=Path, default=HEAD_KEYPOINTS_PATH)
    args = parser.parse_args()

    for sequence in args.sequences:
        process_sequence(DataPaths(args.data_dir, sequence), args.head_keypoints)


if __name__ == "__main__":
    main()
