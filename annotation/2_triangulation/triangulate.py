"""Stage 2: triangulate 3D keypoints from the multi-view 2D detections.

Reads   <data-dir>/intermediate/keypoints_2d/<sequence>/<view>/<frame_id>.json   (stage 1)
        <data-dir>/videos/exo_videos/<sequence>/{<view>.mp4, calib.txt, crop_bbox.json}
        <data-dir>/annotations/assemblyhands/<split>/assemblyhands_<split>_joint_3d_v1-1.json
Writes  <data-dir>/intermediate/keypoints_3d/<sequence>/<frame_id>.json
        <data-dir>/intermediate/black_frames/<sequence>.yaml

For every view, the detections of black (all-zero) video frames are
interpolated from the neighbouring frames and the 2D trajectories are smoothed
with a confidence-adaptive Savitzky-Golay filter. The ears, jaw, shoulders,
elbows, wrists and hips are then triangulated with a confidence-weighted DLT.
Triangulated points that jump away from their trajectory for a few frames are
replaced by interpolation (Hampel filter), and the hand joints (including the
wrists) are taken from AssemblyHands.

Finding the black frames decodes every video once. The result is kept in
``black_frames/<sequence>.yaml`` (``{view: [frame_id, ...]}``) and reused by
later runs.

Each output file is a (144, 3) list of SMPL-X joints in world coordinates
[mm]; joints that are neither triangulated nor hand joints are zero.

Example:
    python annotation/2_triangulation/triangulate.py \
        --sequences nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from ahx.camera import load_calib
from ahx.constants import ASSEMBLYHANDS_TO_SMPLX, EXO_VIEW_NAMES, SEQUENCES
from ahx.video import iter_video_frames, load_frame_ids
from ahx_annotation.io import (
    list_frame_ids,
    load_hand_keypoints_3d,
    load_person_index,
    load_pose_instance,
    person_index_of,
)
from ahx_annotation.keypoints import (
    NUM_SMPLX_JOINTS,
    TRIANGULATED_COCO_WHOLEBODY,
    TRIANGULATED_SMPLX,
)
from ahx_annotation.paths import PERSON_INDEX_PATH, DataPaths
from ahx_annotation.triangulation import (
    adaptive_savgol,
    hampel_filter,
    interpolate_black_frames,
    triangulate,
)


def load_keypoints_2d(paths: DataPaths, view: str, frame_ids, person_index: dict):
    """2D keypoints (T, J, 2) and scores (T, J) of the triangulated joints in one view.

    Also returns a (T,) boolean mask of the frames in which the subject is not detected.
    """
    view_dir = paths.keypoints_2d_dir / view
    if list_frame_ids(view_dir) != frame_ids:
        raise ValueError(f"{view_dir}: frames differ from those of the first view")
    joints = list(TRIANGULATED_COCO_WHOLEBODY)
    keypoints = np.zeros((len(frame_ids), len(joints), 2))
    scores = np.zeros((len(frame_ids), len(joints)))
    missing = np.zeros(len(frame_ids), dtype=bool)
    for i, frame_id in enumerate(tqdm(frame_ids, desc=f"2D keypoints {view}", leave=False)):
        index = person_index_of(person_index, paths.sequence, view, frame_id)
        missing[i] = index is None
        _, instance_keypoints, instance_scores = load_pose_instance(
            view_dir / f"{frame_id}.json", index
        )
        keypoints[i], scores[i] = instance_keypoints[joints], instance_scores[joints]
    return keypoints, scores, missing


def find_black_frames(paths: DataPaths, view: str) -> set:
    """Frame ids of the video frames of one view whose pixels are all zero."""
    video_frame_ids = load_frame_ids(paths.video_dir / "crop_bbox.json")
    frames = iter_video_frames(paths.video_dir / f"{view}.mp4", video_frame_ids)
    return {
        frame_id
        for frame_id, image in tqdm(frames, total=len(video_frame_ids),
                                    desc=f"black frames {view}", leave=False)
        if not image.any()
    }


def load_black_frames(paths: DataPaths, views) -> dict:
    """Black frames of every view, ``{view: set of frame ids}``.

    The views that are not in ``black_frames/<sequence>.yaml`` yet are searched
    in the videos and added to the file.
    """
    black_frames = {}
    if paths.black_frames.is_file():
        black_frames = yaml.safe_load(paths.black_frames.read_text()) or {}
    missing_views = [view for view in views if view not in black_frames]
    for view in missing_views:
        black_frames[view] = sorted(find_black_frames(paths, view))
    if missing_views:
        paths.black_frames.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for view in sorted(black_frames):
            frame_ids = ", ".join(f'"{frame_id}"' for frame_id in black_frames[view])
            lines.append(f"{view}: [{frame_ids}]")
        paths.black_frames.write_text("\n".join(lines) + "\n")
    return {view: set(black_frames[view]) for view in views}


def process_sequence(paths: DataPaths, views, person_index: dict) -> None:
    frame_ids = list_frame_ids(paths.keypoints_2d_dir / views[0])
    cameras = load_calib(paths.calib)

    black_frames = load_black_frames(paths, views)
    projections, keypoints_2d, scores_2d = [], [], []
    for view in views:
        keypoints, scores, missing = load_keypoints_2d(paths, view, frame_ids, person_index)
        if black_frames[view]:
            print(f"{paths.sequence} {view}: black frames {sorted(black_frames[view])}")
        black = np.array([frame_id in black_frames[view] for frame_id in frame_ids])
        # Frames without the subject get interpolated positions, like black frames,
        # so that they do not disturb the smoothing, but they keep zero confidence.
        keypoints, scores = interpolate_black_frames(keypoints, scores, black | missing)
        scores[missing] = 0.0
        for joint in range(keypoints.shape[1]):
            for coord in range(2):
                keypoints[:, joint, coord] = adaptive_savgol(
                    keypoints[:, joint, coord], scores[:, joint]
                )
        camera = cameras[view]
        extrinsics = np.hstack([camera.R, camera.t[:, None] * 1000.0])  # meters -> mm
        projections.append(camera.K @ extrinsics)
        keypoints_2d.append(keypoints)
        scores_2d.append(scores)

    triangulated = triangulate(
        np.stack(projections), np.stack(keypoints_2d), np.stack(scores_2d)
    )  # (T, J, 3)
    triangulated, outliers = hampel_filter(triangulated)

    hands = load_hand_keypoints_3d(paths)
    paths.keypoints_3d_dir.mkdir(parents=True, exist_ok=True)
    for i, frame_id in enumerate(frame_ids):
        keypoints_3d = np.zeros((NUM_SMPLX_JOINTS, 3))
        keypoints_3d[list(TRIANGULATED_SMPLX)] = triangulated[i]
        keypoints_3d[list(ASSEMBLYHANDS_TO_SMPLX)] = hands[frame_id]
        with open(paths.keypoints_3d_dir / f"{frame_id}.json", "w") as f:
            json.dump(keypoints_3d.tolist(), f)
    print(f"{paths.keypoints_3d_dir}: {len(frame_ids)} frames "
          f"({outliers.mean() * 100:.2f}% of the triangulated points replaced as outliers)")


def main():
    all_sequences = [s for sequences in SEQUENCES.values() for s in sequences]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--sequences", nargs="+", default=all_sequences, help="default: all")
    parser.add_argument("--views", nargs="+", default=list(EXO_VIEW_NAMES),
                        choices=EXO_VIEW_NAMES, metavar="VIEW", help="default: all 8 views")
    parser.add_argument("--person-index", type=Path, default=PERSON_INDEX_PATH)
    args = parser.parse_args()

    person_index = load_person_index(args.person_index)
    for sequence in args.sequences:
        process_sequence(DataPaths(args.data_dir, sequence), sorted(args.views), person_index)


if __name__ == "__main__":
    main()
