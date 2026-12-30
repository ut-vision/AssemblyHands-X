"""Refine the per-frame SMPL-X fits over each sequence and write the annotations.

Reads   <data-dir>/intermediate/smplx_per_frame/<sequence>/<frame_id>.json     (fit_per_frame.py)
        <data-dir>/intermediate/keypoints_3d_head_replaced/<sequence>/<frame_id>.json   (stage 3)
        <data-dir>/body_models/smplx/SMPLX_NEUTRAL.npz
Writes  <data-dir>/annotations/smplx_pipeline/<sequence>.npz
        <save-json-dir>/<sequence>/<frame_id>.json   (optional)

All frames are optimised jointly with one shape for the sequence, initialised
with the mean of the per-frame shapes, an anchor to the per-frame fits and a
smoothness loss on the joint positions (see annotation/configs/fit_per_sequence.yaml).
Frames whose per-frame fit contains NaN or jumps away from the fits of the
neighbouring frames are first interpolated from their neighbours.

A sequence that does not fit in GPU memory is cut into --num-splits contiguous
parts that are optimised one after the other; the shape is estimated on the
first part and kept fixed in the others. Consecutive parts share some frames,
in which their results are interpolated.

Example:
    python annotation/4_smplx_fitting/fit_per_sequence.py \
        --sequences nusar-2021_action_both_9015-b05b_9015_user_id_2021-02-02_161800 --num-splits 2
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from ahx.constants import SEQUENCES, SMPLX_PARAM_SHAPES
from ahx.io import SmplxSequence, save_smplx_npz
from ahx.smplx_utils import build_smplx_model
from ahx_annotation.fitting.dataset import load_keypoints_3d
from ahx_annotation.fitting.per_sequence import fit_sequence, load_per_frame_params, merge_parts, split_ranges
from ahx_annotation.io import list_frame_ids
from ahx_annotation.paths import ANNOTATION_ROOT, DataPaths


def save_json(seq: SmplxSequence, output_dir: Path) -> None:
    """Write one json file per frame, in the format of the per-frame fits."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for i, frame_id in enumerate(seq.frame_ids):
        frame = {"betas": seq.betas.tolist()}
        frame.update({k: v[i].tolist() for k, v in seq.params.items()})
        frame.update({k: [0.0, 0.0, 0.0] for k in ("jaw_pose", "leye_pose", "reye_pose")})
        with open(output_dir / f"{frame_id}.json", "w") as f:
            json.dump(frame, f, indent=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--sequences", nargs="+", default=None, help="default: all")
    parser.add_argument("--config", type=Path, default=ANNOTATION_ROOT / "configs" / "fit_per_sequence.yaml")
    parser.add_argument("--num-splits", type=int, default=1,
                        help="optimise each sequence in this many contiguous parts")
    parser.add_argument("--save-json-dir", type=Path, default=None,
                        help="also write per-frame json files to this directory")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    sequences = args.sequences or [s for split in SEQUENCES.values() for s in split]

    for sequence in sequences:
        paths = DataPaths(args.data_dir, sequence)
        model = build_smplx_model(paths.smplx_model, args.device)
        frame_ids = list_frame_ids(paths.smplx_per_frame_dir)
        per_frame = load_per_frame_params(paths.smplx_per_frame_dir, frame_ids)
        keypoints = np.stack([load_keypoints_3d(paths.keypoints_3d_head_replaced_dir / f"{frame_id}.json")
                              for frame_id in frame_ids])

        betas, parts, num_repaired = None, [], 0
        ranges = split_ranges(len(frame_ids), args.num_splits, cfg["split_overlap"])
        for start, end in ranges:
            part, repaired = fit_sequence(
                model, {k: v[start:end] for k, v in per_frame.items()}, keypoints[start:end],
                cfg, args.device, fixed_betas=betas)
            betas = part["betas"]
            parts.append(part)
            num_repaired += repaired

        seq = SmplxSequence(
            name=sequence,
            frame_ids=np.array(frame_ids),
            betas=betas,
            params=merge_parts(parts, ranges, len(frame_ids)),
        )
        save_smplx_npz(seq, paths.smplx_npz)
        if args.save_json_dir is not None:
            save_json(seq, args.save_json_dir / sequence)
        print(f"{paths.smplx_npz}: {len(seq)} frames, {num_repaired} interpolated")


if __name__ == "__main__":
    main()
