"""Fit SMPL-X to every frame independently.

Reads   <data-dir>/intermediate/keypoints_3d_head_replaced/<sequence>/<frame_id>.json   (stage 3)
        <data-dir>/intermediate/smplx_init/<sequence>/<view>/<frame_id>.json       (SMPLest-X)
        <data-dir>/intermediate/masks/{bbox,ego_points}/<sequence>/<view>/<frame_id>.png   (SAM2)
        <data-dir>/intermediate/keypoints_2d/<sequence>/<view>/<frame_id>.json     (stage 1, person boxes)
        <data-dir>/videos/exo_videos/<sequence>/calib.txt
        <data-dir>/body_models/smplx/SMPLX_NEUTRAL.npz
Writes  <data-dir>/intermediate/smplx_per_frame/<sequence>/<frame_id>.json

Starting from the SMPLest-X estimate of one view, the parameters are optimised
in four phases against the 3D keypoints and, in the last phase, the person
masks of all views. The legs are left out of the rendered silhouette, except
in the sequences listed in annotation/configs/fit_per_frame.yaml.

Frames are optimised in batches, which are fixed by the frame order of the
sequence. A long sequence can be processed in parallel with
--num-splits/--split-index, which cut its batches into contiguous parts.
Batches whose results are already saved are skipped, so an interrupted run
continues when the same command is run again.

Example:
    python annotation/4_smplx_fitting/fit_per_frame.py \
        --sequences nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from ahx.camera import load_calib
from ahx.constants import SEQUENCES
from ahx.smplx_utils import build_smplx_model
from ahx_annotation.fitting.dataset import FrameDataset
from ahx_annotation.fitting.losses import SilhouetteLoss, faces_without_body_parts
from ahx_annotation.fitting.per_frame import SHAPE_AND_POSE, fit_frames
from ahx_annotation.io import list_frame_ids, load_person_index
from ahx_annotation.paths import ANNOTATION_ROOT, PERSON_INDEX_PATH, DataPaths


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--sequences", nargs="+", default=None, help="default: all")
    parser.add_argument("--config", type=Path, default=ANNOTATION_ROOT / "configs" / "fit_per_frame.yaml")
    parser.add_argument("--init-view", default="C10390_rgb",
                        help="view whose SMPLest-X estimate initialises the fit")
    parser.add_argument("--num-splits", type=int, default=1,
                        help="cut the batches of each sequence into this many contiguous parts")
    parser.add_argument("--split-index", type=int, default=0, help="part to process")
    parser.add_argument("--person-index", type=Path, default=PERSON_INDEX_PATH)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    person_index = load_person_index(args.person_index)
    sequences = args.sequences or [s for split in SEQUENCES.values() for s in split]

    for sequence in sequences:
        paths = DataPaths(args.data_dir, sequence)
        cameras = load_calib(paths.calib)
        model = build_smplx_model(paths.smplx_model, args.device)
        full_body = sequence in cfg["renderer"]["full_body_sequences"]
        faces = faces_without_body_parts(model, None if full_body else cfg["renderer"]["excluded_joints"])

        frame_ids = list_frame_ids(paths.keypoints_3d_head_replaced_dir)
        dataset = FrameDataset(paths, frame_ids, cameras, args.init_view, person_index,
                               mask_size=cfg["renderer"]["image_size"])

        # The batches are fixed by the whole sequence, so that the result does not
        # depend on the number of splits or on where a run was interrupted.
        output_dir = paths.smplx_per_frame_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        batches = [list(range(start, min(start + cfg["batch_size"], len(frame_ids))))
                   for start in range(0, len(frame_ids), cfg["batch_size"])]
        batches = [batches[i] for i in np.array_split(np.arange(len(batches)), args.num_splits)[args.split_index]]
        finished = set(list_frame_ids(output_dir))
        batches = [batch for batch in batches if any(frame_ids[i] not in finished for i in batch)]
        loader = DataLoader(dataset, batch_sampler=batches, num_workers=args.num_workers)

        for indices, batch in zip(batches, tqdm(loader, desc=sequence[:45])):
            init = {k: batch[k].to(args.device, torch.float32) for k in SHAPE_AND_POSE}
            keypoints = batch["keypoints_3d"].to(args.device, torch.float32)
            silhouette_loss = SilhouetteLoss(faces, cameras, batch["bbox"], batch["mask"],
                                             cfg["renderer"], args.device)
            result = fit_frames(model, init, keypoints, cfg["phases"], silhouette_loss)

            result = {k: v.cpu().numpy() for k, v in result.items()}
            for i, index in enumerate(indices):
                # Write to a temporary file first, so that an interrupted run leaves no broken file.
                path = output_dir / f"{frame_ids[index]}.json"
                temporary_path = path.with_suffix(".tmp")
                with open(temporary_path, "w") as f:
                    json.dump({k: v[i].tolist() for k, v in result.items()}, f, indent=4)
                os.replace(temporary_path, path)


if __name__ == "__main__":
    main()
