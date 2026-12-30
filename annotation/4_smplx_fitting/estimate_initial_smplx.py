"""Stage 4: estimate initial SMPL-X parameters from one view with SMPLest-X.

Reads   <data-dir>/images/exo_images_rectified/<sequence>/<view>/<frame_id>.jpg
        <data-dir>/intermediate/keypoints_2d/<sequence>/<view>/<frame_id>.json   (stage 1)
        <data-dir>/checkpoints/smplest_x/smplest_x_h.pth.tar
        <data-dir>/body_models/smplx/{SMPLX_{NEUTRAL,MALE,FEMALE}.npz, SMPLX_to_J14.pkl,
                                      MANO_SMPLX_vertex_ids.pkl, SMPL-X__FLAME_vertex_ids.npy}
Writes  <data-dir>/intermediate/smplx_init/<sequence>/<view>/<frame_id>.json

The subject is cropped with the bounding box of stage 1 (enlarged by 1.2,
the whole image if nobody was detected) and SMPLest-X-Huge regresses the
SMPL-X parameters in the camera frame of the crop::

    {"smplx": {"betas", "transl", "global_orient", "body_pose", "jaw_pose", "leye_pose",
               "reye_pose", "left_hand_pose", "right_hand_pose", "expression"},
     "meta": {"focal", "princpt", "bbox": [x, y, w, h] of the crop}}

Run in the environment of the toolkit with the ``annotation`` group. SMPLest-X is taken
from the ``annotation/third_party/SMPLest-X`` submodule, which this script puts
on ``sys.path``. The model runs on the first visible GPU.

Example:
    uv run python annotation/4_smplx_fitting/estimate_initial_smplx.py \
        --sequences nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from ahx.constants import EXO_VIEW_NAMES, SEQUENCES
from ahx_annotation.io import list_frame_ids, load_person_index, load_pose_instance, person_index_of
from ahx_annotation.paths import ANNOTATION_ROOT, PERSON_INDEX_PATH, DataPaths

SMPLEST_X_ROOT = ANNOTATION_ROOT / "third_party" / "SMPLest-X"
sys.path.insert(0, str(SMPLEST_X_ROOT))

from human_models.human_models import SMPLX  # noqa: E402
from main.config import Config  # noqa: E402
from models.SMPLest_X import get_model  # noqa: E402
from utils.data_utils import generate_patch_image, load_img, process_bbox  # noqa: E402

DEFAULT_VIEW = "C10390_rgb"


def load_model(config):
    """Build SMPLest-X and load the checkpoint (as ``Tester._make_model`` of SMPLest-X)."""
    SMPLX(config.model.human_model_path)
    model = get_model(config, "test").cuda()
    checkpoint = torch.load(config.model.pretrained_model_path, map_location="cpu")
    state_dict = {
        name.replace("module.", "", 1)
        .replace("backbone", "encoder")
        .replace("body_rotation_net", "body_regressor")
        .replace("hand_rotation_net", "hand_regressor"): weight
        for name, weight in checkpoint["network"].items()
    }
    model.load_state_dict(state_dict, strict=False)
    return model.eval()


def crop_person(image: np.ndarray, bbox_xyxy: np.ndarray, config):
    """Crop a person to the network input; returns the (3, H, W) crop and its ``x, y, w, h``."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bbox = process_bbox(
        bbox=np.array([x1, y1, abs(x2 - x1), abs(y2 - y1)]),
        img_width=width,
        img_height=height,
        input_img_shape=config.model.input_body_shape,
        ratio=config.data.bbox_ratio,
    )
    patch, _, _ = generate_patch_image(
        cvimg=image, bbox=bbox, scale=1.0, rot=0.0, do_flip=False,
        out_shape=config.model.input_body_shape,
    )
    return torch.from_numpy(patch.astype(np.float32).transpose(2, 0, 1)) / 255, bbox


def to_smplx_json(output: dict, bbox: np.ndarray, config) -> dict:
    """Convert the network output of one person into the stored dictionary."""
    def rows(name, dim):
        return output[name][0].reshape(-1, dim).cpu().numpy().tolist()

    body_height, body_width = config.model.input_body_shape
    x, y, w, h = (float(v) for v in bbox)
    return {
        "smplx": {
            "betas": rows("smplx_shape", 10),
            "transl": rows("cam_trans", 3),
            "global_orient": rows("smplx_root_pose", 3),
            "body_pose": rows("smplx_body_pose", 3),
            "jaw_pose": rows("smplx_jaw_pose", 3),
            "leye_pose": [[0.0, 0.0, 0.0]],
            "reye_pose": [[0.0, 0.0, 0.0]],
            "left_hand_pose": rows("smplx_lhand_pose", 3),
            "right_hand_pose": rows("smplx_rhand_pose", 3),
            "expression": rows("smplx_expr", 10),
        },
        "meta": {
            "focal": [config.model.focal[0] / body_width * w,
                      config.model.focal[1] / body_height * h],
            "princpt": [config.model.princpt[0] / body_width * w + x,
                        config.model.princpt[1] / body_height * h + y],
            "bbox": [x, y, w, h],
        },
    }


def main():
    all_sequences = [s for sequences in SEQUENCES.values() for s in sequences]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--sequences", nargs="+", default=all_sequences, help="default: all")
    parser.add_argument("--views", nargs="+", default=[DEFAULT_VIEW],
                        choices=EXO_VIEW_NAMES, metavar="VIEW", help=f"default: {DEFAULT_VIEW}")
    parser.add_argument("--person-index", type=Path, default=PERSON_INDEX_PATH)
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="default: <data-dir>/checkpoints/smplest_x/smplest_x_h.pth.tar")
    parser.add_argument("--body-model-dir", type=Path, default=None,
                        help="directory that contains smplx/; default: <data-dir>/body_models")
    args = parser.parse_args()

    config = Config.load_config(str(SMPLEST_X_ROOT / "configs" / "config_smplest_x_h.py"))
    config.update_config({"model": {
        "pretrained_model_path": str(
            args.checkpoint or args.data_dir / "checkpoints" / "smplest_x" / "smplest_x_h.pth.tar"),
        "human_model_path": str(args.body_model_dir or args.data_dir / "body_models"),
    }})
    model = load_model(config)
    person_index = load_person_index(args.person_index)

    for sequence in args.sequences:
        paths = DataPaths(args.data_dir, sequence)
        for view in args.views:
            output_dir = paths.smplx_init_dir / view
            output_dir.mkdir(parents=True, exist_ok=True)
            for frame_id in tqdm(list_frame_ids(paths.image_dir / view),
                                 desc=f"{sequence[:45]} {view}"):
                image = load_img(str(paths.image(view, frame_id)))
                try:
                    bbox_xyxy, _, _ = load_pose_instance(
                        paths.keypoints_2d_dir / view / f"{frame_id}.json",
                        person_index_of(person_index, sequence, view, frame_id))
                except IndexError:  # nobody was detected
                    bbox_xyxy = np.array([0.0, 0.0, image.shape[1], image.shape[0]])
                crop, bbox = crop_person(image, bbox_xyxy, config)
                with torch.no_grad():
                    output = model({"img": crop[None].cuda()}, {}, {}, "test")
                with open(output_dir / f"{frame_id}.json", "w") as f:
                    json.dump(to_smplx_json(output, bbox, config), f, indent=4)


if __name__ == "__main__":
    main()
