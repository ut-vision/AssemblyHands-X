"""Overlay the intermediate results of the annotation pipeline on the exocentric videos.

Reads   <data-dir>/videos/exo_videos/<sequence>/{<view>.mp4, calib.txt, crop_bbox.json}
        and the files of what is drawn (--show):
        detections, keypoints_2d    <data-dir>/intermediate/keypoints_2d/<sequence>/<view>/<frame_id>.json   (stage 1)
                                    annotation/manual/person_index.yaml
        keypoints_3d                <data-dir>/intermediate/keypoints_3d/<sequence>/<frame_id>.json          (stage 2)
        keypoints_3d_head_replaced  <data-dir>/intermediate/keypoints_3d_head_replaced/<sequence>/<frame_id>.json   (stage 3)
        masks                       <data-dir>/intermediate/masks/{bbox,ego_points}/<sequence>/<view>/<frame_id>.png   (stage 4)
        smplx_per_frame             <data-dir>/intermediate/smplx_per_frame/<sequence>/<frame_id>.json       (stage 4)
        smplx                       <data-dir>/annotations/smplx_pipeline/<sequence>.npz                     (stage 4)
        (the two SMPL-X layers also need <data-dir>/body_models/smplx/SMPLX_NEUTRAL.npz)
Writes  <output-dir>/<sequence>.mp4                (a time range of the videos)
        <output-dir>/<sequence>/<frame_id>.jpg     (with --frames)

What is drawn:
    detections                  every detected person box with its index; the box used as the
                                subject is green, the others are white
    keypoints_2d                whole-body keypoints of the subject, in the colors of MMPose
    keypoints_3d                triangulated keypoints and the hands of AssemblyHands (bones:
                                torso, left arm, right arm and head in different colors)
    keypoints_3d_head_replaced  the same keypoints after stage 3 (ears and jaw replaced)
    masks                       outline of the union of the two SAM 2 masks (green)
    smplx_per_frame             mesh of the per-frame fit
    smplx                       mesh of the final annotation

Frames are decoded directly from the videos, so no image extraction is needed.
The final SMPL-X annotations are visualized with toolkit/scripts/visualize.py.

Examples:
    # stage 1: person boxes and their indices on the frames with several detected people
    python annotation/visualize.py --show detections --label --frames multi-detection \
        --person-index data/intermediate/person_index.yaml --output-dir output/vis_person_index \
        --sequence nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345

    # stage 2: triangulated keypoints over 10 seconds
    python annotation/visualize.py --show keypoints_3d --start-sec 30 --duration-sec 10 \
        --output-dir output/vis_keypoints_3d \
        --sequence nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345

    # stage 4: final mesh with the outline of the masks
    python annotation/visualize.py --show smplx masks --start-sec 30 --duration-sec 10 \
        --output-dir output/vis_smplx \
        --sequence nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345

    # stage 3: keypoints with the replaced ears and jaw
    python annotation/visualize.py --show keypoints_3d_head_replaced --start-sec 30 --duration-sec 10 \
        --output-dir output/vis_keypoints_3d_head_replaced \
        --sequence nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from ahx.camera import load_calib
from ahx.constants import EXO_VIEW_NAMES, VIDEO_FPS
from ahx.video import load_frame_ids, make_grid, write_video
from ahx_annotation import drawing
from ahx_annotation.io import load_person_index, person_index_of
from ahx_annotation.paths import PERSON_INDEX_PATH, DataPaths

LAYERS = ("detections", "keypoints_2d", "keypoints_3d", "keypoints_3d_head_replaced", "masks",
          "smplx_per_frame", "smplx")
MESH_LAYERS = ("smplx_per_frame", "smplx")
FRAME_FILTERS = ("multi-detection", "person-index")


class VideoReader:
    """Reads the frames of a video at increasing indices."""

    def __init__(self, video_path, num_frames: int):
        self.path = video_path
        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total != num_frames:
            raise ValueError(f"{video_path}: {total} video frames but {num_frames} frame ids")
        self.position = 0

    def read(self, index: int) -> np.ndarray:
        if index < self.position or index - self.position > 2 * VIDEO_FPS:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            self.position = index
        while self.position < index:
            self.cap.grab()
            self.position += 1
        ok, image = self.cap.read()
        self.position += 1
        if not ok:
            raise IOError(f"{self.path}: failed to decode frame {index}")
        return image

    def close(self) -> None:
        self.cap.release()


def load_detections(json_path: Path):
    """All people of a stage-1 file: (P, 4) boxes, (P, 133, 2) keypoints, (P, 133) scores."""
    if not json_path.is_file():
        return np.zeros((0, 4)), np.zeros((0, 133, 2)), np.zeros((0, 133))
    with open(json_path) as f:
        instances = json.load(f)["instance_info"]
    boxes = np.array([np.asarray(i["bbox"], dtype=np.float64).reshape(4) for i in instances]).reshape(-1, 4)
    keypoints = np.array([i["keypoints"] for i in instances], dtype=np.float64).reshape(-1, 133, 2)
    scores = np.array([i["keypoint_scores"] for i in instances], dtype=np.float64).reshape(-1, 133)
    return boxes, keypoints, scores


def load_keypoints_3d(json_path: Path):
    """(144, 3) keypoints [mm] of a stage-2 or stage-3 file, or None if it does not exist."""
    if not json_path.is_file():
        return None
    with open(json_path) as f:
        return np.asarray(json.load(f), dtype=np.float64)


def load_mask(paths: DataPaths, view: str, frame_id: str):
    """Union of the two SAM 2 masks of a frame, or None if there is none."""
    union = None
    for mask_dir in (paths.mask_bbox_dir, paths.mask_ego_points_dir):
        mask = cv2.imread(str(mask_dir / view / f"{frame_id}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            union = mask > 0 if union is None else union | (mask > 0)
    return union


class SmplxMeshes:
    """Renders the SMPL-X layers. The meshes are computed one frame at a time."""

    def __init__(self, paths: DataPaths, layers, model_path, device, egl_device_id):
        # imported here so that the other layers need neither PyTorch nor a renderer
        import torch
        from ahx.io import load_smplx_npz
        from ahx.render import MeshRenderer
        from ahx.smplx_utils import build_smplx_model

        self.torch, self.paths, self.device = torch, paths, device
        self.model = build_smplx_model(model_path, device)
        self.layers, self.renderer = list(layers), MeshRenderer(self.model.faces, egl_device_id)
        self.sequence, self.rows = None, {}
        if "smplx" in layers:
            self.sequence = load_smplx_npz(paths.smplx_npz)
            self.rows = {str(f).zfill(6): i for i, f in enumerate(self.sequence.frame_ids)}

    def parameters(self, layer: str, frame_id: str):
        """SMPL-X parameters of one frame as ``{name: array}``, or None if the frame has none."""
        if layer == "smplx":
            if frame_id not in self.rows:
                return None
            row = self.rows[frame_id]
            return {"betas": self.sequence.betas, **{k: v[row] for k, v in self.sequence.params.items()}}
        path = self.paths.smplx_per_frame_dir / f"{frame_id}.json"
        if not path.is_file():
            return None
        with open(path) as f:
            frame = json.load(f)
        names = ("betas", "transl", "global_orient", "body_pose", "left_hand_pose", "right_hand_pose")
        return {k: np.asarray(frame[k], dtype=np.float32) for k in names}

    def vertices(self, frame_id: str) -> dict:
        """``{layer: (10475, 3) vertices in world coordinates [m]}`` of the frames that have a fit."""
        torch, result = self.torch, {}
        for layer in self.layers:
            params = self.parameters(layer, frame_id)
            if params is None or any(np.isnan(v).any() for v in params.values()):
                continue
            tensors = {k: torch.as_tensor(v, dtype=torch.float32, device=self.device).reshape(1, -1)
                       for k, v in params.items()}
            zeros = torch.zeros((1, 3), device=self.device)
            with torch.no_grad():
                output = self.model(jaw_pose=zeros, leye_pose=zeros, reye_pose=zeros,
                                    expression=torch.zeros((1, 10), device=self.device), **tensors)
            result[layer] = output.vertices[0].cpu().numpy()
        return result

    def draw(self, image, vertices: dict, camera):
        for layer in self.layers:
            if layer in vertices:
                image = self.renderer.overlay(image, camera.world_to_camera(vertices[layer]), camera)
        return image

    def close(self) -> None:
        self.renderer.close()


def subject_index(person_index: dict, paths: DataPaths, view: str, frame_id: str, num_people: int):
    """Index of the detection used as the subject, or None when it is not detected."""
    index = person_index_of(person_index, paths.sequence, view, frame_id)
    return index if index is not None and index < num_people else None


def select_frames(args, paths: DataPaths, frame_ids, person_index: dict):
    """Indices (into the video) of the frames to visualize."""
    start = round(args.start_sec * VIDEO_FPS)
    if start >= len(frame_ids):
        raise SystemExit(f"--start-sec is beyond the sequence ({len(frame_ids) / VIDEO_FPS:.1f} s)")
    stop = len(frame_ids)
    if args.duration_sec is not None:
        stop = min(stop, start + round(args.duration_sec * VIDEO_FPS))
    indices = list(range(start, stop))

    if args.frames == ["multi-detection"]:
        def has_several(frame_id):
            return any(len(load_detections(paths.keypoints_2d_dir / view / f"{frame_id}.json")[0]) > 1
                       for view in args.views)
        indices = [i for i in tqdm(indices, desc="looking for frames with several people")
                   if has_several(frame_ids[i])]
    elif args.frames == ["person-index"]:
        listed = set()
        for view in args.views:
            listed |= set(person_index.get(paths.sequence, {}).get(view, {}))
        indices = [i for i in indices if frame_ids[i] in listed]
    elif args.frames:
        unknown = sorted(set(args.frames) - set(frame_ids))
        if unknown:
            raise SystemExit(f"--frames: not a frame id of this sequence or one of {FRAME_FILTERS}: {unknown}")
        wanted = set(args.frames)
        indices = [i for i in indices if frame_ids[i] in wanted]
    return indices[::args.stride]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/vis"))
    parser.add_argument("--show", nargs="+", default=["detections", "keypoints_3d"], choices=LAYERS,
                        metavar="LAYER", help=f"what to draw, any of: {', '.join(LAYERS)}")
    parser.add_argument("--views", nargs="+", default=list(EXO_VIEW_NAMES),
                        choices=EXO_VIEW_NAMES, metavar="VIEW", help="default: all 8 views")
    parser.add_argument("--start-sec", type=float, default=0,
                        help="where to start, in seconds from the beginning of the video")
    parser.add_argument("--duration-sec", type=float, default=None,
                        help="how long to visualize, in seconds (default: until the end of the video)")
    parser.add_argument("--stride", type=int, default=1, help="visualize every N-th selected frame")
    parser.add_argument("--frames", nargs="+", default=None, metavar="FRAME",
                        help="save images of selected frames instead of a video: 'multi-detection' "
                             "(several people detected in one of the views), 'person-index' "
                             "(listed in the person index file), or frame ids")
    parser.add_argument("--label", action="store_true",
                        help="write the view name and the frame id on every view")
    parser.add_argument("--min-score", type=float, default=0.3,
                        help="lowest confidence of the 2D keypoints that are drawn")
    parser.add_argument("--cols", type=int, default=None, help="grid columns (default: up to 4)")
    parser.add_argument("--max-width", type=int, default=1920,
                        help="downscale the output to this width")
    parser.add_argument("--person-index", type=Path, default=PERSON_INDEX_PATH)
    parser.add_argument("--smplx-model", type=Path, default=None,
                        help="for the SMPL-X layers; default: <data-dir>/body_models/smplx/SMPLX_NEUTRAL.npz")
    parser.add_argument("--device", default=None,
                        help="device of the SMPL-X model (default: cuda if available)")
    parser.add_argument("--egl-device-id", type=int, default=None,
                        help="GPU used to render the SMPL-X layers (default: first EGL device)")
    args = parser.parse_args()
    if args.frames and len(args.frames) > 1 and set(args.frames) & set(FRAME_FILTERS):
        parser.error(f"--frames takes one of {FRAME_FILTERS} or a list of frame ids, not both")

    paths = DataPaths(args.data_dir, args.sequence)
    cameras = load_calib(paths.calib)
    frame_ids = load_frame_ids(paths.video_dir / "crop_bbox.json")
    person_index = load_person_index(args.person_index)
    show = set(args.show)
    output = args.output_dir / (args.sequence if args.frames else f"{args.sequence}.mp4")

    indices = select_frames(args, paths, frame_ids, person_index)
    if not indices:
        raise SystemExit("No frame to visualize.")
    readers = {view: VideoReader(paths.video_dir / f"{view}.mp4", len(frame_ids)) for view in args.views}
    meshes = None
    mesh_layers = [layer for layer in MESH_LAYERS if layer in show]
    if mesh_layers:
        device = args.device
        if device is None:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        meshes = SmplxMeshes(paths, mesh_layers, args.smplx_model or paths.smplx_model, device, args.egl_device_id)

    def draw_view(view: str, index: int, vertices: dict) -> np.ndarray:
        frame_id, camera = frame_ids[index], cameras[view]
        image = readers[view].read(index)
        if meshes is not None:
            image = meshes.draw(image, vertices, camera)

        def project(points_mm):
            return camera.world_to_image(np.asarray(points_mm) / 1000.0)  # mm -> m

        keypoints_3d = load_keypoints_3d(paths.keypoints_3d_dir / f"{frame_id}.json")
        head_replaced = load_keypoints_3d(paths.keypoints_3d_head_replaced_dir / f"{frame_id}.json")

        if "masks" in show:
            mask = load_mask(paths, view, frame_id)
            if mask is not None:
                drawing.draw_mask_contour(image, mask)
        if show & {"detections", "keypoints_2d"}:
            boxes, keypoints, scores = load_detections(paths.keypoints_2d_dir / view / f"{frame_id}.json")
            selected = subject_index(person_index, paths, view, frame_id, len(boxes))
            if "detections" in show:
                drawing.draw_detections(image, boxes, selected)
            if "keypoints_2d" in show and selected is not None:
                drawing.draw_keypoints_2d(image, keypoints[selected], scores[selected], args.min_score)
        if "keypoints_3d" in show and keypoints_3d is not None:
            drawing.draw_keypoints_3d(image, project(keypoints_3d), np.any(keypoints_3d != 0, axis=1))
        if "keypoints_3d_head_replaced" in show and head_replaced is not None:
            drawing.draw_keypoints_3d(image, project(head_replaced), np.any(head_replaced != 0, axis=1))
        if args.label:
            drawing.draw_label(image, f"{view}  {frame_id}", (12, 30), scale=1.2)
        return image

    def grids():
        cols = args.cols or min(len(args.views), 4)
        for index in tqdm(indices):
            vertices = meshes.vertices(frame_ids[index]) if meshes is not None else {}
            yield frame_ids[index], make_grid([draw_view(view, index, vertices) for view in args.views], cols)

    if args.frames:
        output.mkdir(parents=True, exist_ok=True)
        for frame_id, grid in grids():
            if grid.shape[1] > args.max_width:
                height = round(grid.shape[0] * args.max_width / grid.shape[1])
                grid = cv2.resize(grid, (args.max_width, height), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(output / f"{frame_id}.jpg"), grid)
        print(f"Saved {len(indices)} images to {output}")
    else:
        write_video((grid for _, grid in grids()), output,
                    fps=VIDEO_FPS / args.stride, max_width=args.max_width)
        print(f"Saved to {output}")

    for reader in readers.values():
        reader.close()
    if meshes is not None:
        meshes.close()


if __name__ == "__main__":
    main()
