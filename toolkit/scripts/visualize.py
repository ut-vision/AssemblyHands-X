"""Overlay the SMPL-X mesh and keypoints on the exocentric videos.

Reads   <data-dir>/annotations/smplx/<sequence>.npz
        <data-dir>/videos/exo_videos/<sequence>/{<view>.mp4, calib.txt}
        <data-dir>/body_models/smplx/SMPLX_NEUTRAL.npz
Writes  output/vis_gt/<sequence>.mp4                      (selected views tiled in a grid)
        output/vis_gt/<sequence>/<view>/<frame_id>.jpg    (with --save-frames)
        --output changes the path of the video; the frames go to the folder
        of the same name without the extension.

Frames are decoded directly from the videos, so no image extraction is needed.

Example:
    python toolkit/scripts/visualize.py \
        --sequence nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345 \
        --views C10118_rgb C10119_rgb --start-sec 30 --duration-sec 10
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from ahx.camera import load_calib
from ahx.constants import EXO_VIEW_NAMES, VIDEO_FPS
from ahx.io import load_smplx_json_dir, load_smplx_npz
from ahx.render import MeshRenderer, draw_keypoints
from ahx.smplx_utils import build_smplx_model, forward_smplx
from ahx.video import make_grid, write_video


def open_video(video_path, num_annotated_frames, start_index):
    """Open a video positioned at ``start_index`` (i-th video frame = i-th annotated frame)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    num_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if num_video_frames != num_annotated_frames:
        raise ValueError(f"{video_path}: {num_video_frames} video frames but "
                         f"{num_annotated_frames} annotated frames")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_index)
    return cap


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=None,
                        help="path of the video (default: output/vis_gt/<sequence>.mp4)")
    parser.add_argument("--views", nargs="+", default=list(EXO_VIEW_NAMES),
                        choices=EXO_VIEW_NAMES, metavar="VIEW", help="default: all 8 views")
    parser.add_argument("--start-sec", type=float, default=0,
                        help="where to start, in seconds from the beginning of the video")
    parser.add_argument("--duration-sec", type=float, default=None,
                        help="how long to visualize, in seconds (default: until the end of the video)")
    parser.add_argument("--stride", type=int, default=1, help="visualize every N-th frame")
    parser.add_argument("--cols", type=int, default=None,
                        help="grid columns (default: up to 4)")
    parser.add_argument("--max-width", type=int, default=1920,
                        help="downscale the output video to this width")
    parser.add_argument("--save-frames", action="store_true",
                        help="also save every visualized frame of each view as a jpg file")
    parser.add_argument("--no-mesh", action="store_true")
    parser.add_argument("--no-keypoints", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--egl-device-id", type=int, default=None,
                        help="GPU used for rendering (default: first EGL device)")
    parser.add_argument("--smplx-model", type=Path, default=None,
                        help="default: <data-dir>/body_models/smplx/SMPLX_NEUTRAL.npz")
    parser.add_argument("--annotation", type=Path, default=None,
                        help="npz file or directory of per-frame json files "
                             "(default: looked up under <data-dir>/annotations/smplx)")
    args = parser.parse_args()

    output_path = args.output or Path("output/vis_gt") / f"{args.sequence}.mp4"
    video_dir = args.data_dir / "videos" / "exo_videos" / args.sequence
    cameras = load_calib(video_dir / "calib.txt")
    annotation = args.annotation or (
        args.data_dir / "annotations" / "smplx" / f"{args.sequence}.npz"
    )
    seq = load_smplx_json_dir(annotation) if annotation.is_dir() else load_smplx_npz(annotation)

    start = round(args.start_sec * VIDEO_FPS)
    stop = len(seq)
    if args.duration_sec is not None:
        stop = min(stop, start + round(args.duration_sec * VIDEO_FPS))
    if start >= stop:
        parser.error(f"--start-sec is beyond the sequence ({len(seq) / VIDEO_FPS:.1f} s)")
    indices = np.arange(start, stop, args.stride)
    caps = [open_video(video_dir / f"{v}.mp4", len(seq), start) for v in args.views]

    body_model = build_smplx_model(
        args.smplx_model or args.data_dir / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz", args.device
    )
    vertices, joints = forward_smplx(body_model, seq.select(indices))
    renderer = None if args.no_mesh else MeshRenderer(body_model.faces, args.egl_device_id)

    def frames():
        for i, frame_id in enumerate(tqdm(seq.frame_ids[indices])):
            images = []
            for view, cap in zip(args.views, caps):
                ok, image = cap.read()
                if not ok:
                    raise IOError(f"{view}: failed to decode frame {frame_id}")
                for _ in range(args.stride - 1):
                    cap.grab()
                camera = cameras[view]
                if renderer is not None:
                    image = renderer.overlay(image, camera.world_to_camera(vertices[i]), camera)
                if not args.no_keypoints:
                    image = draw_keypoints(image, camera.world_to_image(joints[i]))
                if args.save_frames:
                    out_dir = output_path.with_suffix("") / view
                    out_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out_dir / f"{frame_id}.jpg"), image)
                images.append(image)
            yield make_grid(images, args.cols or min(len(images), 4))

    write_video(frames(), output_path, fps=VIDEO_FPS / args.stride, max_width=args.max_width)

    for cap in caps:
        cap.release()
    if renderer is not None:
        renderer.close()
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
