"""Video <-> image-sequence conversion."""

import json
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def load_frame_ids(crop_bbox_json_path) -> List[str]:
    """Frame ids (6-digit strings) of a sequence, in video order.

    ``crop_bbox.json`` ships with the AssemblyHands exocentric videos and its
    keys name every frame of the videos of that sequence.
    """
    with open(crop_bbox_json_path) as f:
        return list(json.load(f).keys())


def iter_video_frames(
    video_path, frame_ids: Sequence[str]
) -> Iterator[Tuple[str, np.ndarray]]:
    """Yield ``(frame_id, image_bgr)`` for every frame of a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total != len(frame_ids):
            raise ValueError(
                f"{video_path}: {total} video frames but {len(frame_ids)} frame ids"
            )
        for frame_id in frame_ids:
            ok, frame = cap.read()
            if not ok:
                raise IOError(f"{video_path}: failed to decode frame {frame_id}")
            yield frame_id, frame
    finally:
        cap.release()


def extract_frames(
    video_path,
    output_dir,
    frame_ids: Sequence[str],
    stride: int = 1,
    jpeg_quality: int = 95,
    overwrite: bool = False,
) -> int:
    """Write the frames of a video to ``<output_dir>/<frame_id>.jpg``.

    Returns the number of images written.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    keep = set(frame_ids[::stride])
    if not overwrite and all((output_dir / f"{f}.jpg").exists() for f in keep):
        return 0

    written = 0
    for frame_id, frame in iter_video_frames(video_path, frame_ids):
        if frame_id not in keep:
            continue
        out_path = output_dir / f"{frame_id}.jpg"
        if overwrite or not out_path.exists():
            cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            written += 1
    return written


def make_grid(images: Sequence[np.ndarray], cols: int) -> np.ndarray:
    """Tile equally sized images into a grid with ``cols`` columns."""
    rows = -(-len(images) // cols)
    blank = np.zeros_like(images[0])
    cells = list(images) + [blank] * (rows * cols - len(images))
    return np.vstack(
        [np.hstack(cells[r * cols : (r + 1) * cols]) for r in range(rows)]
    )


def write_video(
    frames: Iterator[np.ndarray],
    output_path,
    fps: float = 30,
    max_width: Optional[int] = None,
) -> int:
    """Encode BGR frames as an mp4 file. Returns the number of frames written."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    count = 0
    for frame in frames:
        if max_width is not None and frame.shape[1] > max_width:
            height = round(frame.shape[0] * max_width / frame.shape[1] / 2) * 2
            frame = cv2.resize(frame, (max_width, height), interpolation=cv2.INTER_AREA)
        if writer is None:
            size = (frame.shape[1], frame.shape[0])
            writer = cv2.VideoWriter(
                str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
            )
        writer.write(frame)
        count += 1
    if writer is not None:
        writer.release()
    return count
