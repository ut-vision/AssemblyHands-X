"""Extract image frames from the rectified exocentric videos of AssemblyHands.

Reads   <data-dir>/videos/exo_videos/<sequence>/<view>.mp4
Writes  <data-dir>/images/exo_images_rectified/<sequence>/<view>/<frame_id>.jpg

Frame ids are taken from the ``crop_bbox.json`` next to the videos, so the
image names match the annotation frame ids (e.g. 000520.jpg, 000522.jpg, ...).

This is only needed if you want image files (e.g. for a data loader); the
visualization reads the videos directly. Extracting every frame of all 8 views
takes a lot of disk space; use --sequences / --views / --stride to limit it.

Example:
    python toolkit/scripts/extract_frames.py \
        --sequences nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345 \
        --views C10118_rgb --stride 30
"""

import argparse
from pathlib import Path

from tqdm import tqdm

from ahx.constants import EXO_VIEW_NAMES
from ahx.video import extract_frames, load_frame_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="default: <data-dir>/images/exo_images_rectified")
    parser.add_argument("--sequences", nargs="+", default=None, help="default: all")
    parser.add_argument("--views", nargs="+", default=list(EXO_VIEW_NAMES),
                        choices=EXO_VIEW_NAMES, metavar="VIEW", help="default: all 8 views")
    parser.add_argument("--stride", type=int, default=1,
                        help="keep every N-th frame of the 30 fps video")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    videos_dir = args.data_dir / "videos" / "exo_videos"
    output_dir = args.output_dir or args.data_dir / "images" / "exo_images_rectified"
    sequences = args.sequences or sorted(p.name for p in videos_dir.iterdir() if p.is_dir())

    for sequence in sequences:
        sequence_dir = videos_dir / sequence
        frame_ids = load_frame_ids(sequence_dir / "crop_bbox.json")
        for view in tqdm(args.views, desc=sequence[:45]):
            extract_frames(
                sequence_dir / f"{view}.mp4",
                output_dir / sequence / view,
                frame_ids,
                stride=args.stride,
                jpeg_quality=args.jpeg_quality,
                overwrite=args.overwrite,
            )


if __name__ == "__main__":
    main()
