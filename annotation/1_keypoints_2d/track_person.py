"""Stage 1: find the frames in which the subject is not the first detected person.

Reads   <data-dir>/intermediate/keypoints_2d/<sequence>/<view>/<frame_id>.json   (stage 1)
Writes  <data-dir>/intermediate/person_index.yaml

The pose estimator sorts the detected people by score, so the subject is
usually the first one (index 0). To catch the exceptions, the detected boxes of
each view are tracked with SORT, the subject is taken to be the track that is
most often matched to the first detection, and the frames in which that track
is matched to another detection are written as::

    {sequence: {view: {frame_id: index of the subject}}}

The pipeline reads the curated annotation/manual/person_index.yaml by default;
pass this output with ``--person-index`` to the later stages to use it instead.

Needs filterpy, scikit-image, matplotlib and scipy (the ``annotation`` group of pyproject.toml).
SORT is taken from the ``annotation/third_party/sort`` submodule,
which this script puts on ``sys.path``.

Example:
    python annotation/1_keypoints_2d/track_person.py \
        --sequences nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
from tqdm import tqdm

from ahx.constants import EXO_VIEW_NAMES, SEQUENCES
from ahx_annotation.io import list_frame_ids, save_person_index
from ahx_annotation.paths import ANNOTATION_ROOT, DataPaths

# sort.py selects the TkAgg backend of matplotlib when it is imported, which
# needs a display; the tracker itself does not plot anything.
sys.path.insert(0, str(ANNOTATION_ROOT / "third_party" / "sort"))
_matplotlib_use, matplotlib.use = matplotlib.use, lambda *args, **kwargs: None
from sort import Sort  # noqa: E402

matplotlib.use = _matplotlib_use

MAX_AGE = 1
MIN_HITS = 3
IOU_THRESHOLD = 0.3


def box_iou(a, b) -> float:
    """Intersection over union of two ``x1, y1, x2, y2`` boxes."""
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection)
    return intersection / union if union > 0 else 0.0


def load_detections(json_path: Path) -> np.ndarray:
    """Detected boxes of one frame as (N, 5) ``x1, y1, x2, y2, score``."""
    with open(json_path) as f:
        instances = json.load(f)["instance_info"]
    detections = [instance["bbox"][0] + [instance["bbox_score"]] for instance in instances]
    return np.asarray(detections, dtype=float).reshape(-1, 5)


def track_subject(view_dir: Path) -> dict:
    """``{frame_id: index}`` of the frames of one view where the subject is not index 0."""
    tracker = Sort(max_age=MAX_AGE, min_hits=MIN_HITS, iou_threshold=IOU_THRESHOLD)
    tracks_per_frame = {}  # frame_id -> {detection index: track id}
    for frame_id in tqdm(list_frame_ids(view_dir), desc=view_dir.name, leave=False):
        detections = load_detections(view_dir / f"{frame_id}.json")
        detection_to_track = {}
        for *track_box, track_id in tracker.update(detections):
            ious = [box_iou(track_box, detection[:4]) for detection in detections]
            if ious and max(ious) >= IOU_THRESHOLD:
                detection_to_track[int(np.argmax(ious))] = int(track_id)
        tracks_per_frame[frame_id] = detection_to_track

    first_detection_tracks = Counter(
        tracks[0] for tracks in tracks_per_frame.values() if 0 in tracks)
    if not first_detection_tracks:
        return {}
    subject = first_detection_tracks.most_common(1)[0][0]

    person_index = {}
    for frame_id, tracks in tracks_per_frame.items():
        index = next((i for i, track_id in tracks.items() if track_id == subject), 0)
        if index != 0:
            person_index[frame_id] = index
    return person_index


def main():
    all_sequences = [s for sequences in SEQUENCES.values() for s in sequences]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=None,
                        help="default: <data-dir>/intermediate/person_index.yaml")
    parser.add_argument("--sequences", nargs="+", default=all_sequences, help="default: all")
    parser.add_argument("--views", nargs="+", default=list(EXO_VIEW_NAMES),
                        choices=EXO_VIEW_NAMES, metavar="VIEW", help="default: all 8 views")
    args = parser.parse_args()

    person_index = {}
    for sequence in args.sequences:
        paths = DataPaths(args.data_dir, sequence)
        views = {}
        for view in tqdm(sorted(args.views), desc=sequence[:45]):
            frames = track_subject(paths.keypoints_2d_dir / view)
            if frames:
                views[view] = frames
        if views:
            person_index[sequence] = views

    output = args.output or args.data_dir / "intermediate" / "person_index.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    save_person_index(output, person_index)
    num_frames = sum(len(frames) for views in person_index.values() for frames in views.values())
    print(f"{output}: {num_frames} frames where the subject is not the first detection")


if __name__ == "__main__":
    main()
