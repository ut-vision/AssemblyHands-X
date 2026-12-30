"""Loading and saving of AssemblyHands-X SMPL-X annotations."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from .constants import NUM_BETAS, SMPLX_PARAM_SHAPES


@dataclass
class SmplxSequence:
    """World-coordinate SMPL-X annotations of one sequence.

    Attributes:
        name: sequence name (``nusar-2021_action_both_...``).
        frame_ids: (N,) 6-digit frame id strings such as ``"000520"`` (60 fps
            frame numbering of Assembly101, step 2), as in AssemblyHands.
        betas: (10,) shape parameters shared by all frames.
        params: per-frame parameters, all float32 axis-angle / meters:
            ``transl`` (N, 3), ``global_orient`` (N, 3), ``body_pose`` (N, 21, 3),
            ``left_hand_pose`` (N, 15, 3), ``right_hand_pose`` (N, 15, 3).
    """

    name: str
    frame_ids: np.ndarray
    betas: np.ndarray
    params: Dict[str, np.ndarray]

    def __len__(self) -> int:
        return len(self.frame_ids)

    def select(self, indices: Sequence[int]) -> "SmplxSequence":
        """Return a new sequence holding only the frames at ``indices``."""
        indices = np.asarray(indices)
        return SmplxSequence(
            name=self.name,
            frame_ids=self.frame_ids[indices],
            betas=self.betas,
            params={k: v[indices] for k, v in self.params.items()},
        )

    def subsample(self, num_frames: Optional[int] = None, stride: int = 1):
        """Keep every ``stride``-th frame, then at most ``num_frames`` evenly spaced ones."""
        indices = np.arange(0, len(self), stride)
        if num_frames is not None and len(indices) > num_frames:
            pick = np.round(np.linspace(0, len(indices) - 1, num_frames)).astype(int)
            indices = indices[np.unique(pick)]
        return self.select(indices)


def load_smplx_npz(path) -> SmplxSequence:
    """Load one released annotation file (``<sequence>.npz``)."""
    path = Path(path)
    with np.load(path) as data:
        return SmplxSequence(
            name=path.stem,
            frame_ids=data["frame_ids"],
            betas=data["betas"],
            params={k: data[k] for k in SMPLX_PARAM_SHAPES},
        )


def save_smplx_npz(seq: SmplxSequence, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, frame_ids=seq.frame_ids, betas=seq.betas, **seq.params
    )


def load_smplx_json_dir(sequence_dir) -> SmplxSequence:
    """Load per-frame json annotations (``<sequence_dir>/<frame_id>.json``).

    This is the raw output format of the annotation pipeline. ``betas`` must be
    identical in every frame of a sequence.
    """
    sequence_dir = Path(sequence_dir)
    paths = sorted(sequence_dir.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No json files in {sequence_dir}")

    frame_ids = np.array([p.stem for p in paths])
    params = {
        k: np.empty((len(paths),) + shape, dtype=np.float32)
        for k, shape in SMPLX_PARAM_SHAPES.items()
    }
    betas = None
    for i, p in enumerate(paths):
        frame = json.loads(p.read_text())
        frame_betas = np.asarray(frame["betas"], dtype=np.float32).reshape(NUM_BETAS)
        if betas is None:
            betas = frame_betas
        elif not np.array_equal(betas, frame_betas):
            raise ValueError(f"betas differ within a sequence: {p}")
        for k, shape in SMPLX_PARAM_SHAPES.items():
            params[k][i] = np.asarray(frame[k], dtype=np.float32).reshape(shape)

    return SmplxSequence(
        name=sequence_dir.name, frame_ids=frame_ids, betas=betas, params=params
    )
