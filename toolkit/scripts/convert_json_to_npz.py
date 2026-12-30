"""Pack per-frame SMPL-X json files into one npz file per sequence.

Reads   <json-root>/<sequence>/<frame_id>.json   (output of the annotation pipeline)
Writes  <output-dir>/<sequence>.npz              (released annotation format)

Example:
    python toolkit/scripts/convert_json_to_npz.py \
        --json-root /path/to/smplx/multiview \
        --output-dir data/annotations/smplx
"""

import argparse
from pathlib import Path

import numpy as np

from ahx.constants import FRAME_STEP
from ahx.io import load_smplx_json_dir, save_smplx_npz


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--json-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequences", nargs="+", default=None, help="default: all")
    args = parser.parse_args()

    sequences = args.sequences or sorted(p.name for p in args.json_root.iterdir() if p.is_dir())

    for sequence in sequences:
        seq = load_smplx_json_dir(args.json_root / sequence)

        num_nan = sum(int(np.isnan(v).any(axis=tuple(range(1, v.ndim))).sum())
                      for v in seq.params.values())
        contiguous = bool((np.diff(seq.frame_ids.astype(int)) == FRAME_STEP).all())
        out_path = args.output_dir / f"{sequence}.npz"
        save_smplx_npz(seq, out_path)
        print(f"{out_path}: {len(seq)} frames "
              f"({seq.frame_ids[0]}-{seq.frame_ids[-1]}), "
              f"nan_entries={num_nan}, contiguous={contiguous}")


if __name__ == "__main__":
    main()
