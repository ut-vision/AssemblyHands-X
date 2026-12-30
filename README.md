# [WACV 2027] AssemblyHands-X: Modeling Hand, Body, and Visual Context for Understanding Bimanual Human Activities

![Python 3.10](https://img.shields.io/badge/python-3.10-DodgerBlue.svg?style=plastic) ![License CC BY-NC](https://img.shields.io/badge/license-CC_BY--NC-DodgerBlue.svg?style=plastic)

[Tatsuro Banno](https://tatsubanno.github.io/)<sup>1</sup>, [Takehiko Ohkawa](https://tkhkaeio.github.io/)<sup>1</sup>, [Naru Suzuki](https://narusuzuki.github.io/)<sup>1</sup>, [Ruicong Liu](https://ruicongliu.github.io/)<sup>1</sup>, [Taein Kwon](https://taeinkwon.com/)<sup>2</sup>, [Kun He](https://kunhe.github.io/)<sup>3</sup>, [Risa Shinoda](https://dahlian00.github.io/)<sup>1</sup>, [Ryosuke Furuta](https://rfuruta.github.io/)<sup>1</sup>, [Yoichi Sato](https://sites.google.com/ut-vision.org/ysato/)<sup>1</sup>

<sup>1</sup>The University of Tokyo, <sup>2</sup>University of Oxford, <sup>3</sup>Meta Reality Labs

\[[Project Page](https://tatsubanno.github.io/assemblyhands-x/)\] \[[arXiv](https://arxiv.org/abs/2509.23888)\] \[[Dataset](https://huggingface.co/datasets/ut-vision/AssemblyHands-X)\]

![teaser](assets/teaser.webp)

This repository provides
- `toolkit/`: data loading and visualization tools for the AssemblyHands-X dataset.
- `annotation/`: code for our multi-view SMPL-X annotation pipeline.

## Abstract
Bimanual human activities inherently involve coordinated movements of the hands and body, which are also grounded in the surrounding visual context such as the objects being manipulated. Despite this tight coordination, existing benchmarks are not designed to study this synergy systematically: annotating either hand or body pose alone, or relying on marker-based capture that alters the visual appearance away from natural recordings. To bridge this gap, we introduce AssemblyHands-X, the first markerless 3D hand-body benchmark for understanding bimanual human activities. Building on the multi-view markerless videos of the Assembly101 dataset, we reconstruct temporally consistent SMPL-X hand-body motion for 2.8M images through a multi-view annotation pipeline. Using this dataset, we systematically analyze how the synergy among hand, body, and visual cues influences bimanual action recognition. Through experiments with multi-view annotated poses on AssemblyHands-X and single-view estimated poses on the large-scale Assembly101 dataset, we show that (1) combining 3D hand and body cues significantly improves verb recognition, with gains of 24.0% / 3.9% over body / hand alone on AssemblyHands-X and 9.6% / 4.2% gains on Assembly101; (2) modeling these pose cues jointly with video further boosts action recognition performance, yielding a 5.8% gain over video alone on Assembly101. These findings highlight the importance of modeling multimodal synergy for a holistic understanding of bimanual activities.

## Environment setup
We use [uv](https://docs.astral.sh/uv/) to manage the environment.
```bash
git clone https://github.com/ut-vision/AssemblyHands-X.git
cd AssemblyHands-X
uv sync
```
This installs the dependencies into `.venv`. To run a script in this environment, use `uv run python ...`.

Mesh rendering uses [pyrender](https://github.com/mmatl/pyrender) with the EGL backend by default. On a machine without a GPU, set `PYOPENGL_PLATFORM=osmesa`.

## Dataset preparation
- Download the following files.
    - SMPL-X annotations of AssemblyHands-X: \[[Hugging Face](https://huggingface.co/datasets/ut-vision/AssemblyHands-X)\]
    - SMPL-X body model (`SMPLX_NEUTRAL.npz`): \[[SMPL-X website](https://smpl-x.is.tue.mpg.de/)\]
    - Exocentric videos and camera calibration of AssemblyHands: \[[Google Drive](https://drive.google.com/drive/folders/1e_TIb2et_bBoa15DoBFjDT3pV-Ivqqzl?usp=sharing)\]

- Link your data directory `${DATA_DIR}` to this codebase.
```
ln -s ${DATA_DIR} data
```

- Place the downloaded files as follows.
```
data
├── annotations
│   └── smplx
│       ├── nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345.npz
│       └── ...
├── body_models
│   └── smplx
│       └── SMPLX_NEUTRAL.npz
└── videos
    └── exo_videos
        ├── nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345
        │   ├── C10095_rgb.mp4
        │   ├── ...
        │   ├── C10404_rgb.mp4
        │   ├── calib.txt
        │   └── crop_bbox.json
        └── ...
```

## Annotation format
`data/annotations/smplx/${sequence}.npz` contains the SMPL-X parameters of all `N` annotated frames of a sequence.

| Key | Shape | Description |
|:--|:--|:--|
| `frame_ids` | `(N,)` | frame id of each annotated frame as a 6-digit string (e.g., `"000520"`), as in AssemblyHands |
| `betas` | `(10,)` | body shape, shared by all frames of the sequence |
| `transl` | `(N, 3)` | global translation in meters |
| `global_orient` | `(N, 3)` | global orientation in axis-angle |
| `body_pose` | `(N, 21, 3)` | body joint rotations in axis-angle |
| `left_hand_pose` | `(N, 15, 3)` | left hand joint rotations in axis-angle (no PCA) |
| `right_hand_pose` | `(N, 15, 3)` | right hand joint rotations in axis-angle (no PCA) |

The parameters are defined in the world coordinate system shared by all cameras, for the neutral SMPL-X model with `num_betas=10`, `use_pca=False`, and `flat_hand_mean=False`. The jaw pose, eye poses, and facial expression are not annotated and are set to zero.

Frame ids follow the 60 fps frame numbering of Assembly101, while the videos and annotations are given at 30 fps. Hence the frame ids of a sequence increase by 2 (e.g., `000520`, `000522`, ...), and the i-th frame of a video corresponds to the i-th annotated frame.

Exocentric views:

| v1 | v2 | v3 | v4 | v5 | v6 | v7 | v8 |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| `C10095_rgb` | `C10115_rgb` | `C10118_rgb` | `C10119_rgb` | `C10379_rgb` | `C10390_rgb` | `C10395_rgb` | `C10404_rgb` |

> [!NOTE]
> In our camera setup, the subject's lower body (e.g., the legs) is seldom observed. Therefore, we annotate its poses mainly with the smoothness and regularization terms, which can sometimes be inaccurate.
>
> If you use the full-body poses of this dataset, consider masking out the lower-body joints depending on your use case.

## Example of data loading
```python
from ahx import load_calib, load_smplx_npz
from ahx.smplx_utils import build_smplx_model, forward_smplx

sequence = "nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345"
seq = load_smplx_npz(f"data/annotations/smplx/{sequence}.npz")
cameras = load_calib(f"data/videos/exo_videos/{sequence}/calib.txt")

# 3D mesh vertices and joints of all N frames (world coordinates, meters)
body_model = build_smplx_model("data/body_models/smplx/SMPLX_NEUTRAL.npz")
vertices, joints = forward_smplx(body_model, seq)  # (N, 10475, 3), (N, 144, 3)

# 2D joints projected onto a camera view (pixels)
joints_2d = cameras["C10118_rgb"].world_to_image(joints)  # (N, 144, 2)
```

## Visualization
This script overlays the SMPL-X annotations on the exocentric videos.
```
uv run python toolkit/scripts/visualize.py \
    --sequence nusar-2021_action_both_9012-c07c_9012_user_id_2021-02-01_164345 \
    --views C10118_rgb C10119_rgb --start-sec 30 --duration-sec 10
```
The result is saved as `output/vis_gt/${sequence}.mp4`.

|                           |
|:-------------------------:|
|<img src="assets/vis/overlay_001016.webp" width="800"> |
|<img src="assets/vis/overlay_008610.webp" width="800"> |

## Annotation pipeline
We release the code of our multi-view SMPL-X annotation pipeline in `annotation/`. See [annotation/README.md](annotation/README.md) for how to run it.

## Acknowledgement
AssemblyHands-X is built upon the [Assembly101](https://assembly-101.github.io/) and [AssemblyHands](https://assemblyhands.github.io/) datasets, and uses the [SMPL-X](https://smpl-x.is.tue.mpg.de/) body model. We thank the authors for making their data and code publicly available.

## Citation & license
Please cite the following article if our code or dataset helps you.
```
@inproceedings{banno2027assemblyhands,
  title={AssemblyHands-X: Modeling Hand, Body, and Visual Context for Understanding Bimanual Human Activities},
  author={Banno, Tatsuro and Ohkawa, Takehiko and Suzuki, Naru and Liu, Ruicong and Kwon, Taein and He, Kun and Shinoda, Risa and Furuta, Ryosuke and Sato, Yoichi},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year={2027},
  pages={11035-11045}
}
```

AssemblyHands-X is CC-BY-NC 4.0 licensed, as found in the [LICENSE](LICENSE) file.
