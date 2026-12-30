# Annotation pipeline

This folder contains the multi-view annotation pipeline of AssemblyHands-X. It takes the exocentric videos, the 3D hand keypoints, and the headset camera poses of AssemblyHands, and produces the SMPL-X annotations (`data/annotations/smplx_pipeline/${sequence}.npz`).

| Stage | Script | Description |
|:--|:--|:--|
| 1. 2D keypoint detection | `1_keypoints_2d/detect_and_estimate_pose.py` | Person detection (RTMDet) and whole-body 2D pose estimation (DWPose) in every view |
| | `1_keypoints_2d/track_person.py` | Person tracking (SORT) to identify the subject when several people are detected |
| 2. Weighted triangulation | `2_triangulation/triangulate.py` | 2D keypoint smoothing (Savitzky-Golay) and confidence-weighted triangulation of the upper body; hand keypoints are taken from AssemblyHands |
| 3. Head keypoints | `3_head_keypoints/propagate_head_keypoints.py` | Propagation of the manually annotated head keypoints to all frames |
| 4. SMPL-X fitting | `4_smplx_fitting/estimate_initial_smplx.py` | Initial SMPL-X estimation (SMPLest-X) from one view |
| | `4_smplx_fitting/estimate_masks.py` | Person mask estimation (SAM 2) in every view |
| | `4_smplx_fitting/fit_per_frame.py` | Per-frame fitting with keypoint, mask, and prior losses |
| | `4_smplx_fitting/fit_per_sequence.py` | Per-sequence fitting with a shared shape and a smoothness loss |

## Setup
### Third-party repositories
The pipeline uses the following third-party repositories.

| Third-party repository | Purpose | Used by |
|:--|:--|:--|
| [MMPose](https://github.com/open-mmlab/mmpose) | Person detection and 2D pose estimation | `detect_and_estimate_pose.py` |
| [SORT](https://github.com/abewley/sort) | Person tracking | `track_person.py` |
| [SMPLest-X](https://github.com/MotrixLab/SMPLest-X) | Initial SMPL-X estimation | `estimate_initial_smplx.py` |
| [SAM 2](https://github.com/facebookresearch/sam2) | Person mask estimation | `estimate_masks.py` |

They are included as submodules in `annotation/third_party`. Get them with the command below.
```
git submodule update --init
```

### Environments
The pipeline requires additional packages on top of the uv environment of the [main README](../README.md#environment-setup). Install them with the command below.
```
uv sync --group annotation
```

Since MMPose and SAM 2 require different versions of PyTorch, we provide a separate environment for each of them (`annotation/envs/mmpose` and `annotation/envs/sam2`). Use `uv run --project` to switch to them (see the [Run](#run) section for the commands).

### Data and checkpoints
- In addition to the files listed in the [main README](../README.md#dataset-preparation), download the following files required to run the pipeline.
    - AssemblyHands annotations (3D hand keypoints, headset poses): \[[Google Drive](https://drive.google.com/drive/folders/1mPif4HbxfDbmAu7_prsVxqknL7nbJulI?usp=sharing)\]
    - Additional SMPL-X files for SMPLest-X
        - `MANO_SMPLX_vertex_ids.pkl`, `SMPL-X__FLAME_vertex_ids.npy`, `SMPLX_FEMALE.npz`, `SMPLX_MALE.npz`: \[[SMPL-X](https://smpl-x.is.tue.mpg.de/)\]
        - `SMPLX_to_J14.pkl`: \[[ExPose](https://github.com/vchoutas/expose#preparing-the-data)\]
    - Checkpoints
        - DWPose (`dw-ll_ucoco_384.pth`): \[[Hugging Face](https://huggingface.co/yzd-v/DWPose/tree/main)\]
        - RTMDet (`rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth`): \[[OpenMMLab](https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth) (direct link)\]
        - SAM 2 (`sam2.1_hiera_large.pt`): \[[SAM 2](https://github.com/facebookresearch/sam2#download-checkpoints)\]
        - SMPLest-X (`smplest_x_h.pth.tar`): \[[Hugging Face](https://huggingface.co/waanqii/SMPLest-X/tree/main)\]

- Place the downloaded files as follows.
```
data
├── annotations
│   └── assemblyhands
│       ├── train
│       │   ├── assemblyhands_train_ego_calib_v1-1.json
│       │   └── assemblyhands_train_joint_3d_v1-1.json
│       ├── val
│       └── test
├── body_models
│   └── smplx
│       ├── MANO_SMPLX_vertex_ids.pkl
│       ├── SMPL-X__FLAME_vertex_ids.npy
│       ├── SMPLX_FEMALE.npz
│       ├── SMPLX_MALE.npz
│       ├── SMPLX_NEUTRAL.npz
│       └── SMPLX_to_J14.pkl
├── checkpoints
│   ├── mmpose
│   │   ├── dw-ll_ucoco_384.pth
│   │   └── rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth
│   ├── sam2
│   │   └── sam2.1_hiera_large.pt
│   └── smplest_x
│       └── smplest_x_h.pth.tar
└── videos
    └── exo_videos
```

- Extract the image frames of the videos. The frames are saved as `data/images/exo_images_rectified/${sequence}/${view}/${frame_id}.jpg`. Since the frames of all sequences take a lot of disk space (about 700 GB), we recommend trying the pipeline on a few sequences first with `--sequences`.
```
uv run python toolkit/scripts/extract_frames.py
```

## Run
Run the following scripts from the root of this repository. By default, they process all sequences. Use `--sequences` to process only some of them.

The steps that use a GPU (2D keypoint detection, SMPLest-X, SAM 2, per-frame fitting, and per-sequence fitting) take a long time. Since they process each sequence independently, we recommend running them in parallel if you have several GPUs, with different `--sequences` on each GPU.

The result of each stage can be checked with `visualize.py`, which overlays the results given to `--show` on the exocentric videos. It saves `${sequence}.mp4` in `--output-dir`, or `${sequence}/${frame_id}.jpg` when frames are selected with `--frames`.

### 1. 2D keypoint detection
Detect the people and estimate their 2D keypoints in every view. The results are saved as `data/intermediate/keypoints_2d/${sequence}/${view}/${frame_id}.json`.
```
uv run --project annotation/envs/mmpose python annotation/1_keypoints_2d/detect_and_estimate_pose.py
```
Since the detector may find more than one person in a frame, we track the people with SORT to identify the subject, which gives `data/intermediate/person_index.yaml`.
```
uv run python annotation/1_keypoints_2d/track_person.py
```
The tracking result may contain errors. To check it, the command below draws the detected boxes on the frames with more than one person, with the box identified as the subject in green.
```
uv run python annotation/visualize.py --sequence ${sequence} --show detections --label \
    --frames multi-detection --person-index data/intermediate/person_index.yaml \
    --output-dir output/vis_person_index
```
We provide the manually corrected result as `manual/person_index.yaml`, which the later stages use.

### 2. Weighted triangulation
Triangulate the upper-body keypoints of the subject from the 2D keypoints of all views, weighting each view by its confidence. Temporal outliers of the triangulated keypoints are replaced by interpolation. The hand keypoints are copied from AssemblyHands, and the result is saved as `data/intermediate/keypoints_3d/${sequence}/${frame_id}.json`.
```
uv run python annotation/2_triangulation/triangulate.py
```
To check the result, the command below overlays the 3D keypoints on the exocentric videos.
```
uv run python annotation/visualize.py --sequence ${sequence} --show keypoints_3d \
    --start-sec 30 --duration-sec 10 --output-dir output/vis_keypoints_3d
```

### 3. Head keypoints
The headset is rigidly attached to the head, so the ears and the jaw are fixed in the headset coordinates. `manual/head_keypoints.yaml` stores these three points for each sequence. In the paper, they are triangulated from 2D annotations of a single frame. For the released annotations, we instead determined them manually so that they fit the whole sequence.

The script below places the three points in every frame using the headset poses of AssemblyHands, and replaces the triangulated ears and jaw with them. The result is saved as `data/intermediate/keypoints_3d_head_replaced/${sequence}/${frame_id}.json`.
```
uv run python annotation/3_head_keypoints/propagate_head_keypoints.py
```
To check the head keypoints, the command below overlays the resulting 3D keypoints on the exocentric videos.
```
uv run python annotation/visualize.py --sequence ${sequence} --show keypoints_3d_head_replaced \
    --start-sec 30 --duration-sec 10 --output-dir output/vis_keypoints_3d_head_replaced
```

### 4. SMPL-X fitting
The fitting needs two more inputs, the initial SMPL-X parameters estimated by SMPLest-X and the masks of the subject predicted by SAM 2. The commands below save them in `data/intermediate/smplx_init` and `data/intermediate/masks`.
```
uv run python annotation/4_smplx_fitting/estimate_initial_smplx.py
uv run --project annotation/envs/sam2 python annotation/4_smplx_fitting/estimate_masks.py
```
Then fit SMPL-X to each frame using the 3D keypoints and the masks. The result is saved as `data/intermediate/smplx_per_frame/${sequence}/${frame_id}.json`.
```
uv run python annotation/4_smplx_fitting/fit_per_frame.py
```
Finally, refine the per-frame fits over each sequence with a single body shape and a smoothness loss. The result is saved as `data/annotations/smplx_pipeline/${sequence}.npz`, in the same format as the released annotations.
```
uv run python annotation/4_smplx_fitting/fit_per_sequence.py
```
If a sequence does not fit in the GPU memory, divide it into parts with `--num-splits`. The hyper-parameters of both fitting steps are in `configs/fit_per_frame.yaml` and `configs/fit_per_sequence.yaml`.

To check the result, the command below overlays the mesh of the final annotations and the outline of the masks on the exocentric videos. Use `--show smplx_per_frame` to see the per-frame fits instead.
```
uv run python annotation/visualize.py --sequence ${sequence} --show smplx masks \
    --start-sec 30 --duration-sec 10 --output-dir output/vis_smplx
```
