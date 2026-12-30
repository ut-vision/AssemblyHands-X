"""Constants shared across the AssemblyHands-X toolkit."""

# Sequences of each split (same split as AssemblyHands).
_PREFIX = "nusar-2021_action_both_"
SEQUENCES = {
    split: tuple(_PREFIX + name for name in names)
    for split, names in {
        "train": (
            "9014-a23_9014_user_id_2021-02-02_142800",
            "9015-b05b_9015_user_id_2021-02-02_161800",
            "9026-c12b_9026_user_id_2021-02-03_171236",
            "9034-c08b_9034_user_id_2021-02-23_175357",
            "9041-c07c_9041_user_id_2021-02-05_104114",
            "9051-c10a_9051_user_id_2021-02-22_120421",
            "9053-c08b_9053_user_id_2021-02-08_140757",
            "9054-c01a_9054_user_id_2021-02-08_160424",
            "9062-a21_9062_user_id_2021-02-09_151231",
            "9071-c14a_9071_user_id_2021-02-11_092353",
            "9072-c10a_9072_user_id_2021-02-11_112415",
            "9075-c08b_9075_user_id_2021-02-12_101609",
            "9076-c13d_9076_user_id_2021-02-12_115510",
            "9085-c10a_9085_user_id_2021-02-22_174720",
        ),
        "val": (
            "9012-c07c_9012_user_id_2021-02-01_164345",
            "9081-c11b_9081_user_id_2021-02-12_161433",
        ),
        "test": (
            "9021-c10a_9021_user_id_2021-02-23_100458",
            "9034-c08b_9034_user_id_2021-02-04_161726",
            "9061-c13d_9061_user_id_2021-02-09_143830",
            "9074-a29_9074_user_id_2021-02-11_154856",
        ),
    }.items()
}

# The 8 static exocentric RGB cameras of Assembly101 / AssemblyHands.
EXO_VIEWS = {
    "v1": "C10095_rgb",
    "v2": "C10115_rgb",
    "v3": "C10118_rgb",
    "v4": "C10119_rgb",
    "v5": "C10379_rgb",
    "v6": "C10390_rgb",
    "v7": "C10395_rgb",
    "v8": "C10404_rgb",
}
EXO_VIEW_NAMES = tuple(EXO_VIEWS.values())

# Videos and annotations are given at 30 fps, but frame ids follow the original
# 60 fps capture of Assembly101, so consecutive annotated frames differ by 2.
VIDEO_FPS = 30
FRAME_STEP = 2

# Per-frame SMPL-X parameters stored in the annotation files and their shapes.
SMPLX_PARAM_SHAPES = {
    "transl": (3,),
    "global_orient": (3,),
    "body_pose": (21, 3),
    "left_hand_pose": (15, 3),
    "right_hand_pose": (15, 3),
}
NUM_BETAS = 10

# ---------------------------------------------------------------------------
# SMPL-X joint indices (144 joints, i.e. smplx.create(..., use_face_contour=True))
# ---------------------------------------------------------------------------
LEFT_SHOULDER, RIGHT_SHOULDER = 16, 17
LEFT_ELBOW, RIGHT_ELBOW = 18, 19
LEFT_WRIST, RIGHT_WRIST = 20, 21

ARM_JOINTS = (16, 17, 18, 19, 20, 21)
ARM_BONES = ((16, 18), (18, 20), (17, 19), (19, 21), (16, 17))

# AssemblyHands hand keypoint order (0-20: right, 21-41: left; each finger is
# listed tip -> MCP in the order thumb, index, middle, ring, pinky, then wrist)
# expressed as SMPL-X joint indices.
ASSEMBLYHANDS_TO_SMPLX_RIGHT = (
    71, 54, 53, 52,  # thumb
    72, 42, 41, 40,  # index
    73, 45, 44, 43,  # middle
    74, 51, 50, 49,  # ring
    75, 48, 47, 46,  # pinky
    21,  # wrist
)
ASSEMBLYHANDS_TO_SMPLX_LEFT = (
    66, 39, 38, 37,  # thumb
    67, 27, 26, 25,  # index
    68, 30, 29, 28,  # middle
    69, 36, 35, 34,  # ring
    70, 33, 32, 31,  # pinky
    20,  # wrist
)
ASSEMBLYHANDS_TO_SMPLX = ASSEMBLYHANDS_TO_SMPLX_RIGHT + ASSEMBLYHANDS_TO_SMPLX_LEFT


def _hand_bones(order):
    """Bones (tip -> ... -> MCP -> wrist) for one hand given in AssemblyHands order."""
    wrist = order[20]
    bones = []
    for f in range(5):
        tip, dip, pip, mcp = order[4 * f : 4 * f + 4]
        bones += [(tip, dip), (dip, pip), (pip, mcp), (mcp, wrist)]
    return tuple(bones)


HAND_JOINTS = ASSEMBLYHANDS_TO_SMPLX
HAND_BONES = _hand_bones(ASSEMBLYHANDS_TO_SMPLX_RIGHT) + _hand_bones(
    ASSEMBLYHANDS_TO_SMPLX_LEFT
)

# Joints and bones drawn by default: both arms and both hands.
VIS_JOINTS = tuple(dict.fromkeys(ARM_JOINTS + HAND_JOINTS))
VIS_BONES = ARM_BONES + HAND_BONES
