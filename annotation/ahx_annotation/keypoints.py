"""Keypoint conventions of the annotation pipeline.

3D keypoints are stored in the SMPL-X joint order with 144 joints
(``smplx.create(..., use_face_contour=True)``). Only the joints below are
triangulated from the 2D detections; the hand joints come from AssemblyHands
(``ahx.constants.ASSEMBLYHANDS_TO_SMPLX``) and all other joints stay zero.
"""

NUM_SMPLX_JOINTS = 144

# (name, SMPL-X index, COCO-WholeBody index) of the triangulated joints.
TRIANGULATED_JOINTS = (
    ("left_ear", 59, 3),
    ("right_ear", 58, 4),
    ("left_shoulder", 16, 5),
    ("right_shoulder", 17, 6),
    ("left_hip", 1, 11),
    ("right_hip", 2, 12),
    ("left_elbow", 18, 7),
    ("right_elbow", 19, 8),
    ("left_wrist", 20, 9),
    ("right_wrist", 21, 10),
    ("contour_middle", 135, 31),  # middle of the face contour, i.e. the jaw
)
TRIANGULATED_SMPLX = tuple(smplx for _, smplx, _ in TRIANGULATED_JOINTS)
TRIANGULATED_COCO_WHOLEBODY = tuple(coco for _, _, coco in TRIANGULATED_JOINTS)

# Head joints, in the order used by the head keypoint files.
RIGHT_EAR, LEFT_EAR, JAW = 58, 59, 135
HEAD_JOINTS = (RIGHT_EAR, LEFT_EAR, JAW)

# Headset cameras that define the headset coordinate frame. The headset has
# four cameras; each position is named differently on the two devices used in
# Assembly101.
HEADSET_CAMERAS = {
    "e1": ("HMC_84346135_mono10bit", "HMC_21176875_mono10bit"),
    "e2": ("HMC_84347414_mono10bit", "HMC_21176623_mono10bit"),
    "e3": ("HMC_84355350_mono10bit", "HMC_21110305_mono10bit"),
}
