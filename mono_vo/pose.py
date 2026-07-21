"""Relative pose estimation and SE(3) pose composition.

Study list rows this covers:
  - Math & Geometry -> Non-linear Least Squares, ICP  (essential matrix
    estimation is a least-squares problem under the hood; cv2.findEssentialMat
    solves it with RANSAC + the 5/8-point algorithm)
  - Math & Geometry -> Lie Groups / Lie Algebra (SO(3), SE(3))  (pose
    composition below is doing SE(3) group multiplication; see the "micro Lie
    theory" resource in the study doc)
"""

import numpy as np
import cv2


def estimate_relative_pose(
    prev_pts: np.ndarray, curr_pts: np.ndarray, K: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate the camera motion between two frames from matched 2D points.

    Returns (R, t, mask) where R (3x3) and t (3x1, UNIT NORM -- monocular
    motion is only known up to scale) take points from the previous camera
    frame into the current one.
    """
    E, mask = cv2.findEssentialMat(
        curr_pts, prev_pts, K, method=cv2.RANSAC, prob=0.999, threshold=1.0
    )
    _, R, t, mask_pose = cv2.recoverPose(E, curr_pts, prev_pts, K, mask=mask)
    return R, t, mask_pose


def to_se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Pack a rotation + translation into a 4x4 homogeneous transform."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t.reshape(3)
    return T


def compose(global_pose: np.ndarray, relative_pose: np.ndarray) -> np.ndarray:
    """Chain a new relative motion onto the accumulated global pose.

    This is plain SE(3) composition (matrix multiplication). It's simple
    here, but it's exactly the operation that gets non-trivial once you
    start optimizing over many poses at once (pose graphs, bundle
    adjustment) -- that's where the Lie algebra formulation from the
    "micro Lie theory" paper actually starts to pay off, because you
    optimize small deltas in the tangent space instead of raw matrices.
    """
    return global_pose @ relative_pose


# TODO (Milestone 2 - replace the black box):
# cv2.findEssentialMat + recoverPose is doing two things you should eventually
# implement yourself, per the Math & Geometry section:
#   1. The 8-point algorithm to solve for E via linear least squares (this is
#      literally the "Non-linear Least Squares" row applied to epipolar
#      geometry -- start with the linear 8-point version, it's genuinely
#      least squares, not non-linear).
#   2. Decomposing E into the 4 candidate (R, t) pairs and picking the one
#      with positive depth (cheirality check) -- this is what recoverPose
#      does internally.
# Doing this once by hand is what makes "Non-linear Least Squares" and
# "Direct Linear Transform" in the study doc click. After that, go back to
# using cv2's version -- it's more robust (RANSAC) and there's no reason to
# keep the hand-rolled one in the real pipeline.
#
# TODO (Milestone 3 - Lie groups):
# Swap the (R, t) representation for an so3/SE3 tangent-space representation
# (e.g. using the `manif` or `Sophus` bindings, or just hand-rolling
# exp/log maps for SO(3) with Rodrigues' formula) and re-implement `compose`
# in terms of it. This is prep work for Kalman/EKF fusion (Milestone 4) and
# for graph-based SLAM later, where states are optimized in the tangent
# space rather than as raw rotation matrices.
