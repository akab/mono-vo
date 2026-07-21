"""Sparse feature tracking via Shi-Tomasi corners + Lucas-Kanade optical flow.

Study list row this covers: Feature Based Approaches -> Object Tracking.
"""

from __future__ import annotations

import numpy as np
import cv2

FEATURE_PARAMS = dict(maxCorners=1500, qualityLevel=0.01, minDistance=8, blockSize=7)
LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
)
MIN_TRACKED_FEATURES = 150


class FeatureTracker:
    """Keeps a set of 2D points tracked frame-to-frame with KLT.

    Re-detects fresh corners whenever the tracked count drops too low
    (points get lost off-screen or through occlusion).
    """

    def __init__(self):
        self.prev_frame: np.ndarray | None = None
        self.prev_points: np.ndarray | None = None

    def _detect(self, frame: np.ndarray) -> np.ndarray:
        pts = cv2.goodFeaturesToTrack(frame, mask=None, **FEATURE_PARAMS)
        return pts.reshape(-1, 2).astype(np.float32)

    def track(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (prev_points, curr_points) of matched, still-visible features.

        Call once per frame, in order. On the very first frame (or right after
        a re-detect), prev_points == curr_points since there's nothing to
        compare against yet -- the caller should skip pose estimation that frame.
        """
        if self.prev_frame is None or self.prev_points is None or len(self.prev_points) < MIN_TRACKED_FEATURES:
            self.prev_frame = frame
            self.prev_points = self._detect(frame)
            return self.prev_points, self.prev_points

        curr_points, status, _err = cv2.calcOpticalFlowPyrLK(
            self.prev_frame, frame, self.prev_points, None, **LK_PARAMS
        )
        status = status.reshape(-1).astype(bool)
        prev_matched = self.prev_points[status]
        curr_matched = curr_points[status]

        self.prev_frame = frame
        self.prev_points = curr_matched
        return prev_matched, curr_matched


# TODO (later, optional): Shi-Tomasi + KLT is the classic "sparse VO" choice and
# is fine to lean on long-term -- it's not something you need to hand-roll.
# If you want a deeper dive here, compare it against ORB detection + descriptor
# matching (see the "GroundingDINO" / zero-shot section for how far detection
# has moved since ORB) and note where KLT breaks: big motion blur, repeated
# texture, low light.
