"""Wires camera + tracker + pose estimation + trajectory together, one frame at a time."""

import numpy as np

from .camera import Camera
from .pose import compose, estimate_relative_pose, to_se3
from .tracker import FeatureTracker
from .trajectory import Trajectory


class VOPipeline:
    def __init__(self, camera: Camera):
        self.camera = camera
        self.tracker = FeatureTracker()
        self.trajectory = Trajectory()
        self._frame_count = 0

    def process(self, frame: np.ndarray) -> None:
        prev_pts, curr_pts = self.tracker.track(frame)
        self._frame_count += 1

        # First frame (or a frame right after re-detection) has nothing to
        # compare against yet -- prev_pts is curr_pts, skip pose estimation.
        if prev_pts is curr_pts or len(prev_pts) < 8:
            return

        R, t, _mask = estimate_relative_pose(prev_pts, curr_pts, self.camera.K)
        relative_pose = to_se3(R, t)

        # Camera moved by `relative_pose`; the pose recovered from the
        # essential matrix maps curr -> prev, so invert it to get prev -> curr.
        new_pose = compose(self.trajectory.current, np.linalg.inv(relative_pose))
        self.trajectory.add(new_pose)
