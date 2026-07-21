"""Camera intrinsics.

Study list row this covers: Pinhole Camera Model -> Camera Calibration / Camera Intrinsic.
"""

from dataclasses import dataclass

import numpy as np
import yaml


@dataclass
class Camera:
    """Pinhole camera intrinsics."""

    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ]
        )

    @classmethod
    def from_yaml(cls, path: str) -> "Camera":
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(fx=data["fx"], fy=data["fy"], cx=data["cx"], cy=data["cy"])


# TODO (Milestone 1 - Camera Calibration, see study doc "Pinhole Camera Model"):
# The config/camera_kitti.yaml values are a known-good reference so the pipeline
# runs on day one. Replace them with intrinsics from YOUR OWN camera by running
# a checkerboard calibration with cv2.calibrateCamera and writing the resulting
# fx, fy, cx, cy into a new yaml file. That's what makes the rest of the
# pipeline actually yours instead of a copy of a KITTI demo.
