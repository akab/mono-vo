"""Accumulate and visualize the estimated camera trajectory."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


class Trajectory:
    def __init__(self):
        self.poses: list[np.ndarray] = [np.eye(4)]

    @property
    def current(self) -> np.ndarray:
        return self.poses[-1]

    def add(self, global_pose: np.ndarray) -> None:
        self.poses.append(global_pose)

    def positions(self) -> np.ndarray:
        """Camera centers as an (N, 3) array, in the world frame."""
        return np.array([T[:3, 3] for T in self.poses])

    def save_csv(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["x", "y", "z"])
            writer.writerows(self.positions())

    def plot(self, save_path: str | None = None, show: bool = True) -> None:
        import matplotlib.pyplot as plt

        xs, _ys, zs = self.positions().T  # KITTI convention: motion mostly in x/z
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot(xs, zs, marker=".", markersize=2, linewidth=1)
        ax.scatter([xs[0]], [zs[0]], c="green", label="start", zorder=3)
        ax.scatter([xs[-1]], [zs[-1]], c="red", label="end", zorder=3)
        ax.set_xlabel("x")
        ax.set_ylabel("z")
        ax.set_title("Estimated camera trajectory (top-down, unscaled)")
        ax.axis("equal")
        ax.legend()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150)
        if show:
            plt.show()


# NOTE on scale: monocular VO only recovers translation direction, not
# magnitude (each relative `t` from pose.py is unit norm), so this trajectory
# is correct in SHAPE but arbitrary in SCALE, and will drift more the longer
# it runs -- there's no correction step yet. Both of those are exactly what
# Milestone 4 (Kalman/EKF fusion) and Milestone 5 (stereo, which recovers
# true metric scale) are for. Don't try to "fix" scale drift inside this
# module -- that's the next milestone, not a bug in this one.
