"""Smoke tests for pose composition -- no camera or dataset needed to run these."""

import numpy as np

from mono_vo.pose import compose, to_se3


def test_to_se3_identity():
    T = to_se3(np.eye(3), np.zeros(3))
    assert np.allclose(T, np.eye(4))


def test_compose_translation():
    # Move 1 unit along x, twice -> should end up at x=2.
    step = to_se3(np.eye(3), np.array([1.0, 0.0, 0.0]))
    pose = compose(np.eye(4), step)
    pose = compose(pose, step)
    assert np.allclose(pose[:3, 3], [2.0, 0.0, 0.0])
