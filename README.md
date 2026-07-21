# mono-vo

A minimal monocular Visual Odometry pipeline — the starter project from the
"Suggested Path" section of the study list. Track features frame-to-frame,
estimate camera motion between frames, accumulate it into a trajectory, plot
it.

This scaffolding **runs end-to-end out of the box** (using OpenCV's built-in
essential-matrix estimation) so you get a working trajectory plot on day one.
The `TODO` comments in `mono_vo/pose.py` and `mono_vo/tracker.py` are the
actual learning content — deliberately left as an upgrade path rather than
pre-solved, tied to specific rows in the study doc.

## Setup

```
cd mono-vo
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Run it (see `data/README.md` for getting frames)

```
python main.py --source 0 --calib config/camera_webcam.yaml         # webcam, fastest
python main.py --source data/kitti_00/image_0 --calib config/camera_kitti.yaml   # KITTI
```

This writes `output/trajectory.png` and `output/trajectory.csv`.

## Sanity check the scaffolding itself

No camera or dataset needed for this one — just checks the pose math:

```
python -m pytest
```

## How the pieces map to the study doc

| File | Study doc section |
| --- | --- |
| `mono_vo/camera.py` | Pinhole Camera Model → Camera Calibration / Intrinsic |
| `mono_vo/tracker.py` | Feature Based Approaches → Object Tracking |
| `mono_vo/pose.py` | Math & Geometry → Non-linear Least Squares, ICP, Lie Groups |
| `mono_vo/trajectory.py` / `pipeline.py` | glue code, not a study-doc topic itself |

## Roadmap — how to proceed

Run it first (webcam is fine), see a trajectory plot, *then* work through
these in order. Each one replaces something currently outsourced to OpenCV
with something you understand, and each is a self-contained afternoon, not a
multi-week detour.

1. **Milestone 0 — baseline (done by this scaffolding).** Run on the webcam,
   confirm you get *a* trajectory, however wrong. This is just "does the
   plumbing work."

2. **Milestone 1 — real camera calibration.** Calibrate your own camera
   (`cv2.calibrateCamera` on a checkerboard) and replace
   `config/camera_webcam.yaml` with real numbers. You should see the
   trajectory get visibly less noisy. *(Math & Geometry: Camera Calibration)*

3. **Milestone 2 — open the essential-matrix black box.** `pose.py` currently
   calls `cv2.findEssentialMat` + `cv2.recoverPose`. Implement the linear
   8-point algorithm yourself (a least-squares solve for E), then decompose E
   into the 4 candidate (R, t) pairs and pick the physically valid one via a
   cheirality check. Compare your output against OpenCV's on a few frame
   pairs. *(Math & Geometry: Non-linear Least Squares, Direct Linear
   Transform)*

4. **Milestone 3 — think in SE(3), not raw matrices.** Re-implement
   `pose.compose` using an exponential/log map formulation (Rodrigues'
   formula for SO(3), or the `manif`/`Sophus` bindings) instead of raw
   4x4 matrix multiplication. This doesn't change the output yet, but it's
   the representation the next two milestones actually need. *(Math &
   Geometry: Lie Groups / Lie Algebra)*

5. **Milestone 4 — fix scale drift with filtering.** Monocular VO only
   recovers translation direction, not magnitude (see the NOTE in
   `trajectory.py`). Add a Kalman or Extended Kalman filter that fuses
   successive relative poses with a motion model (or synthetic IMU data if
   you want to simulate one) to damp drift. *(Probabilistic Algorithms →
   Filtering: Kalman Filter, EKF)*

6. **Milestone 5 — go stereo for true scale.** Extend `dataset.py` to load
   stereo pairs and `pose.py` to triangulate real metric depth instead of
   guessing scale. This is the natural point to follow the `slambook2` ch.13
   stereo VO resource already in the doc. *(Probabilistic Algorithms → SLAM:
   Stereo Visual Odometry)*

7. **Stretch goal — Gaussian Splatting SLAM.** Once stereo VO gives you real
   camera poses, you have the core input a Gaussian-Splatting SLAM system
   needs (posed images). This is where the "SLAM" section's Gaussian
   Splatting SLAM entry picks up — a different, much larger project, not a
   next step to rush into.

Don't feel obligated to do these in a single sitting each — the point of
breaking it up this way is that Milestone 0 already "works," so nothing here
is blocking a working demo. Each milestone is optional polish on top of a
thing that already runs.
