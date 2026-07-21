# Getting data

Two ways to run the pipeline. Start with the webcam — zero setup, worse
results — then move to KITTI once the plumbing works.

## Option A: webcam (fastest way to see it run)

```
python main.py --source 0 --calib config/camera_webcam.yaml
```

Move the camera mostly sideways or forward through a textured scene (a desk
with clutter works better than a blank wall — the tracker needs corners to
lock onto). Expect a rough, drifting trajectory: `config/camera_webcam.yaml`
is an uncalibrated placeholder, see its comments.

## Option B: KITTI odometry (real benchmark data, known-good calibration)

1. Go to the KITTI Vision Benchmark Suite odometry page:
   http://www.cvlibs.net/datasets/kitti/eval_odometry.php
2. Download the "odometry data set (grayscale, 22 GB)" — or, to avoid a 22GB
   download, look for a mirrored subset of just sequence 00 (searching
   "KITTI odometry sequence 00 download" turns up several); sequence 00 has
   ~4500 frames and known ground truth, useful for sanity-checking your
   trajectory shape against the real one.
3. Extract so you end up with:
   `data/kitti_00/image_0/000000.png, 000001.png, ...`
4. Verify `config/camera_kitti.yaml` against the `calib.txt` included in the
   download (P0 row, first and third values are fx/cx, the P0[5] value is
   fy, P0[6] is cy) — the values already in that file are the commonly-quoted
   ones but confirm them against your actual download.
5. Run:
   ```
   python main.py --source data/kitti_00/image_0 --calib config/camera_kitti.yaml
   ```
