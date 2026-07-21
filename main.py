"""CLI entry point.

Examples:
    python main.py --source data/kitti_00/image_0 --calib config/camera_kitti.yaml
    python main.py --source 0 --calib config/camera_webcam.yaml   # live webcam
"""

import argparse

from mono_vo.camera import Camera
from mono_vo.dataset import make_source
from mono_vo.pipeline import VOPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal monocular visual odometry")
    parser.add_argument("--source", required=True, help="image folder, or webcam device id (e.g. 0)")
    parser.add_argument("--calib", required=True, help="path to a camera intrinsics yaml file")
    parser.add_argument("--save-plot", default="output/trajectory.png")
    parser.add_argument("--save-csv", default="output/trajectory.csv")
    parser.add_argument("--no-show", action="store_true", help="don't open a plot window")
    args = parser.parse_args()

    camera = Camera.from_yaml(args.calib)
    source = make_source(args.source)
    pipeline = VOPipeline(camera)

    try:
        for i, frame in enumerate(source):
            pipeline.process(frame)
            if i % 50 == 0:
                print(f"frame {i}, poses so far: {len(pipeline.trajectory.poses)}")
    except KeyboardInterrupt:
        print("\nInterrupted -- saving trajectory so far.")

    pipeline.trajectory.save_csv(args.save_csv)
    pipeline.trajectory.plot(save_path=args.save_plot, show=not args.no_show)
    print(f"Saved trajectory to {args.save_csv} and {args.save_plot}")


if __name__ == "__main__":
    main()
