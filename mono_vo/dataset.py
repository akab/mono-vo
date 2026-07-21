"""Frame sources: an on-disk image sequence (e.g. KITTI) or a live webcam."""

from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np


class ImageSequenceSource:
    """Iterates grayscale frames from a folder of sorted image files."""

    def __init__(self, folder: str, extension: str = "png"):
        self.paths = sorted(Path(folder).glob(f"*.{extension}"))
        if not self.paths:
            raise FileNotFoundError(
                f"No .{extension} images found in {folder}. "
                "See data/README.md for how to get a sequence."
            )

    def __len__(self) -> int:
        return len(self.paths)

    def __iter__(self) -> Iterator[np.ndarray]:
        for p in self.paths:
            frame = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if frame is not None:
                yield frame


class WebcamSource:
    """Iterates grayscale frames from a live webcam. Ctrl+C or 'q' to stop."""

    def __init__(self, device_id: int = 0):
        self.cap = cv2.VideoCapture(device_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open webcam device {device_id}")

    def __iter__(self) -> Iterator[np.ndarray]:
        window = "mono-vo webcam (press q to stop, or Ctrl+C in the terminal)"
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                yield gray
                # cv2.waitKey only receives keypresses if an OpenCV window has
                # focus, hence the imshow -- without it 'q' is silently ignored.
                cv2.imshow(window, gray)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            self.cap.release()
            try:
                cv2.destroyWindow(window)
            except cv2.error:
                pass  # window was never created, e.g. cap.read() failed immediately


def make_source(source_arg: str) -> Optional[Iterator[np.ndarray]]:
    """`source_arg` is either an integer webcam device id or a folder path."""
    if source_arg.isdigit():
        return WebcamSource(int(source_arg))
    return ImageSequenceSource(source_arg)
