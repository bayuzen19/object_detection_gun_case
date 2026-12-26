import os
import shutil

import cv2

from config.negative_frames_config import NEGATIVE_DIR, RANGES, STEP, VIDEO_DIR
from src.logger import get_logger

logger = get_logger(__name__)


def extract_frames(video_dir, output_dir, ranges, step):
    """Save video frames without a gun, they teach the model what is not a gun.

    ranges : video name -> list of (start, end) in seconds. A video that is not
    listed is never used, nobody has checked that it has scenes without a gun.
    """
    shutil.rmtree(output_dir, ignore_errors=True)
    os.makedirs(output_dir)

    count = 0
    for number, (name, video_ranges) in enumerate(ranges.items()):
        path = os.path.join(video_dir, name)
        if not os.path.exists(path):
            logger.warning(f"{path} not found, training will run without its negative images")
            continue

        capture = cv2.VideoCapture(path)
        for start, end in video_ranges:
            for second in range(start, end + 1, step):
                capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
                ok, frame = capture.read()
                if ok:
                    cv2.imwrite(os.path.join(output_dir, f"{number}_{second:05d}.jpg"), frame)
                    count += 1
        capture.release()

    logger.info(f"Saved {count} negative images to {output_dir}")
    return count


if __name__ == "__main__":
    extract_frames(VIDEO_DIR, NEGATIVE_DIR, RANGES, STEP)
