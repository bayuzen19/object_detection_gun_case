import os
import shutil
from glob import glob

import cv2

from config.negative_frames_config import NEGATIVE_DIR, RANGES, STEP, VIDEO_DIR
from src.logger import get_logger

logger = get_logger(__name__)


def extract_frames(video_dir, output_dir, ranges, step):
    """Save video frames without a gun, they teach the model what is not a gun"""
    shutil.rmtree(output_dir, ignore_errors=True)
    os.makedirs(output_dir)

    videos = sorted(glob(os.path.join(video_dir, "*.mp4")))
    if not videos:
        logger.warning(f"No video in {video_dir}, training will run without negative images")
        return 0

    #the ranges in the config belong to this video
    capture = cv2.VideoCapture(videos[0])
    count   = 0
    for start, end in ranges:
        for second in range(start, end + 1, step):
            capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
            ok, frame = capture.read()
            if ok:
                cv2.imwrite(os.path.join(output_dir, f"{second:05d}.jpg"), frame)
                count += 1
    capture.release()

    logger.info(f"Saved {count} negative images to {output_dir}")
    return count


if __name__ == "__main__":
    extract_frames(VIDEO_DIR, NEGATIVE_DIR, RANGES, STEP)
