import os
import tempfile
import unittest

import cv2
import numpy as np

from src.negative_frames import extract_frames


class ExtractFramesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.videos = os.path.join(tmp.name, "videos")
        self.output = os.path.join(tmp.name, "negatives")
        os.makedirs(self.videos)

    def test_saves_frames_from_ranges(self):
        writer = cv2.VideoWriter(os.path.join(self.videos, "a.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
        for i in range(100):
            writer.write(np.full((48, 64, 3), i * 2, np.uint8))
        writer.release()

        count = extract_frames(self.videos, self.output, ranges=[(1, 3), (6, 7)], step=1)

        self.assertEqual(count, 5)  # detik 1, 2, 3, 6, 7
        first = cv2.imread(os.path.join(self.output, sorted(os.listdir(self.output))[0]))
        self.assertAlmostEqual(first.mean(), 20, delta=6)

    def test_no_video_leaves_empty_folder(self):
        self.assertEqual(extract_frames(self.videos, self.output, ranges=[(0, 1)], step=1), 0)
        self.assertEqual(os.listdir(self.output), [])


if __name__ == "__main__":
    unittest.main()
