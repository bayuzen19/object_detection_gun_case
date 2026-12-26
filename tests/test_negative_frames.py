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

    def write_video(self, name, value):
        """10 seconds at 10 fps, every frame has the same gray value"""
        writer = cv2.VideoWriter(os.path.join(self.videos, name), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
        for _ in range(100):
            writer.write(np.full((48, 64, 3), value, np.uint8))
        writer.release()

    def saved_values(self):
        return [round(cv2.imread(os.path.join(self.output, name)).mean()) for name in sorted(os.listdir(self.output))]

    def test_saves_frames_from_ranges(self):
        self.write_video("a.mp4", 100)

        count = extract_frames(self.videos, self.output, {"a.mp4": [(1, 3), (6, 7)]}, step=1)

        self.assertEqual(count, 5)  # detik 1, 2, 3, 6, 7
        self.assertEqual(len(os.listdir(self.output)), 5)

    def test_video_without_ranges_is_never_used(self):
        self.write_video("a new video with guns.mp4", 200)
        self.write_video("b.mp4", 50)

        extract_frames(self.videos, self.output, {"b.mp4": [(1, 2)]}, step=1)

        self.assertEqual(len(self.saved_values()), 2)
        for value in self.saved_values():
            self.assertAlmostEqual(value, 50, delta=6)

    def test_same_second_of_two_videos_gives_two_images(self):
        self.write_video("a.mp4", 200)
        self.write_video("b.mp4", 50)

        extract_frames(self.videos, self.output, {"a.mp4": [(1, 1)], "b.mp4": [(1, 1)]}, step=1)

        self.assertEqual(len(self.saved_values()), 2)

    def test_no_video_leaves_empty_folder(self):
        self.assertEqual(extract_frames(self.videos, self.output, {"a.mp4": [(0, 1)]}, step=1), 0)
        self.assertEqual(os.listdir(self.output), [])


if __name__ == "__main__":
    unittest.main()
