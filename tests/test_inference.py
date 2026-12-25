import os
import tempfile
import unittest
import weakref

import cv2
import numpy as np

from src.inference import GunDetector, annotate_video, draw_detections


class FakeSession:
    """Selalu mengembalikan satu box yakin dan satu box ragu, sambil mencatat inputnya."""

    def __init__(self):
        self.inputs = []

    def run(self, outputs, inputs):
        self.inputs.append(inputs)
        return [np.array([[5, 6, 30, 40], [1, 1, 9, 9]], np.float32), np.array([0.9, 0.3], np.float32)]


class GunDetectorTest(unittest.TestCase):
    def setUp(self):
        self.session = FakeSession()
        self.detector = GunDetector(self.session)

    def test_only_returns_detections_above_threshold(self):
        detections = self.detector.detect(np.zeros((50, 60, 3), np.uint8), threshold=0.5)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["box"], [5.0, 6.0, 30.0, 40.0])
        self.assertAlmostEqual(detections[0]["score"], 0.9, places=5)

    def test_missing_model_has_clear_error(self):
        with self.assertRaisesRegex(FileNotFoundError, "dvc repro"):
            GunDetector.from_file("does-not-exist.onnx")

    def test_close_releases_the_session(self):
        released = weakref.ref(self.session)
        del self.session
        self.detector.close()
        self.assertIsNone(released())

    def test_draw_does_not_modify_original_image(self):
        image = np.zeros((50, 60, 3), np.uint8)
        result = draw_detections(image, self.detector.detect(image))
        self.assertEqual(image.max(), 0)
        self.assertGreater(result.max(), 0)


class AnnotateVideoTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.source = os.path.join(tmp.name, "in.mp4")
        self.output = os.path.join(tmp.name, "out.mp4")
        writer = cv2.VideoWriter(self.source, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
        for _ in range(30):
            writer.write(np.zeros((48, 64, 3), np.uint8))
        writer.release()
        self.session = FakeSession()
        self.detector = GunDetector(self.session)

    def test_processes_selected_range_with_stride(self):
        summary = annotate_video(self.detector, self.source, self.output, start=1, duration=1, stride=5)
        self.assertEqual(summary["frames"], 10)
        self.assertEqual(len(self.session.inputs), 2)
        self.assertEqual(summary["detected_at"], [1.0, 1.5])
        cap = cv2.VideoCapture(self.output)
        self.addCleanup(cap.release)
        frames = []
        while (item := cap.read())[0]:
            frames.append(item[1])
        self.assertEqual(len(frames), 10)
        # box tetap digambar di frame yang dilewati deteksi
        self.assertTrue(all(f.max() > 50 for f in frames))

    def test_start_after_end_of_video_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "video"):
            annotate_video(self.detector, self.source, self.output, start=99, duration=1)


if __name__ == "__main__":
    unittest.main()
