import os
import tempfile
import unittest

import cv2
import numpy as np
import torch

from src.inference import GunDetector, annotate_video, draw_detections


class FakeModel(torch.nn.Module):
    """Selalu mengembalikan satu box yakin dan satu box ragu, sambil mencatat inputnya."""

    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, images):
        self.inputs.append(images[0])
        return [{"boxes": torch.tensor([[5.0, 6.0, 30.0, 40.0], [1.0, 1.0, 9.0, 9.0]]),
                 "labels": torch.tensor([1, 1]),
                 "scores": torch.tensor([0.9, 0.3])}]


class GunDetectorTest(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.detector = GunDetector(self.model, "cpu")

    def test_only_returns_detections_above_threshold(self):
        detections = self.detector.detect(np.zeros((50, 60, 3), np.uint8), threshold=0.5)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["box"], [5.0, 6.0, 30.0, 40.0])
        self.assertAlmostEqual(detections[0]["score"], 0.9, places=5)

    def test_model_gets_rgb_scaled_like_training(self):
        bgr = np.zeros((50, 60, 3), np.uint8)
        bgr[:, :, 0] = 255  # biru
        self.detector.detect(bgr)
        self.assertEqual(tuple(self.model.inputs[0].shape), (3, 50, 60))
        self.assertEqual(self.model.inputs[0][:, 0, 0].tolist(), [0.0, 0.0, 1.0])

    def test_missing_checkpoint_has_clear_error(self):
        with self.assertRaisesRegex(FileNotFoundError, "dvc repro"):
            GunDetector.from_checkpoint("does-not-exist.pth", "cpu")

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
        self.model = FakeModel()
        self.detector = GunDetector(self.model, "cpu")

    def test_processes_selected_range_with_stride(self):
        summary = annotate_video(self.detector, self.source, self.output, start=1, duration=1, stride=5)
        self.assertEqual(summary["frames"], 10)
        self.assertEqual(len(self.model.inputs), 2)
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
