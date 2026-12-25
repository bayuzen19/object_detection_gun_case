import os
import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.ops import FrozenBatchNorm2d

from src.export_onnx import HalfPrecision, export_model
from src.inference import resized_shape


class ResizedShapeTest(unittest.TestCase):
    def test_matches_torchvision(self):
        transform = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=2).transform
        for height, width in [(183, 275), (275, 183), (187, 270), (146, 345), (720, 1280), (225, 225)]:
            expected = transform([torch.zeros(3, height, width)])[0].image_sizes[0]
            self.assertEqual(resized_shape(height, width), tuple(expected))


class HalfPrecisionTest(unittest.TestCase):
    def test_tiny_batch_norm_variance_survives(self):
        # bobot COCO punya varians sampai 4e-16, menjadi 0 di 16 bit
        norm = FrozenBatchNorm2d(2, eps=0.0)
        norm.running_var.copy_(torch.tensor([4e-16, 0.5]))
        norm.weight.copy_(torch.tensor([1e-8, 2.0]))
        norm.running_mean.copy_(torch.tensor([0.0, 0.3]))
        x = torch.rand(1, 2, 4, 4)
        expected = norm(x)
        torch.testing.assert_close(HalfPrecision(torch.nn.Sequential(norm))(x), expected, atol=5e-3, rtol=5e-3)


class ExportTest(unittest.TestCase):
    def test_onnx_gives_same_result_as_pytorch(self):
        torch.manual_seed(0)
        model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=2,
                                        box_detections_per_img=20).eval()
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "model.onnx")
        export_model(model, path, half=False)
        session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])

        # ukuran berbeda dari contoh saat ekspor, termasuk 183x275 yang dulu salah dibulatkan
        for height, width in [(183, 275), (240, 320)]:
            image = np.random.default_rng(0).integers(0, 255, (height, width, 3), np.uint8)
            rgb = torch.from_numpy(image[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255
            with torch.no_grad():
                expected = model([rgb])[0]
            size = np.array(resized_shape(height, width), np.int64)
            boxes, scores = session.run(["boxes", "scores"], {"image": image, "size": size})
            self.assertGreater(len(scores), 0)
            np.testing.assert_allclose(scores, expected["scores"].numpy(), atol=1e-3)
            np.testing.assert_allclose(boxes, expected["boxes"].numpy(), atol=0.1)

    def test_half_precision_keeps_inputs_and_original_model(self):
        model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=2).eval()
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "model.onnx")
        export_model(model, path)

        weights = [w for w in onnx.load(path).graph.initializer if len(w.dims) == 4]
        self.assertTrue(weights)
        self.assertEqual({w.data_type for w in weights}, {onnx.TensorProto.FLOAT16})
        self.assertEqual({p.dtype for p in model.parameters()}, {torch.float32})

        session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
        boxes, scores = session.run(["boxes", "scores"], {"image": np.zeros((120, 160, 3), np.uint8),
                                                          "size": np.array([192, 256], np.int64)})
        self.assertEqual((boxes.dtype, scores.dtype), (np.float32, np.float32))


if __name__ == "__main__":
    unittest.main()
