import unittest
import warnings
from unittest import mock

from src import model_architecture
from src.model_architecture import FasterRCNNModel

build_model = model_architecture.fasterrcnn_resnet50_fpn


class FasterRCNNModelTest(unittest.TestCase):
    def test_head_has_one_output_per_class_and_nothing_is_deprecated(self):
        #same layers with random weights, so the test does not download 160 MB
        without_download = mock.Mock(side_effect=lambda weights: build_model(weights=None, weights_backbone=None))
        with mock.patch.object(model_architecture, "fasterrcnn_resnet50_fpn", without_download):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                model = FasterRCNNModel(num_classes=2, device="cpu").model
        without_download.assert_called_once_with(weights="DEFAULT")
        head = model.roi_heads.box_predictor
        self.assertEqual(head.cls_score.out_features, 2)
        self.assertEqual(head.bbox_pred.out_features, 2 * 4)


if __name__ == "__main__":
    unittest.main()
