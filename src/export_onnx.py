import copy
import warnings

import torch
from torch.nn.functional import interpolate
from torchvision.models.detection.image_list import ImageList
from torchvision.ops import FrozenBatchNorm2d

from src.custom_exception import CustomException
from src.logger import get_logger
from src.model_architecture import FasterRCNNModel

logger = get_logger(__name__)

CHECKPOINT_PATH = "artifacts/models/fasterrcnn.pth"
ONNX_PATH       = "artifacts/models/fasterrcnn.onnx"


class ScaleAndShift(torch.nn.Module):
    """Frozen batch norm with its factors calculated in 32 bit.

    Some variances in the COCO weights are around 1e-16, which is zero in 16 bit
    and turns the whole output into NaN.
    """

    def __init__(self, norm):
        super().__init__()
        scale = norm.weight * (norm.running_var + norm.eps).rsqrt()
        self.register_buffer("scale", scale.reshape(1, -1, 1, 1))
        self.register_buffer("shift", (norm.bias - norm.running_mean * scale).reshape(1, -1, 1, 1))

    def forward(self, x):
        return x * self.scale + self.shift


def replace_batch_norm(module):
    for name, child in module.named_children():
        if isinstance(child, FrozenBatchNorm2d):
            setattr(module, name, ScaleAndShift(child))
        else:
            replace_batch_norm(child)


class HalfPrecision(torch.nn.Module):
    """Run one part of the network in 16 bit, its input and output stay 32 bit"""

    def __init__(self, module):
        super().__init__()
        replace_batch_norm(module)
        self.module = module.half()

    def forward(self, x):
        x = [value.half() for value in x] if isinstance(x, (list, tuple)) else x.half()
        return self.to_float(self.module(x))

    def to_float(self, output):
        if isinstance(output, dict):
            return {key: value.float() for key, value in output.items()}
        if isinstance(output, (list, tuple)):
            return [self.to_float(value) for value in output]
        return output.float()


def use_half_precision(model):
    """Faster on the GPU. The box calculations stay 32 bit because they need the precision"""
    model.backbone                = HalfPrecision(model.backbone)
    model.rpn.head                = HalfPrecision(model.rpn.head)
    model.roi_heads.box_head      = HalfPrecision(model.roi_heads.box_head)
    model.roi_heads.box_predictor = HalfPrecision(model.roi_heads.box_predictor)


class OnnxDetector(torch.nn.Module):
    """Faster R-CNN with the preprocessing included, so it runs on the GPU too.

    The resized shape is an input. Computed inside the graph it is rounded in float32,
    which gives 799 instead of 800 pixels for some images and changes the detections.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image, size):
        #image : height x width x BGR, uint8
        rgb      = image.flip(-1).permute(2, 0, 1).float() / 255
        rgb      = self.model.transform.normalize(rgb)
        resized  = interpolate(rgb[None], size=(size[0], size[1]), mode="bilinear", align_corners=False)[0]
        batch    = self.model.transform.batch_images([resized])
        shapes   = [(size[0], size[1])]

        features     = self.model.backbone(batch)
        proposals, _ = self.model.rpn(ImageList(batch, shapes), features)
        result, _    = self.model.roi_heads(features, proposals, shapes)

        #back to the pixels of the original image
        height, width = image.shape[0] / size[0], image.shape[1] / size[1]
        boxes         = result[0]["boxes"] * torch.stack([width, height, width, height])
        return boxes, result[0]["scores"]


def export_model(model, path, half=True):
    model = copy.deepcopy(model).cpu().eval() #the original model is not changed
    if half:
        use_half_precision(model)

    example = (torch.zeros((120, 160, 3), dtype=torch.uint8), torch.tensor([192, 256])) #any size works later
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            OnnxDetector(model).eval(), example, path,
            input_names=["image", "size"], output_names=["boxes", "scores"],
            dynamic_axes={"image": {0: "height", 1: "width"}, "boxes": {0: "count"}, "scores": {0: "count"}},
            opset_version=17, dynamo=False)


if __name__ == "__main__":
    try:
        model = FasterRCNNModel(num_classes=2, device="cpu").model
        model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True))
        export_model(model, ONNX_PATH)
        logger.info(f"Exported {ONNX_PATH}")
    except Exception as e:
        logger.error(f"Failed to export model {e}")
        raise CustomException("Failed to export model", e)
