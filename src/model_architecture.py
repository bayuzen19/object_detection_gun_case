from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from src.logger import get_logger
from src.custom_exception import CustomException

logger = get_logger(__name__)

class FasterRCNNModel:
    def __init__(self, num_classes, device):
        self.num_classes = num_classes
        self.device      = device
        self.model       = self.create_model().to(self.device)
        logger.info("Model Architecture Initialized...")

    def create_model(self):
        try:
            #weights trained on COCO, only the last layer is replaced
            model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, self.num_classes)

            return model
        except Exception as e:
            logger.error(f"Failed to create model {e}")
            raise CustomException("Failed to create model ", e)
