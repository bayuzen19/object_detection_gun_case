import gc
import hashlib
import json
import os
import random
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torch import optim
from config.training_config import TrainingConfig
from src.model_architecture import FasterRCNNModel
from src.logger import get_logger
from src.custom_exception import CustomException
from src.data_processing import Augmented, GunData, NegativeImages
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.detection import MeanAveragePrecision
import time


logger = get_logger(__name__)

model_save_path = "artifacts/models/"
metrics_path    = "artifacts/metrics.json"


def set_seed(seed):
    """Seed every random generator so the runs can be compared"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ModelTraining:
    def __init__(self, model_class, num_classes, config, dataset_path, device, negative_path=None):
        self.model_class    = model_class
        self.num_classes    = num_classes
        self.config         = config
        self.dataset_path   = dataset_path
        self.device         = device
        self.negative_path  = negative_path

        #must run before the model is created, the new head has random weights
        set_seed(self.config.seed)

        os.makedirs(model_save_path, exist_ok=True)

        #initialize tensordboard
        timestamp           = time.strftime("%Y%m%d-%H%M%S")
        self.log_dir        = f"tensorboard_logs/{timestamp}"
        os.makedirs(self.log_dir,exist_ok=True)

        self.writer         = SummaryWriter(log_dir = self.log_dir)

        try:
            self.model      = self.model_class(self.num_classes, self.device).model
            self.model.to(self.device)
            logger.info("Model Moved to device")

            #under the same settings SGD scored a higher mAP than Adam (0.384 vs 0.338) with fewer wrong boxes
            self.optimizer  = optim.SGD([p for p in self.model.parameters() if p.requires_grad],
                                        lr=self.config.learning_rate,
                                        momentum=self.config.momentum,
                                        weight_decay=self.config.weight_decay)
            logger.info("Optimizer has been initialized...")

        except Exception as e:
            logger.error(f"Failed to initialized model training {e}")
            raise CustomException("Failed to initialized model training ", e)

    def create_scheduler(self, steps_per_epoch):
        """Raise the learning rate during the first epoch, lower it for the last ones"""
        drop_step = int(self.config.epochs * self.config.lr_drop) * steps_per_epoch

        def factor(step):
            warm_up = min(1, (step + 1) / steps_per_epoch)
            return warm_up * (self.config.lr_gamma if step >= drop_step else 1)

        return optim.lr_scheduler.LambdaLR(self.optimizer, factor)

    def collate_fn(self, batch):
        return tuple(zip(*batch))

    def split_indices(self, dataset, val_ratio=0.2):
        """Split the image index into train and val.

        The dataset contains identical images under different names. Those copies
        are kept on the same side, otherwise the val score would be too good.
        """
        groups = {}
        for idx, name in enumerate(dataset.img_name):
            with open(os.path.join(dataset.image_path, name), "rb") as f:
                groups.setdefault(hashlib.md5(f.read()).hexdigest(), []).append(idx)

        groups = list(groups.values())
        random.Random(self.config.seed).shuffle(groups)

        val_size = len(dataset) - int((1 - val_ratio) * len(dataset))
        train_indices, val_indices = [], []
        for group in groups:
            if len(val_indices) < val_size:
                val_indices.extend(group)
            else:
                train_indices.extend(group)

        return train_indices, val_indices

    def split_dataset(self):
        try:
            dataset = GunData(self.dataset_path, self.device)

            train_indices, val_indices = self.split_indices(dataset)
            train_dataset = Subset(dataset, train_indices)
            val_dataset   = Subset(dataset, val_indices)

            #negatives only go to train, so the val score stays comparable between runs
            if self.negative_path:
                negatives = NegativeImages(self.negative_path, self.device)
                logger.info(f"Negative images added to train : {len(negatives)}")
                if len(negatives):
                    train_dataset = ConcatDataset([train_dataset, negatives])

            if self.config.augment:
                train_dataset = Augmented(train_dataset, self.config.seed)

            train_loader = DataLoader(train_dataset, 
                          batch_size=self.config.batch_size,
                          shuffle=True,
                          num_workers=0,
                          collate_fn=self.collate_fn)

            val_loader = DataLoader(val_dataset, 
                                    batch_size=self.config.batch_size,
                                    shuffle=False,
                                    num_workers=0,
                                    collate_fn=self.collate_fn)

            logger.info(f"Data split successfully, train : {len(train_dataset)} | val : {len(val_dataset)}")
            return  train_loader, val_loader

        except Exception as e:
            logger.error(f"Failed to split dataset {e}")
            raise CustomException("Failed to split dataset ", e)

    @torch.no_grad()
    def evaluate(self, val_loader):
        """Compute the mAP on the val data"""
        self.model.eval()
        metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")

        for images, targets in val_loader:
            metric.update(self.model(images), targets)

        result = metric.compute()
        return {key: result[key].item() for key in ("map", "map_50", "map_75", "mar_100")}

    def train(self):
        try:
            train_loader, val_loader = self.split_dataset()
            model_path = os.path.join(model_save_path, "fasterrcnn.pth")
            scheduler  = self.create_scheduler(len(train_loader))
            best_map   = float("-inf")

            for epoch in range(1, self.config.epochs + 1):
                logger.info(f"Starting epoch {epoch}")
                self.model.train()
                epoch_loss = 0

                for i, (images, targets) in enumerate(train_loader):
                    self.optimizer.zero_grad()

                    #16 bit numbers in the forward pass, faster and lighter on the GPU
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                        losses = self.model(images, targets)
                        total_loss = sum(losses.values())

                    if not torch.isfinite(total_loss):
                        raise ValueError(f"Loss is not finite : {losses}")

                    total_loss.backward()
                    self.optimizer.step()
                    scheduler.step()

                    epoch_loss += total_loss.item()
                    self.writer.add_scalar("Loss/train", total_loss.item(), (epoch - 1) * len(train_loader) + i)

                train_loss = epoch_loss / len(train_loader)
                metrics    = self.evaluate(val_loader)

                self.writer.add_scalar("Loss/train_epoch", train_loss, epoch)
                for key, value in metrics.items():
                    self.writer.add_scalar(f"Val/{key}", value, epoch)
                self.writer.flush()

                logger.info(f"Epoch {epoch} | train loss : {train_loss:.4f} | "
                            f"val mAP : {metrics['map']:.4f} | val mAP50 : {metrics['map_50']:.4f}")

                #only keep the weights from the best epoch
                if metrics["map"] > best_map:
                    best_map = metrics["map"]
                    torch.save(self.model.state_dict(), model_path)
                    with open(metrics_path, "w") as f:
                        json.dump({"best_epoch": epoch, "train_loss": train_loss, **metrics}, f, indent=2)
                    logger.info(f"New best model saved from epoch {epoch}")

        except Exception as e:
            logger.error(f"Failed to train model {e}")
            raise CustomException("Failed to train model ", e)
        finally:
            self.writer.close()

    def release(self):
        """Give the GPU memory back, needed when the process keeps running (notebook)"""
        self.model     = None
        self.optimizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    training = ModelTraining(model_class=FasterRCNNModel, 
                             num_classes=2,
                             config=TrainingConfig(),
                             dataset_path="artifacts/raw/",
                             device=device,
                             negative_path="artifacts/negatives/"
                             )
    try:
        training.train()
    finally:
        training.release()
