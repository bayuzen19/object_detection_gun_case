import os
import albumentations as A
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from src.logger import get_logger
from src.custom_exception import CustomException
from pathlib import Path

logger = get_logger(__name__)



class GunData(Dataset):
    
    def __init__(self, root:str,device:str="cpu"):
        self.image_path = os.path.join(root, "Images")
        self.label_path = os.path.join(root, "Labels")
        self.device = device

        self.img_name = sorted(os.listdir(self.image_path))
        self.label_name = sorted(os.listdir(self.label_path))
        logger.info("Data Processing Initialized...")

    def __getitem__(self,idx):
        """Fetch the image based on index number"""
        try:
            logger.debug(f"Loading data for index {idx}")

            #loading images
            image_path = os.path.join(self.image_path, str(self.img_name[idx]))
            logger.debug(f"Image path : {image_path}")

            image = cv2.imread(image_path)
            img_rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB).astype(np.float32)
    
            img_res = img_rgb/255.
            img_res = torch.as_tensor(img_res).permute(2,0,1)

            #loading labels
            logger.debug(f"Loading labels for index {idx}")
            label_name = self.img_name[idx].rsplit('.',1)[0] + '.txt'
            label_path = os.path.join(self.label_path, str(label_name))

            if not os.path.exists(label_path):
                raise FileNotFoundError(f"Label file not found : {label_path}")

            target = {
                        "boxes": torch.zeros((0, 4), dtype=torch.float32),
                        "area": torch.tensor([]),
                        "image_id": torch.tensor([idx]),
                        "labels": torch.tensor([], dtype=torch.int64),
                     }
                        
            with open(label_path,"r") as label_file:
                l_count = int(label_file.readline())
                box     = [list(map(int, label_file.readline().split())) for _ in range(l_count)]
    
            #clip boxes that go beyond the image border
            height, width = image.shape[:2]
            box = [[max(b[0], 0), max(b[1], 0), min(b[2], width), min(b[3], height)] for b in box]

            if box:
                area    = [(b[2] - b[0]) * (b[3] - b[1]) for b in box]
                labels  = [1] * len(box)

                target["boxes"]     = torch.tensor(box,dtype=torch.float32)
                target["area"]      = torch.tensor(area,dtype=torch.float32)
                target["labels"]    = torch.tensor(labels,dtype=torch.int64)
    
            img_res = img_res.to(self.device)

            for key in target:
                if isinstance(target[key], torch.Tensor):
                    target[key] = target[key].to(self.device)
    
            return img_res, target
        
        except Exception as e:
            logger.error(f"Error while loading data {e}")
            raise CustomException(f"Faile to load data ", e)
            
    def __len__(self):
        """check n images"""
        return len(self.img_name)

class NegativeImages(Dataset):
    """Images without any gun, the target is always empty"""

    def __init__(self, root:str, device:str="cpu"):
        self.device = device
        self.paths  = sorted(str(path) for path in Path(root).glob("*.jpg"))

    def __getitem__(self, idx):
        image = cv2.cvtColor(cv2.imread(self.paths[idx]), cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(image).permute(2,0,1).float() / 255.

        target = {
                    "boxes": torch.zeros((0, 4), dtype=torch.float32),
                    "area": torch.zeros(0, dtype=torch.float32),
                    "image_id": torch.tensor([-1 - idx]),
                    "labels": torch.zeros(0, dtype=torch.int64),
                 }
        return image.to(self.device), {key: value.to(self.device) for key, value in target.items()}

    def __len__(self):
        return len(self.paths)

class Augmented(Dataset):
    """Shows every image a little different each time, the boxes move along"""

    def __init__(self, dataset:Dataset, seed:int):
        self.dataset   = dataset
        self.transform = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.Affine(scale=(0.7, 1.1), p=0.4),
                A.RandomBrightnessContrast(p=0.3),
            ],
            #a box that is mostly outside the image is dropped
            bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"], min_visibility=0.4),
            seed=seed,
        )

    def __getitem__(self, idx):
        image, target = self.dataset[idx]
        result = self.transform(image=image.permute(1,2,0).cpu().numpy(),
                                bboxes=target["boxes"].cpu().numpy(),
                                labels=target["labels"].cpu().numpy())

        boxes = torch.as_tensor(np.array(result["bboxes"]), dtype=torch.float32).reshape(-1, 4)
        size  = boxes[:, 2:] - boxes[:, :2]
        new_target = {
                        **target,
                        "boxes": boxes,
                        "area": size[:, 0] * size[:, 1],
                        "labels": torch.ones(len(boxes), dtype=torch.int64),
                     }
        image = torch.from_numpy(np.ascontiguousarray(result["image"])).permute(2,0,1).to(image.device)
        return image, {key: value.to(image.device) for key, value in new_target.items()}

    def __len__(self):
        return len(self.dataset)

#this use for testing purpose
# if __name__ == "__main__":
#     root    = Path(__file__).resolve().parent.parent / "artifacts" / "raw"
#     device  = "cuda" if torch.cuda.is_available() else "cpu"

#     dataset = GunData(root=str(root), device=device)
#     image, target = dataset[0]

#     print("Images shape : ", image.shape)
#     print("Label : ", target.keys())
#     print("Bounding boxes : ", target["boxes"])