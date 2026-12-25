import json
import os
import shutil
import tempfile
import unittest
import weakref

import cv2
import numpy as np
import torch

from src.data_processing import GunData
from src.model_training import ModelTraining

BOX = [10, 10, 50, 50]


def write_sample(root, name, boxes, value):
    """Simpan gambar 100x80 (lebar x tinggi) polos beserta labelnya."""
    os.makedirs(os.path.join(root, "Images"), exist_ok=True)
    os.makedirs(os.path.join(root, "Labels"), exist_ok=True)
    image = np.full((80, 100, 3), value, dtype=np.uint8)
    cv2.imwrite(os.path.join(root, "Images", f"{name}.jpeg"), image)
    with open(os.path.join(root, "Labels", f"{name}.txt"), "w") as f:
        f.write("\n".join([str(len(boxes))] + [" ".join(map(str, b)) for b in boxes]))


class FakeDetector(torch.nn.Module):
    """Detektor kecil dengan antarmuka torchvision yang hanya akurat sampai step ke-`good_until`."""

    def __init__(self, good_until):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.register_buffer("steps", torch.zeros(1))
        self.good_until = good_until

    def forward(self, images, targets=None):
        if self.training:
            self.steps += 1
            return {"loss": (self.weight ** 2).sum()}
        box = BOX if self.steps.item() <= self.good_until else [60, 60, 70, 70]
        return [{"boxes": torch.tensor([box], dtype=torch.float32),
                 "labels": torch.tensor([1]),
                 "scores": torch.tensor([0.9])} for _ in images]


def fake_model_class(good_until):
    class Wrapper:
        def __init__(self, num_classes, device):
            self.model = FakeDetector(good_until)
    return Wrapper


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        previous = os.getcwd()
        self.tmp = tempfile.mkdtemp()
        os.chdir(self.tmp)
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.addCleanup(os.chdir, previous)

    def make_training(self, **kwargs):
        options = dict(model_class=fake_model_class(good_until=10**6), num_classes=2,
                       learning_rate=0.1, epochs=1, dataset_path="raw", device="cpu")
        options.update(kwargs)
        training = ModelTraining(**options)
        self.addCleanup(training.writer.close)
        return training


class GunDataTest(TempDirTestCase):
    def test_image_without_boxes_has_box_shape_0x4(self):
        write_sample("raw", "1", [], 10)
        _, target = GunData("raw")[0]
        self.assertEqual(tuple(target["boxes"].shape), (0, 4))

    def test_box_outside_image_is_clipped(self):
        write_sample("raw", "1", [[90, 70, 102, 85]], 10)
        _, target = GunData("raw")[0]
        self.assertEqual(target["boxes"].tolist(), [[90, 70, 100, 80]])
        self.assertEqual(target["area"].tolist(), [100])


class SplitTest(TempDirTestCase):
    def split_names(self, **kwargs):
        loaders = self.make_training(**kwargs).split_dataset()
        return [sorted(l.dataset.dataset.img_name[i] for i in l.dataset.indices) for l in loaders]

    def test_split_uses_every_image_once(self):
        for i in range(20):
            write_sample("raw", str(i), [BOX], i * 10)
        train, val = self.split_names()
        self.assertEqual((len(train), len(val)), (16, 4))
        self.assertEqual(len(set(train) | set(val)), 20)

    def test_split_is_controlled_by_seed(self):
        for i in range(20):
            write_sample("raw", str(i), [BOX], i * 10)
        self.assertEqual(self.split_names(seed=1), self.split_names(seed=1))
        self.assertNotEqual(self.split_names(seed=1), self.split_names(seed=2))

    def test_identical_images_never_cross_the_split(self):
        for i in range(20):
            write_sample("raw", str(i), [BOX], (i // 2) * 20)
        for seed in range(5):
            train, val = self.split_names(seed=seed)
            groups = [{int(n.split(".")[0]) // 2 for n in names} for names in (train, val)]
            self.assertTrue(val)
            self.assertEqual(groups[0] & groups[1], set())


class NegativeImagesTest(TempDirTestCase):
    def setUp(self):
        super().setUp()
        for i in range(10):
            write_sample("raw", str(i), [BOX], i * 20)
        os.makedirs("negatives")
        for i in range(4):
            cv2.imwrite(f"negatives/{i}.jpg", np.full((80, 100, 3), i * 30, np.uint8))

    def test_negatives_only_go_to_train(self):
        train, val = self.make_training(negative_path="negatives").split_dataset()
        self.assertEqual((len(train.dataset), len(val.dataset)), (8 + 4, 2))
        self.assertTrue(all(len(target["boxes"]) for _, target in val.dataset))

    def test_negative_has_no_objects(self):
        train, _ = self.make_training(negative_path="negatives").split_dataset()
        image, target = train.dataset[-1]
        self.assertEqual(tuple(image.shape), (3, 80, 100))
        self.assertEqual(tuple(target["boxes"].shape), (0, 4))
        self.assertEqual(target["labels"].dtype, torch.int64)

    def test_missing_folder_trains_without_negatives(self):
        train, _ = self.make_training(negative_path="does-not-exist").split_dataset()
        self.assertEqual(len(train.dataset), 8)


class TrainTest(TempDirTestCase):
    def setUp(self):
        super().setUp()
        for i in range(10):
            write_sample("raw", str(i), [BOX], i * 20)
        # 8 gambar train / batch 3 = 3 step per epoch; epoch 2 dan 3 memburuk
        self.training = self.make_training(model_class=fake_model_class(good_until=3), epochs=3)
        self.training.train()

    def test_keeps_weights_of_best_epoch(self):
        saved = torch.load("artifacts/models/fasterrcnn.pth", weights_only=True)
        self.assertEqual(saved["steps"].item(), 3)

    def test_writes_metrics_of_best_epoch(self):
        with open("artifacts/metrics.json") as f:
            metrics = json.load(f)
        self.assertEqual(metrics["best_epoch"], 1)
        self.assertAlmostEqual(metrics["map_50"], 1.0, places=4)
        self.assertAlmostEqual(metrics["map"], 1.0, places=4)


class ReleaseTest(TempDirTestCase):
    def test_release_drops_model_and_optimizer(self):
        training = ModelTraining(fake_model_class(1), 2, 1e-4, 1, "data", "cpu")
        model, optimizer = weakref.ref(training.model), weakref.ref(training.optimizer)
        training.release()
        self.assertIsNone(model())
        self.assertIsNone(optimizer())


if __name__ == "__main__":
    unittest.main()
