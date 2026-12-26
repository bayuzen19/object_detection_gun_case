import os
import shutil
import tempfile
import unittest

from src.custom_exception import CustomException
from src.data_ingestion import DataIngestion


class DataIngestionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.source = os.path.join(tmp.name, "download")
        self.ingestion = DataIngestion("owner/name", os.path.join(tmp.name, "artifacts"))
        for folder, name in [("Images", "1.jpeg"), ("Labels", "1.txt")]:
            os.makedirs(os.path.join(self.source, folder))
            with open(os.path.join(self.source, folder, name), "w") as f:
                f.write("isi")

    def copied_files(self, path):
        raw_dir = self.ingestion.create_raw_dir()
        self.ingestion.extract_images_and_labels(path, raw_dir)
        return sorted(os.path.join(os.path.basename(folder), name) for folder, _, names in os.walk(raw_dir) for name in names)

    def test_copies_images_and_labels(self):
        self.assertEqual(self.copied_files(self.source), [os.path.join("Images", "1.jpeg"), os.path.join("Labels", "1.txt")])

    def test_zip_gives_the_same_files(self):
        archive = shutil.make_archive(self.source, "zip", self.source)
        shutil.rmtree(self.source)
        self.assertEqual(self.copied_files(archive), [os.path.join("Images", "1.jpeg"), os.path.join("Labels", "1.txt")])

    def test_missing_folder_stops_the_pipeline(self):
        shutil.rmtree(os.path.join(self.source, "Labels"))
        with self.assertRaisesRegex(CustomException, "Labels"):
            self.copied_files(self.source)


if __name__ == "__main__":
    unittest.main()
