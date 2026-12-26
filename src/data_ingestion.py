import os
import kagglehub
import shutil
from src.logger import get_logger
from src.custom_exception import CustomException
from config.data_ingestion_config import DATASET_NAME, TARGET_DIR
import zipfile


logger = get_logger(__name__)

class DataIngestion:

    def __init__(self, dataset_name:str, target_dir:str):
        self.dataset_name = dataset_name
        self.target_dir = target_dir

    def create_raw_dir(self):
        """This function to check if raw path directory already create or not
        if not then create
        """
    
        raw_dir = os.path.join(self.target_dir,"raw")
        if not os.path.exists(raw_dir):
            try:
                os.makedirs(raw_dir, exist_ok=True)
                logger.info(f"Created the {raw_dir}")
            except Exception as e:
                logger.error("Error while creating directory")
                raise CustomException("Failed to create raw dir",e)
        return raw_dir

    def extract_images_and_labels(self,path:str, raw_dir:str):
        try:
            if path.endswith(".zip"):
                logger.info("Extracting zip file")
                folder = path.removesuffix(".zip")
                with zipfile.ZipFile(path,'r') as zip_ref:
                    zip_ref.extractall(folder)
                path = folder

            for name in ("Images", "Labels"):
                source = os.path.join(path, name)
                if not os.path.exists(source):
                    raise FileNotFoundError(f"{name} folder not found in {path}")

                shutil.copytree(source, os.path.join(raw_dir, name), dirs_exist_ok=True)
                logger.info(f"{name} copied successfully")
        except Exception as e:
            logger.error("Error while extracting")
            raise CustomException("Error while extracting...",e)

    def download_dataset(self,raw_dir:str):
        try:
            path = kagglehub.dataset_download(self.dataset_name) #if error try kagglehub.dataset_download(self.dataset_name,force_download=True)
            logger.info(f"Download the data from kaggle {path}")

            self.extract_images_and_labels(path,raw_dir)
        except Exception as e:
            logger.error("Error while downloading data")
            raise CustomException("Error while downloading data...",e)


    def run(self):
        try:
            raw_dir = self.create_raw_dir()
            self.download_dataset(raw_dir)
        except Exception as e:
            logger.error("Error while data ingestion pipeline")
            raise CustomException("Error while data ingestion pipeline...",e)


if __name__ == "__main__":
    data_ingestion = DataIngestion(DATASET_NAME,TARGET_DIR)
    data_ingestion.run()
