"""API gun detection. Run : uvicorn main:app"""
from contextlib import asynccontextmanager
from typing import Annotated

import cv2
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, UploadFile
from pydantic import BaseModel

from src.inference import GunDetector, draw_detections

MAX_UPLOAD_SIZE = 20 * 1024 * 1024


class Detection(BaseModel):
    label: str = "gun"
    score: float
    box: list[float] #x1, y1, x2, y2 in pixels


class PredictionResult(BaseModel):
    width: int
    height: int
    count: int
    detections: list[Detection]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.detector = GunDetector.from_file()
    try:
        yield
    finally:
        app.state.detector.close()


app = FastAPI(title="Gun Detection API", lifespan=lifespan, max_body_size=MAX_UPLOAD_SIZE)


def get_detector(request: Request):
    return request.app.state.detector


def read_image(file: UploadFile):
    data  = np.frombuffer(file.file.read(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise HTTPException(status_code=400, detail="File is not a readable image")
    return image


DetectorDep  = Annotated[GunDetector, Depends(get_detector)]
ImageDep     = Annotated[np.ndarray, Depends(read_image)]
ThresholdArg = Annotated[float, Query(ge=0, le=1, description="Minimum score of a detection")]


@app.get("/")
def read_root() -> dict[str, str]:
    return {"message": "Gun Detection API, open /docs to try it"}


@app.post("/predict")
def predict(image: ImageDep, detector: DetectorDep, threshold: ThresholdArg = 0.5) -> PredictionResult:
    """Return the detected guns as JSON"""
    detections = detector.detect(image, threshold)
    height, width = image.shape[:2]
    return PredictionResult(width=width, height=height, count=len(detections), detections=detections)


@app.post("/predict/image", response_class=Response, responses={200: {"content": {"image/png": {}}}})
def predict_image(image: ImageDep, detector: DetectorDep, threshold: ThresholdArg = 0.5):
    """Return the image with the detected guns drawn on it"""
    result = draw_detections(image, detector.detect(image, threshold))
    return Response(cv2.imencode(".png", result)[1].tobytes(), media_type="image/png")
