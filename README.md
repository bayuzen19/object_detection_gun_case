# Gun Detection

Firearm detection in images and video using Faster R-CNN. The repository contains a DVC data and training pipeline, a FastAPI REST API, and a Gradio interface for manual testing.

## Features

- Detection in images and video with an adjustable score threshold
- REST API that returns JSON or an annotated image
- Web interface for processing a selected part of a video
- ONNX Runtime inference in half precision, about 1.7 times faster than PyTorch on the GPU
- DVC pipeline from dataset download to ONNX export
- mAP evaluation after every epoch, with the best weights saved automatically
- Loss and mAP logging to TensorBoard

## Architecture

```mermaid
flowchart LR
    A[Kaggle dataset] --> B[data_ingestion]
    V[Local video] --> N[negative_frames]
    B --> T[model_training]
    N --> T
    T --> M[fasterrcnn.pth]
    T --> E[metrics.json]
    M --> X[export_onnx]
    X --> O[fasterrcnn.onnx]
    O --> I[inference]
    I --> F[FastAPI]
    I --> G[Gradio]
```

The model is a Faster R-CNN with a ResNet50-FPN backbone pretrained on COCO. Its classification head is replaced with a two-class head (background and gun), and the whole model is fine-tuned on firearm images.

After training, `src/export_onnx.py` converts the weights to ONNX. The backbone and the prediction heads run in 16 bit, and the box calculations stay in 32 bit. FastAPI and Gradio share one inference module that runs this file with ONNX Runtime, so both return the same detections for the same input.

## Model performance

Measured on 67 validation images that were not used for training:

| Metric | Value |
| --- | --- |
| mAP@0.50:0.95 | 0.419 |
| mAP@0.50 | 0.905 |
| mAP@0.75 | 0.350 |

False positives were measured on 123 gun-free video frames held out from training, at a score threshold of 0.6. Both models use the same training settings:

| Training data | Frames with a false positive |
| --- | --- |
| Gun images only | 17 (13.8%) |
| With 61 gun-free frames added | 6 (4.9%) |

On 34 frames of a second video with 43 visible guns, the model finds 35 guns and draws 14 extra boxes, all of them on a gun that was already found. This video was also used to compare training settings, so expect slightly lower results on new material.

Inference time for one 1280x720 video frame, median of 80 frames on the GPU and 8 on the CPU:

| Runtime | RTX 5060 Ti | CPU |
| --- | --- | --- |
| PyTorch, 32 bit | 47 ms | 943 ms |
| ONNX Runtime, 16 bit | 28 ms | 991 ms |

The ONNX model scores the same mAP as the PyTorch weights to within 0.002.

## Requirements

- Python 3.13
- An NVIDIA GPU with CUDA 12.8 for training. Inference also runs on a CPU, at about one frame per second
- `ffmpeg` on the PATH for video processing

Tested on Windows 11 with an RTX 5060 Ti 16 GB.

## Installation

```powershell
git clone https://github.com/bayuzen19/object_detection_gun_case.git
cd object_detection_gun_case
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

The model weights exceed GitHub's file size limit and are not included. Run the training pipeline first to create them.

## Training

```powershell
dvc repro
```

This runs every stage in `dvc.yaml` and skips the ones that have not changed. Training for 10 epochs takes about 7 minutes on the test machine.

| Output | Content |
| --- | --- |
| `artifacts/models/fasterrcnn.pth` | Weights from the epoch with the highest validation mAP |
| `artifacts/models/fasterrcnn.onnx` | The same model exported for the API and the Gradio interface |
| `artifacts/metrics.json` | Validation metrics of that epoch |
| `tensorboard_logs/` | Loss and mAP history |

To view the metrics and training curves:

```powershell
dvc metrics show
tensorboard --logdir tensorboard_logs
```

### Negative examples from video

The `negative_frames` stage extracts gun-free frames from a video to reduce false positives. Put the video in `test_video/`, then add its file name and gun-free time ranges, in seconds, to `config/negative_frames_config.py`. Videos that are not listed are ignored, and training runs without negative examples if none of the listed files exist.

### Configuration

| Setting | Location |
| --- | --- |
| Kaggle dataset and target folder | `config/data_ingestion_config.py` |
| Time ranges and interval of negative frames | `config/negative_frames_config.py` |
| Learning rate, epochs, augmentation, seed | `config/training_config.py` |

`onnxruntime-gpu` is kept below version 1.27 because newer releases need CUDA 13, while the PyTorch build in `requirements.txt` uses CUDA 12.8.

When you train from a notebook, call `training.release()` afterwards to free the GPU memory. The API and the Gradio interface free it when they stop.

## REST API

```powershell
uvicorn main:app
```

Interactive documentation is available at http://127.0.0.1:8000/docs.

| Endpoint | Response |
| --- | --- |
| `GET /health` | `200` when the model is loaded, `503` otherwise |
| `POST /predict` | JSON with boxes and scores |
| `POST /predict/image` | PNG with the detections drawn on it |

Both `POST` endpoints accept a multipart `file` of up to 20 MB and a `threshold` query parameter between 0 and 1. The default threshold is 0.6.

```powershell
curl.exe -F "file=@photo.jpg" "http://127.0.0.1:8000/predict?threshold=0.6"
```

```json
{
  "width": 275,
  "height": 183,
  "count": 1,
  "detections": [{"label": "gun", "score": 0.93, "box": [79.9, 57.9, 182.9, 103.5]}]
}
```

`box` is `[x1, y1, x2, y2]` in pixels.

| Status | Cause |
| --- | --- |
| 400 | The file is not a readable image |
| 413 | The upload is larger than 20 MB |
| 422 | A parameter is invalid |

Every prediction prints one JSON line with the time, image size, duration, number of detections, and highest score. The image itself is not stored.

### Docker

The image runs the API on the CPU and does not contain PyTorch. `artifacts/models/fasterrcnn.onnx` must exist before the build.

```powershell
docker build -t gun-api .
docker run -d --name gun-api --cpus 8 --memory 2g -p 127.0.0.1:8000:8000 gun-api
```

The API has no authentication, so the command above only opens it on the local machine. With 8 CPU cores one small image takes about 1.5 seconds.

## Gradio interface

```powershell
python gradio_app.py
```

Open http://127.0.0.1:7860. The Video tab has settings for the start time, the duration, and how often the model checks a frame. A larger interval is faster, but the boxes follow moving objects less closely. The output video is H.264 without audio.

## Project structure

```
├── config/                     dataset, training and negative frame settings
├── src/
│   ├── data_ingestion.py       dataset download
│   ├── negative_frames.py      gun-free frame extraction
│   ├── data_processing.py      PyTorch datasets
│   ├── model_architecture.py   model definition
│   ├── model_training.py       training and evaluation
│   ├── export_onnx.py          ONNX export
│   └── inference.py            image and video inference
├── tests/                      automated tests
├── experiments/                experiment notebook
├── main.py                     FastAPI application
├── gradio_app.py               Gradio application
├── Dockerfile                  CPU image of the API
└── dvc.yaml                    pipeline definition
```

## Tests

```powershell
python -m unittest discover -s tests -t .
```

## Limitations

- Metal objects and handheld devices such as radios and rangefinders can still be detected as guns.
- A long gun can get a second box around one of its parts.
- Guns that are small, blurred, or covered by a hand can be missed.
- The model was trained on 266 gun images. Its results need human review and should not be the only basis for a security decision.

## Dataset

[Guns Object Detection](https://www.kaggle.com/datasets/issaisasank/guns-object-detection) on Kaggle, 333 labeled images.
