import subprocess
import threading
from pathlib import Path

import cv2
import torch

from src.logger import get_logger
from src.model_architecture import FasterRCNNModel

logger = get_logger(__name__)

MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "models" / "fasterrcnn.pth"


class GunDetector:
    """Run the trained model on OpenCV images (BGR, uint8)."""

    def __init__(self, model, device):
        self.model  = model.to(device).eval()
        self.device = device
        self.lock   = threading.Lock() #one prediction at a time, keeps the GPU memory low

    @classmethod
    def from_checkpoint(cls, model_path=MODEL_PATH, device=None):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found : {model_path}. Run `dvc repro` first to train it.")

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model  = FasterRCNNModel(num_classes=2, device=device).model
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        logger.info(f"Loaded model {model_path} on {device}")
        return cls(model, device)

    @torch.inference_mode()
    def detect(self, image, threshold=0.5):
        #same preprocessing as GunData : RGB, 0-1, channel first
        rgb    = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1)

        with self.lock:
            prediction = self.model([tensor.to(self.device).float() / 255])[0]

        return [{"box": box, "score": score}
                for box, score in zip(prediction["boxes"].tolist(), prediction["scores"].tolist())
                if score >= threshold]


def draw_detections(image, detections):
    result    = image.copy()
    thickness = max(2, round(max(image.shape[:2]) / 400))
    scale     = thickness / 4

    for detection in detections:
        x1, y1, x2, y2 = (round(value) for value in detection["box"])
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 0, 255), thickness)

        text = f"gun {detection['score']:.2f}"
        (width, height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        bottom = max(y1, height + 6)
        cv2.rectangle(result, (x1, bottom - height - 6), (x1 + width + 4, bottom), (0, 0, 255), -1)
        cv2.putText(result, text, (x1 + 2, bottom - 4), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), 1, cv2.LINE_AA)

    return result


def annotate_video(detector, source, output, threshold=0.5, start=0, duration=10, stride=3, on_progress=None):
    """Write a part of the video with its detections drawn on it (H.264, no audio).

    The model runs every `stride` frames, the frames in between reuse the last boxes.
    """
    capture = cv2.VideoCapture(str(source))
    encoder = None
    try:
        fps    = capture.get(cv2.CAP_PROP_FPS)
        length = capture.get(cv2.CAP_PROP_FRAME_COUNT) / fps if fps else 0
        if start >= length:
            raise ValueError(f"Cannot read the video from second {start}, the video is {length:.1f} seconds long")

        capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        total       = round(min(duration, length - start) * fps)
        detections  = []
        detected_at = []
        frames      = 0

        while frames < total:
            ok, frame = capture.read()
            if not ok:
                break

            if frames % stride == 0:
                detections = detector.detect(frame, threshold)
                if detections:
                    detected_at.append(round(start + frames / fps, 2))

            if encoder is None:
                height, width = frame.shape[:2]
                encoder = subprocess.Popen(
                    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                     "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                     "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast",
                     "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)],
                    stdin=subprocess.PIPE)
            encoder.stdin.write(draw_detections(frame, detections).tobytes())

            frames += 1
            if on_progress:
                on_progress(frames, total)

        if encoder is None:
            raise ValueError(f"No frame could be read from the video at second {start}")

        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("ffmpeg failed to write the video")

        return {"frames": frames, "checked": (frames + stride - 1) // stride, "detected_at": detected_at}
    finally:
        capture.release()
        if encoder is not None and encoder.poll() is None:
            encoder.kill()
