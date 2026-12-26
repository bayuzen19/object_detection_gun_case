import json
import unittest
from unittest import mock

import cv2
import numpy as np
from fastapi.testclient import TestClient

import main
from main import app, get_detector


class FakeDetector:
    def detect(self, image, threshold=0.5):
        boxes = [{"box": [5.0, 6.0, 30.0, 40.0], "score": 0.9}, {"box": [1.0, 1.0, 9.0, 9.0], "score": 0.55}]
        return [d for d in boxes if d["score"] >= threshold]


class ApiTest(unittest.TestCase):
    def setUp(self):
        app.dependency_overrides[get_detector] = FakeDetector
        self.addCleanup(app.dependency_overrides.clear)
        self.client = TestClient(app)
        self.image = cv2.imencode(".png", np.zeros((50, 60, 3), np.uint8))[1].tobytes()

    def post(self, path, data=None):
        return self.client.post(path, files={"file": ("a.png", data or self.image, "image/png")})

    def test_predict_returns_detections_as_json(self):
        response = self.post("/predict")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "width": 60, "height": 50, "count": 1,
            "detections": [{"label": "gun", "score": 0.9, "box": [5.0, 6.0, 30.0, 40.0]}]})

    def test_threshold_filters_detections(self):
        self.assertEqual(self.post("/predict?threshold=0.95").json()["count"], 0)
        self.assertEqual(self.post("/predict?threshold=2").status_code, 422)

    def test_uncertain_detection_is_only_returned_on_request(self):
        self.assertEqual(self.post("/predict").json()["count"], 1)
        self.assertEqual(self.post("/predict?threshold=0.5").json()["count"], 2)

    def test_predict_image_returns_annotated_png(self):
        response = self.post("/predict/image")
        self.assertEqual(response.headers["content-type"], "image/png")
        image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape, (50, 60, 3))
        self.assertGreater(image.max(), 0)

    def test_file_that_is_not_an_image_is_rejected(self):
        self.assertEqual(self.post("/predict", b"bukan gambar").status_code, 400)

    def test_oversized_upload_is_rejected(self):
        self.assertEqual(self.post("/predict", b"0" * (21 * 1024 * 1024)).status_code, 413)

    def test_health_tells_whether_the_model_is_ready(self):
        self.assertEqual(self.client.get("/health").status_code, 503)
        app.state.detector = FakeDetector()
        self.addCleanup(setattr, app.state, "detector", None)
        response = self.client.get("/health")
        self.assertEqual((response.status_code, response.json()), (200, {"status": "ready"}))

    def test_each_prediction_writes_one_log_line_without_the_image(self):
        for path in ["/predict", "/predict/image"]:
            with self.assertLogs("api.requests", "INFO") as logs:
                self.post(path)
            self.assertEqual(len(logs.records), 1)
            row = json.loads(logs.records[0].getMessage())
            self.assertGreaterEqual(row.pop("duration_ms"), 0)
            self.assertIn("+00:00", row.pop("time"))
            self.assertEqual(row, {"width": 60, "height": 50, "count": 1, "top_score": 0.9})

    def test_log_line_without_detections_has_no_score(self):
        with self.assertLogs("api.requests", "INFO") as logs:
            self.post("/predict?threshold=0.95")
        row = json.loads(logs.records[0].getMessage())
        self.assertEqual((row["count"], row["top_score"]), (0, None))

    def test_rejected_image_is_not_logged(self):
        with self.assertNoLogs("api.requests", "INFO"):
            self.post("/predict", b"bukan gambar")

    def test_shutdown_releases_the_model(self):
        detector = mock.Mock()
        with mock.patch.object(main.GunDetector, "from_file", return_value=detector):
            with TestClient(app):
                detector.close.assert_not_called()
        detector.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
