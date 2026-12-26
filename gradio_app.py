"""Test page for images and videos. Run : python gradio_app.py"""
import os
import tempfile
from pathlib import Path

import cv2
import gradio as gr

from src.inference import DEFAULT_THRESHOLD, GunDetector, annotate_video, draw_detections

VIDEO_DIR = Path(__file__).resolve().parent / "test_video"

#Gradio moves an upload with os.rename, which fails on Windows when the same file was uploaded before.
#It then copies the file in the background and the browser shows "Video not playable" because the copy is locked.
if os.name == "nt":
    os.rename = os.replace

detector = None


def get_detector():
    global detector
    if detector is None:
        detector = GunDetector.from_file()
    return detector


def predict_image(image, threshold):
    if image is None:
        raise gr.Error("Pilih gambar dulu.")
    bgr        = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    detections = get_detector().detect(bgr, threshold)
    result     = cv2.cvtColor(draw_detections(bgr, detections), cv2.COLOR_BGR2RGB)
    scores     = ", ".join(f"{d['score']:.2f}" for d in detections)
    return result, f"{len(detections)} senjata terdeteksi. Skor: {scores}" if detections else "Tidak ada senjata terdeteksi."


def predict_video(video, threshold, start, duration, stride, progress=gr.Progress()):
    if video is None:
        raise gr.Error("Pilih video dulu.")
    output = Path(tempfile.mkdtemp()) / "hasil.mp4"
    try:
        summary = annotate_video(get_detector(), video, output, threshold, start, duration, int(stride),
                                 on_progress=lambda done, total: progress((done, total), desc="Memproses", unit="frame"))
    except ValueError as e:
        raise gr.Error(str(e))

    found = summary["detected_at"]
    text  = f"{summary['frames']} frame diproses, {summary['checked']} diperiksa model, {len(found)} berisi deteksi."
    if found:
        text += f" Pertama di detik {found[0]:.1f}, terakhir di detik {found[-1]:.1f}."
    return str(output), text


def build_demo():
    videos = sorted(str(path) for path in VIDEO_DIR.glob("*.mp4"))

    with gr.Blocks(title="Deteksi Senjata") as demo:
        gr.Markdown("# Deteksi Senjata\nFaster R-CNN hasil training sendiri.")
        threshold = gr.Slider(0.05, 0.95, value=DEFAULT_THRESHOLD, step=0.05, label="Skor minimum",
                              info="Naikkan untuk mengurangi deteksi yang salah.")

        with gr.Tab("Gambar"):
            with gr.Row():
                image_in  = gr.Image(label="Gambar")
                image_out = gr.Image(label="Hasil", format="png", interactive=False)
            image_text = gr.Textbox(label="Ringkasan", interactive=False)
            gr.Button("Deteksi gambar", variant="primary").click(
                predict_image, [image_in, threshold], [image_out, image_text],
                concurrency_id="gpu", api_name="predict_image")

        with gr.Tab("Video"):
            with gr.Row():
                video_in  = gr.Video(label="Video")
                video_out = gr.Video(label="Hasil (tanpa suara)", interactive=False)
            with gr.Row():
                start    = gr.Number(0, label="Mulai (detik)", minimum=0)
                duration = gr.Slider(1, 600, value=10, step=1, label="Durasi (detik)")
                stride   = gr.Slider(1, 15, value=3, step=1, label="Deteksi tiap berapa frame",
                                     info="Lebih besar lebih cepat, tetapi kotak lebih lambat mengikuti objek.")
            video_text = gr.Textbox(label="Ringkasan", interactive=False)
            gr.Button("Deteksi video", variant="primary").click(
                predict_video, [video_in, threshold, start, duration, stride], [video_out, video_text],
                concurrency_id="gpu", api_name="predict_video")
            if videos:
                gr.Examples([[path] for path in videos], [video_in], label="Video dari folder test_video",
                            example_labels=[Path(path).stem for path in videos])

    return demo


if __name__ == "__main__":
    get_detector()
    try:
        build_demo().launch(server_name="127.0.0.1")
    finally:
        detector.close()
