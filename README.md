# Deteksi senjata api dengan Faster R-CNN

Proyek belajar object detection. Modelnya Faster R-CNN (ResNet50-FPN) bawaan torchvision yang sudah dilatih di COCO, lalu dilatih ulang dengan 333 gambar senjata api. Hasilnya bisa dicoba lewat API FastAPI atau halaman Gradio, untuk gambar maupun video.

## Hasil

Diukur pada 67 gambar validasi:

| Metrik | Nilai |
| --- | --- |
| mAP (IoU 0.50 sampai 0.95) | 0.321 |
| mAP50 | 0.748 |
| mAP75 | 0.172 |

Model ini biasanya tahu letak senjatanya, tetapi kotaknya sering kurang pas. Itu sebabnya mAP50 jauh di atas mAP75. Bobot dipilih dari epoch dengan mAP validasi tertinggi, jadi angka di gambar baru kemungkinan sedikit lebih rendah.

### Salah deteksi di video

Semua gambar di dataset berisi senjata, sehingga model awal tidak pernah melihat contoh tanpa senjata. Waktu dicoba di video berita, tepi pintu mobil, wajah, radio, dan tumpukan peluru ikut ditandai.

Saya menambahkan 61 frame tanpa senjata ke data latih, lalu mengujinya di adegan lain dari video yang sama (satu frame per detik, skor minimum 0.5):

| | Sebelum | Sesudah |
| --- | --- | --- |
| Frame tanpa senjata yang salah ditandai | 33 dari 123 | 7 dari 123 |
| mAP validasi | 0.366 | 0.321 |
| mAP50 validasi | 0.760 | 0.748 |

Salah deteksi turun, tetapi model jadi lebih ragu dan beberapa senjata yang tadinya tertangkap sekarang lewat. Radio dan peluru masih kadang ditandai. Kalau mau dilanjutkan, yang paling dibutuhkan adalah gambar tanpa senjata yang lebih beragam, terutama perkakas dan benda logam.

Jangan pakai model ini untuk keputusan keamanan sungguhan.

## Persiapan

Dites di Windows 11 dengan Python 3.13 dan RTX 5060 Ti 16 GB. Tanpa GPU kodenya tetap jalan, hanya jauh lebih lambat. `requirements.txt` memasang PyTorch untuk CUDA 12.8. Fitur video butuh `ffmpeg` di PATH.

```powershell
git clone https://github.com/bayuzen19/object_detection_gun_case.git
cd object_detection_gun_case
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Melatih model

Dataset dan bobot model tidak ada di repo ini. Perintah berikut mengunduh dataset [guns-object-detection](https://www.kaggle.com/datasets/issaisasank/guns-object-detection) dari Kaggle, lalu melatih model:

```powershell
dvc repro
```

Training 12 epoch makan waktu sekitar 10 menit di GPU di atas. Bobot terbaik disimpan di `artifacts/models/fasterrcnn.pth` dan metriknya di `artifacts/metrics.json`. Grafik loss dan mAP bisa dilihat dengan `tensorboard --logdir tensorboard_logs`.

Video sumber frame tanpa senjata juga tidak saya sertakan. Tanpa video itu training tetap berjalan, tetapi angkanya akan lebih dekat ke kolom "Sebelum". Untuk memakai video sendiri, taruh file `.mp4` di `test_video/` dan isi detik yang bebas senjata di `config/negative_frames_config.py`.

## Mencoba model

Halaman Gradio, buka http://127.0.0.1:7860:

```powershell
python gradio_app.py
```

Di tab Video, detik mulai, durasi, dan jarak antar-frame yang diperiksa bisa diatur. Video hasilnya tanpa suara.

API, dokumentasinya di http://127.0.0.1:8000/docs:

```powershell
uvicorn main:app
curl.exe -F "file=@foto.jpg" "http://127.0.0.1:8000/predict?threshold=0.5"
```

```json
{
  "width": 275,
  "height": 183,
  "count": 1,
  "detections": [{"label": "gun", "score": 0.93, "box": [79.9, 57.9, 182.9, 103.5]}]
}
```

`box` berisi `x1, y1, x2, y2` dalam piksel. `POST /predict/image` menerima file yang sama dan mengembalikan PNG yang sudah digambari kotak. Ukuran unggahan maksimal 20 MB.

## Isi repo

```
config/                    nama dataset dan rentang detik video
src/data_ingestion.py      unduh dataset
src/negative_frames.py     ambil frame tanpa senjata dari video
src/data_processing.py     dataset PyTorch
src/model_architecture.py  Faster R-CNN dengan 2 kelas
src/model_training.py      training, evaluasi mAP, simpan bobot terbaik
src/inference.py           deteksi untuk gambar dan video
main.py                    API FastAPI
gradio_app.py              halaman Gradio
experiments/               notebook percobaan awal
tests/                     tes otomatis
```

Dataset punya 29 kelompok gambar yang sama persis dengan nama berbeda. Pembagian train dan validasi menjaga salinan itu tetap di satu sisi supaya nilai validasinya tidak semu.

Menjalankan tes:

```powershell
python -m unittest discover -s tests -t .
```
