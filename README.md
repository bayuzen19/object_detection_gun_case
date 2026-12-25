# Gun Detection

Sistem deteksi senjata api pada gambar dan video dengan Faster R-CNN. Repo ini mencakup pipeline data dan training berbasis DVC, REST API dengan FastAPI, dan antarmuka Gradio untuk pengujian manual.

## Fitur

- Deteksi pada gambar dan video, dengan skor minimum yang bisa diatur
- REST API dengan keluaran JSON atau gambar beranotasi
- Antarmuka web untuk memproses potongan video tertentu
- Pipeline DVC dari pengunduhan dataset sampai evaluasi model
- Evaluasi mAP di setiap epoch, bobot terbaik disimpan otomatis
- Pencatatan loss dan mAP ke TensorBoard

## Arsitektur

```mermaid
flowchart LR
    A[Dataset Kaggle] --> B[data_ingestion]
    V[Video lokal] --> N[negative_frames]
    B --> T[model_training]
    N --> T
    T --> M[fasterrcnn.pth]
    T --> E[metrics.json]
    M --> I[inference]
    I --> F[FastAPI]
    I --> G[Gradio]
```

Model memakai Faster R-CNN dengan backbone ResNet50-FPN yang sudah dilatih di COCO. Lapisan klasifikasinya diganti menjadi dua kelas (latar belakang dan senjata), lalu seluruh model dilatih ulang pada data senjata api.

FastAPI dan Gradio memakai modul inferensi yang sama, sehingga hasil deteksi keduanya identik untuk masukan yang sama.

## Performa model

Diukur pada 67 gambar validasi yang tidak dipakai saat training:

| Metrik | Nilai |
| --- | --- |
| mAP@0.50:0.95 | 0.321 |
| mAP@0.50 | 0.748 |
| mAP@0.75 | 0.172 |

Uji salah deteksi memakai 123 frame video tanpa senjata yang tidak ikut dilatihkan, dengan skor minimum 0.5:

| Data training | Frame salah deteksi |
| --- | --- |
| Gambar senjata saja | 33 (26.8%) |
| Ditambah 61 frame tanpa senjata | 7 (5.7%) |

## Kebutuhan sistem

- Python 3.13
- GPU NVIDIA dengan CUDA 12.8 untuk training. Inferensi juga bisa berjalan di CPU
- `ffmpeg` di PATH untuk pemrosesan video

Lingkungan pengujian: Windows 11, RTX 5060 Ti 16 GB.

## Instalasi

```powershell
git clone https://github.com/bayuzen19/object_detection_gun_case.git
cd object_detection_gun_case
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Bobot model tidak disertakan karena ukurannya melebihi batas file GitHub. Jalankan training terlebih dahulu untuk menghasilkannya.

## Training

```powershell
dvc repro
```

Perintah ini menjalankan semua tahap di `dvc.yaml` dan melewati tahap yang tidak berubah. Training 12 epoch selesai dalam sekitar 10 menit di lingkungan pengujian.

| Keluaran | Isi |
| --- | --- |
| `artifacts/models/fasterrcnn.pth` | Bobot dari epoch dengan mAP validasi tertinggi |
| `artifacts/metrics.json` | Metrik validasi dari epoch tersebut |
| `tensorboard_logs/` | Riwayat loss dan mAP |

Menampilkan metrik dan grafik training:

```powershell
dvc metrics show
tensorboard --logdir tensorboard_logs
```

### Contoh negatif dari video

Tahap `negative_frames` mengambil frame tanpa senjata dari video untuk menekan salah deteksi. Simpan file `.mp4` di `test_video/`, lalu tentukan rentang detik yang bebas senjata di `config/negative_frames_config.py`. Jika foldernya tidak berisi video, training tetap berjalan tanpa contoh negatif.

### Konfigurasi

| Pengaturan | Lokasi |
| --- | --- |
| Dataset Kaggle dan folder tujuan | `config/data_ingestion_config.py` |
| Rentang dan jarak frame negatif | `config/negative_frames_config.py` |
| Learning rate, jumlah epoch, seed | `src/model_training.py` |

## REST API

```powershell
uvicorn main:app
```

Dokumentasi interaktif tersedia di http://127.0.0.1:8000/docs.

| Endpoint | Keluaran |
| --- | --- |
| `POST /predict` | JSON berisi kotak dan skor |
| `POST /predict/image` | PNG dengan kotak deteksi |

Kedua endpoint menerima `file` (multipart, maksimal 20 MB) dan parameter query `threshold` antara 0 dan 1, dengan nilai bawaan 0.5.

```powershell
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

Format `box` adalah `[x1, y1, x2, y2]` dalam piksel.

| Status | Penyebab |
| --- | --- |
| 400 | File bukan gambar yang bisa dibaca |
| 413 | Ukuran unggahan melebihi 20 MB |
| 422 | Parameter tidak valid |

## Antarmuka Gradio

```powershell
python gradio_app.py
```

Buka http://127.0.0.1:7860. Tab Video menyediakan pengaturan detik mulai, durasi, dan jarak frame yang diperiksa model. Jarak yang lebih besar mempercepat proses, tetapi kotak lebih lambat mengikuti objek. Video hasil berformat H.264 tanpa audio.

## Struktur proyek

```
├── config/                     konfigurasi dataset dan frame negatif
├── src/
│   ├── data_ingestion.py       pengunduhan dataset
│   ├── negative_frames.py      pengambilan frame tanpa senjata
│   ├── data_processing.py      dataset PyTorch
│   ├── model_architecture.py   definisi model
│   ├── model_training.py       training dan evaluasi
│   └── inference.py            inferensi gambar dan video
├── tests/                      pengujian otomatis
├── experiments/                notebook eksperimen
├── main.py                     aplikasi FastAPI
├── gradio_app.py               aplikasi Gradio
└── dvc.yaml                    definisi pipeline
```

## Pengujian

```powershell
python -m unittest discover -s tests -t .
```

## Batasan

- Benda logam seperti radio dan peluru masih bisa terdeteksi sebagai senjata.
- Senjata yang kecil, buram, atau tertutup tangan bisa terlewat.
- Model dilatih dengan 266 gambar senjata, sehingga hasilnya perlu diverifikasi manusia dan tidak cocok sebagai satu-satunya dasar keputusan keamanan.

## Dataset

[Guns Object Detection](https://www.kaggle.com/datasets/issaisasank/guns-object-detection) di Kaggle, 333 gambar berlabel.
