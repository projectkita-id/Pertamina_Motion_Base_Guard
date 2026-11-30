# Monitoring Postur — Pertamina Patra Niaga

Aplikasi desktop berbasis **PyQt5** untuk monitoring aktivitas kendaraan dan personel di area operasional Pertamina Patra Niaga.

<p align="center">
  <img src="assets/app_icon.png" width="96" alt="App icon">
</p>


Aplikasi mengintegrasikan deteksi postur tubuh, monitoring pemasangan safety tag, serta aktivitas AMT naik dan turun tangki secara realtime menggunakan **YOLOv8-Pose, ONNX Runtime, dan TensorRT**.

Dirancang untuk berjalan pada perangkat dengan keterbatasan resource, khususnya **NVIDIA Jetson Nano 4GB dengan JetPack 4**, menggunakan Python 3.6 tanpa ketergantungan runtime pada Ultralytics, PyTorch, maupun EasyOCR.

---

## ✨ Fitur

- **Monitoring Kamera Realtime**
  - Mendukung CCTV melalui RTSP.
  - Mendukung koneksi kamera menggunakan ONVIF.
  - Mendukung video lokal untuk pengujian dan demonstrasi.
  - Pemrosesan frame menggunakan worker berbasis QThread agar UI tetap responsif.

- **Deteksi Postur & Safety Tag**
  - Deteksi person menggunakan YOLOv8-Pose.
  - Klasifikasi postur berdasarkan 17 keypoint tubuh.
  - Monitoring proses Dry Check dan pemasangan tag.
  - Deteksi area ROI untuk mengidentifikasi status Installed.
  - Pengambilan gambar otomatis untuk setiap aktivitas yang terdeteksi.

- **Monitoring Aktivitas AMT**
  - Deteksi AMT naik tangki (Climb).
  - Deteksi AMT turun tangki (Descend).
  - Menggunakan garis pembatas tangki (`TANK_LINE`) untuk menentukan arah pergerakan.
  - Tracking aktivitas berdasarkan posisi person pada video.

- **Deteksi Berbasis ONNX Runtime / TensorRT**
  - Mendukung model YOLOv8-Pose dalam format `.onnx`.
  - Mendukung TensorRT `.engine` untuk akselerasi GPU NVIDIA.
  - Tidak memerlukan instalasi Ultralytics atau PyTorch pada perangkat deployment.
  - Mesin deteksi dapat diganti melalui konfigurasi `DETECTOR_MODULE`.

- **Integrasi REST API**
  - Upload data inspeksi ke backend.
  - Mengirim foto aktivitas beserta metadata.
  - Mendukung aktivitas GateIn, Climb, DryCheck, Sealing, Descend, dan GateOut.
  - Mendukung API key melalui environment variable.
  - Debugging request dan response API.

- **UI Desktop PyQt5**
  - **Verifikasi** — preview kamera, input nomor plat secara manual, dan pengambilan foto kendaraan.
  - **Monitoring** — preview kamera deteksi, daftar aktivitas Dry Check, Installed, AMT naik, dan AMT turun.
  - **Reset** — menghentikan proses monitoring dan memulai sesi kendaraan berikutnya.
  - **Kiosk Mode** — fullscreen tanpa title bar untuk deployment pada layar operasional.

- **Demo Mode**
  - Pengujian UI tanpa model AI.
  - Simulasi aktivitas deteksi.
  - Pemutaran video lokal tanpa memerlukan CCTV.
  - Dry-run API untuk pengujian tanpa mengirim data ke backend.

---

## 📁 Struktur Proyek

```text
pertamina_gui/
│
├── main.py                       # Entry point aplikasi dan handler tombol
├── config.py                     # Konfigurasi kamera, detector, API, dan path
├── requirements.txt              # Python dependencies
│
├── assets/                       # Logo, ikon, background, dan stylesheet
│   ├── app_icon.png
│   ├── app_icon.ico
│   └── style.qss
│
├── widgets/                      # Komponen UI PyQt5
│   ├── page_verifikasi.py         # Halaman verifikasi kendaraan
│   ├── page_monitoring.py         # Halaman monitoring aktivitas
│   ├── workers.py                 # CameraWorker & PostureWorker (QThread)
│   ├── design_tokens.py          # Warna dan helper UI
│   └── api_client.py             # REST API client
│
├── detection/                    # Engine dan logika deteksi
│   ├── amt_detector.py           # Pipeline deteksi AMT dan safety tag
│   ├── pose_engine.py            # ONNX Runtime / TensorRT inference
│   ├── posture.py                # Klasifikasi postur tubuh
│   ├── tag_roi_capture.py        # Capture ROI pemasangan tag
│   ├── tank_climb_monitor.py     # Monitoring AMT naik/turun tangki
│   ├── null_detector.py          # Detector kosong
│   └── demo_detector.py          # Detector simulasi
│
├── models/                       # Model AI (tidak disertakan di repository)
│   ├── yolov8n-pose.onnx
│   └── yolov8n-pose.engine
│
├── tools/                        # Tools export, build, dan benchmark
│   ├── export_pose_onnx.py       # Export YOLOv8-Pose ke ONNX
│   ├── build_engine.sh           # Build TensorRT engine di Jetson
│   ├── benchmark_engine.py       # Benchmark inference
│   └── onvif_profiles.py         # Menampilkan profil kamera ONVIF
│
├── videos/                       # Video pengujian (opsional)
│
├── logs/                         # Log aplikasi dan API
│
└── dry_run/                      # Hasil pengujian tanpa upload API
```

---

## 🔧 Requirements

### Software

| Komponen | Versi / Keterangan |
|---|---|
| Python | 3.6 |
| Operating System | Ubuntu untuk JetPack 4 |
| Qt | 5.9 atau kompatibel |
| PyQt5 | Versi dari repository Ubuntu |
| OpenCV | Python OpenCV |
| NumPy | Kompatibel dengan Python 3.6 |
| ONNX Runtime | Versi yang kompatibel dengan Python 3.6 |
| TensorRT | Bawaan NVIDIA JetPack |
| PyCUDA | Untuk backend TensorRT |
| ONVIF | onvif-zeep (opsional) |

**Catatan:** Versi dependency harus disesuaikan dengan Python 3.6 dan JetPack 4. Jangan menggunakan versi library terbaru secara sembarangan karena banyak library modern sudah menghentikan dukungan Python 3.6.

### Instalasi dependency

Install komponen sistem:

```bash
sudo apt-get update

sudo apt-get install -y \
    python3-pyqt5 \
    python3-opencv \
    python3-numpy \
    python3-libnvinfer
```

Install dependency Python sesuai versi yang kompatibel:

```bash
pip3 install -r requirements.txt
```

Untuk fitur ONVIF:

```bash
pip3 install onvif-zeep
```

---

## 🚀 Instalasi

### 1. Clone repository

```bash
git clone <url-repository>
cd pertamina_gui
```

### 2. Install dependency

```bash
sudo apt-get install python3-pyqt5 python3-opencv python3-numpy

pip3 install -r requirements.txt
```

### 3. Siapkan model YOLOv8-Pose

Model tidak disertakan dalam repository.

Siapkan file model di folder:

```text
models/
└── yolov8n-pose.onnx
```

Model dapat diperoleh dari proses export YOLOv8-Pose di PC.

### 4. Konfigurasi aplikasi

Edit `config.py` untuk menyesuaikan:

- Sumber kamera.
- Lokasi model.
- Backend inference.
- Modul detector.
- API endpoint.
- Folder penyimpanan gambar.
- Parameter monitoring.

---

## ▶️ Menjalankan Aplikasi

### Mode normal

```bash
python3 main.py
```

Menggunakan video lokal:

```bash
python3 main.py --video videos/contoh.mp4
```

Demo tanpa model AI:

```bash
python3 main.py --demo
```

Mode kiosk:

```bash
python3 main.py --kiosk
```

Demo dengan video tanpa mengirim data ke backend:

```bash
python3 main.py --video videos/contoh.mp4 --dry-run
```

---

## 🧭 Alur Penggunaan

1. Aplikasi dibuka pada halaman **Verifikasi**. Kamera akan menampilkan preview kendaraan dan operator memasukkan nomor plat secara manual.

2. Operator menekan tombol **Verifikasi** untuk mengambil gambar kendaraan dan memulai proses inspeksi. Jika API aktif, data GateIn dikirim ke backend.

3. Aplikasi berpindah ke halaman **Monitoring**. PostureWorker menjalankan pipeline deteksi menggunakan model YOLOv8-Pose.

4. Sistem memonitor aktivitas person dan safety tag:
   - Dry Check: proses pemeriksaan tag.
   - Installed: pemasangan tag selesai dan gambar ROI diambil.
   - Climb: AMT terdeteksi naik tangki.
   - Descend: AMT terdeteksi turun tangki.

5. Aktivitas yang terdeteksi dimasukkan ke daftar monitoring beserta gambar dan metadata. Jika API aktif, aktivitas dikirim ke backend sesuai jenis aktivitasnya.

6. Setelah aktivitas inspeksi selesai, operator menekan tombol **Verifikasi** pada halaman Monitoring untuk mengambil gambar GateOut dan mengirim data akhir ke backend.

7. Tombol **Reset** digunakan untuk menghentikan proses deteksi dan memulai sesi kendaraan berikutnya.

---

## ⚙️ Parameter Penting

| Parameter | Lokasi | Fungsi |
|---|---|---|
| `CAMERA_SOURCE` | `config.py` | Sumber kamera halaman Verifikasi |
| `POSTURE_SOURCE` | `config.py` | Sumber kamera deteksi postur |
| `POSE_MODEL_PATH` | `config.py` | Lokasi model ONNX / TensorRT |
| `DETECTOR_MODULE` | `config.py` | Modul detector yang digunakan |
| `API_URL` | `config.py` | Endpoint REST API |
| `SEND_PLATE_AS_GATEIN` | `config.py` | Mengaktifkan pengiriman GateIn |
| `RTSP_USE_GSTREAMER` | `config.py` | Menggunakan GStreamer untuk RTSP |
| `TANK_LINE` | `detection/tank_climb_monitor.py` | Garis pembatas deteksi naik/turun tangki |
| `ALERT_SECONDS` | `detection/amt_detector.py` | Durasi minimum aktivitas |
| `CONFIRM_FRAMES` | `detection/amt_detector.py` | Jumlah frame konfirmasi |
| `RATIO_*` | `detection/amt_detector.py` | Kalibrasi klasifikasi postur |
| `ENABLE_SHADOWS` | `widgets/design_tokens.py` | Mengaktifkan atau mematikan shadow UI |

---

## 🤖 Detector Architecture

Aplikasi menggunakan sistem detector yang terpisah dari UI.

```text
                PyQt5 Desktop Application
                          |
                          |
                    PostureWorker
                          |
                          |
                       Detector
                          |
                          |
                    AMT Detector
                          |
             +------------+------------+
             |            |            |
          Posture       Safety Tag    Tank Monitor
          Detection     Tracking      Climb/Descend
             |            |            |
             +------------+------------+
                          |
                          |
                     Event Capture
                          |
                          |
                       API Client
                          |
                          |
                     REST Backend
```

### Detector yang tersedia

| Detector | Fungsi |
|---|---|
| `amt_detector.py` | Deteksi aktivitas AMT dan safety tag |
| `null_detector.py` | Menonaktifkan deteksi |
| `demo_detector.py` | Simulasi aktivitas untuk pengujian UI |

Untuk menggunakan detector lain, implementasikan kontrak detector seperti pada `detection/null_detector.py`, kemudian atur `DETECTOR_MODULE` di `config.py`.

---

## 🧠 ONNX Runtime & TensorRT

Karena deployment menggunakan Python 3.6, aplikasi tidak menjalankan Ultralytics atau PyTorch secara langsung.

Sebagai gantinya, model YOLOv8-Pose dijalankan menggunakan ONNX Runtime atau TensorRT.

### 1. Export model di PC

Gunakan PC dengan Python yang kompatibel dengan Ultralytics:

```bash
pip install ultralytics

python tools/export_pose_onnx.py yolov8n-pose.pt
```

Untuk ukuran input yang lebih kecil:

```bash
python tools/export_pose_onnx.py yolov8n-pose.pt 480
```

Salin file hasil export ke Jetson:

```text
models/yolov8n-pose.onnx
```

### 2. Menggunakan ONNX Runtime

Untuk menjalankan model melalui ONNX Runtime:

- ONNX Runtime GPU: menggunakan CUDA jika provider tersedia dan kompatibel.
- ONNX Runtime CPU: alternatif jika GPU provider tidak tersedia.

Install wheel yang sesuai dengan JetPack 4 dan Python 3.6. Jangan mengasumsikan `pip install onnxruntime-gpu` terbaru akan kompatibel.

### 3. Menggunakan TensorRT

TensorRT direkomendasikan untuk deployment pada Jetson Nano.

Build engine langsung di Jetson:

```bash
bash tools/build_engine.sh models/yolov8n-pose.onnx
```

File hasil:

```text
models/yolov8n-pose.engine
```

Kemudian ubah konfigurasi:

```python
POSE_MODEL_PATH = "models/yolov8n-pose.engine"
```

**Penting:**

- TensorRT engine harus dibuat pada perangkat target.
- Engine terikat pada versi TensorRT, GPU, dan konfigurasi build.
- Engine dari PC tidak dapat langsung digunakan pada Jetson Nano.
- Gunakan input shape tetap untuk konfigurasi engine yang didukung.
- TensorRT membutuhkan modul Python `tensorrt` dan PyCUDA untuk implementasi inference yang digunakan aplikasi.

### 4. Benchmark

Bandingkan performa ONNX dan TensorRT:

```bash
python3 tools/benchmark_engine.py models/yolov8n-pose.onnx
```

```bash
python3 tools/benchmark_engine.py models/yolov8n-pose.engine
```

Pastikan provider CUDA aktif ketika menggunakan ONNX Runtime GPU.

---

## 📡 Integrasi REST API

Aplikasi mengirim data inspeksi melalui HTTP POST dengan format multipart/form-data.

Konfigurasi API berada di:

```text
config.py
widgets/api_client.py
```

### Environment Variables

API key disimpan melalui environment variable:

```bash
export PERTAMINA_API_KEY="isi-api-key"
```

Untuk Windows PowerShell:

```powershell
$env:PERTAMINA_API_KEY="isi-api-key"
```

Endpoint API:

```python
API_URL = "https://your-api-endpoint"
```

### Data yang dikirim

| Aktivitas | activityType | Keterangan |
|---|---|---|
| Foto plat kendaraan | `GateIn` | Saat tombol Verifikasi di halaman Verifikasi ditekan |
| AMT naik tangki | `Climb` | Aktivitas naik tangki |
| Dry Check | `DryCheck` | Foto dan durasi pemeriksaan tag |
| Tag Installed | `Sealing` | Foto pemasangan tag |
| AMT turun tangki | `Descend` | Aktivitas turun tangki |
| Foto kendaraan keluar | `GateOut` | Saat tombol Verifikasi di halaman Monitoring ditekan |

Data dikirim dengan struktur:

- `InspectionData`: metadata inspeksi dalam format JSON.
- `ActivityImages`: kumpulan gambar aktivitas beserta `TagNumber`.

`tagNumber` digunakan sebagai urutan aktivitas berdasarkan waktu.

### Dry-run mode

Untuk menguji proses tanpa mengirim data ke server:

```bash
python3 main.py --video videos/contoh.mp4 --dry-run
```

Hasil pengujian disimpan di:

```text
dry_run/
└── <timestamp>/
    ├── InspectionData.json
    └── images/
```

---

## 🎥 Demo dengan Video Lokal

Aplikasi dapat diuji tanpa koneksi CCTV maupun backend.

Siapkan folder video:

```bash
mkdir -p videos
```

Salin video pengujian ke folder tersebut, kemudian jalankan:

```bash
python3 main.py --video videos/contoh.mp4 --dry-run
```

Fitur demo video:

- Video digunakan untuk halaman Verifikasi dan Monitoring.
- Video diputar sesuai kecepatan aslinya.
- Video diulang dari awal ketika selesai.
- Frame dapat dilewati jika pemrosesan lebih lambat dari kecepatan video.
- Hasil upload disimpan secara lokal melalui dry-run.

Untuk pengujian UI tanpa model AI:

```bash
python3 main.py --demo
```

---

## 📹 Integrasi CCTV melalui ONVIF

Aplikasi mendukung konfigurasi kamera menggunakan protokol ONVIF.

Atur konfigurasi di `config.py`:

```python
CAMERA_SOURCE = "onvif"
POSTURE_SOURCE = "onvif"
```

Konfigurasi koneksi kamera:

```python
ONVIF_IP = "192.168.1.32"
ONVIF_PORT = 10000

ONVIF_USER = "username"
ONVIF_PASS = "password"

ONVIF_PROFILE = "auto"
ONVIF_PREFER_WIDTH = 1280
```

Alternatif, kredensial dapat disimpan melalui environment variable:

```bash
export PERTAMINA_CCTV_USER="username"
export PERTAMINA_CCTV_PASS="password"
```

### Melihat profil kamera

Install dependency:

```bash
pip3 install onvif-zeep
```

Jalankan:

```bash
python3 tools/onvif_profiles.py
```

Script akan menampilkan profil kamera dan URL streaming yang tersedia.

Parameter `ONVIF_PROFILE` mendukung:

- `auto`: memilih profil berdasarkan resolusi preferensi.
- Nomor profil.
- Potongan nama profil.

Jika kamera menggunakan H.265, pastikan konfigurasi decoder mendukung codec tersebut.

---

## 🖥️ Deployment ke NVIDIA Jetson Nano 4GB

Aplikasi dirancang untuk berjalan pada Jetson Nano 4GB dengan JetPack 4.

### Konfigurasi yang direkomendasikan

| Komponen | Rekomendasi |
|---|---|
| Hardware | NVIDIA Jetson Nano 4GB |
| JetPack | 4.6.x |
| Python | 3.6 |
| Qt | 5.9.x |
| Inference | TensorRT |
| Model | YOLOv8n-Pose |
| Input resolution | 416 atau 480 |
| Storage | SSD jika tersedia |

### Optimasi performa

1. **Gunakan TensorRT**

   Build model `.engine` langsung di Jetson untuk memanfaatkan GPU NVIDIA.

2. **Gunakan model ringan**

   Mulai dari YOLOv8n-Pose. Hindari model berukuran medium atau large karena keterbatasan RAM.

3. **Kurangi resolusi input**

   Coba ukuran 480 atau 416 jika performa belum mencukupi. Pastikan akurasi deteksi masih sesuai kebutuhan.

4. **Aktifkan mode performa maksimum**

   ```bash
   sudo nvpmodel -m 0
   sudo jetson_clocks
   ```

5. **Tambahkan swap**

   Jetson Nano memiliki RAM 4GB yang digunakan bersama CPU dan GPU. Swap dapat membantu mengurangi risiko kehabisan memori saat build engine dan menjalankan aplikasi.

6. **Gunakan GStreamer untuk RTSP**

   ```python
   RTSP_USE_GSTREAMER = True
   ```

   Gunakan konfigurasi pipeline yang sesuai dengan codec kamera.

7. **Matikan efek shadow UI**

   ```python
   ENABLE_SHADOWS = False
   ```

8. **Sesuaikan garis deteksi tangki**

   ```python
   TANK_LINE = ...
   ```

   Nilai garis harus dikalibrasi berdasarkan sudut dan resolusi CCTV yang digunakan.

---

## 🛠️ Troubleshooting

| Masalah | Kemungkinan penyebab | Solusi |
|---|---|---|
| Model ONNX berjalan di CPU | CUDA provider tidak tersedia | Periksa instalasi ONNX Runtime GPU |
| TensorRT engine gagal dimuat | Engine tidak kompatibel | Build ulang di Jetson target |
| RTSP mengalami delay | Decoder atau buffering | Aktifkan GStreamer dan optimalkan pipeline |
| Deteksi AMT tidak terpicu | Garis tangki tidak sesuai | Kalibrasi `TANK_LINE` |
| UI mengalami lag | Resource Jetson terbatas | Matikan shadow dan kurangi resolusi |
| API mengembalikan 401/403 | API key atau otorisasi salah | Periksa environment variable dan akses API |
| Kamera ONVIF tidak ditemukan | Port, kredensial, atau jaringan | Periksa koneksi dan konfigurasi ONVIF |

### Debug API

Debug API dapat diaktifkan melalui konfigurasi `API_DEBUG`.

Matikan melalui:

```bash
export PERTAMINA_API_DEBUG=0
```

Log disimpan pada:

```text
logs/api_debug.log
```

Informasi yang dicatat meliputi URL, header (API key disamarkan), field multipart, file gambar, status response, dan waktu respons.

---

## 📄 Lisensi

Internal project — Pertamina Patra Niaga.

Penggunaan, distribusi, dan modifikasi mengikuti kebijakan internal perusahaan.