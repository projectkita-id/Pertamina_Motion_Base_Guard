"""
config.py -- pengaturan yang biasa diubah, dikumpulkan di satu tempat.
Kompatibel Python 3.6 (JetPack 4.x).
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- sumber video (HANYA CCTV atau file video) --------------------------
# Isi dengan SALAH SATU:
#   "rtsp://user:password@192.168.1.64:554/Streaming/Channels/101"   -> CCTV IP (RTSP)
#   "http://192.168.1.64:8080/video"                                 -> CCTV/MJPEG lewat HTTP
#   "videos/contoh.mp4"                                              -> file rekaman (diulang dari awal,
#                                                                       diputar sesuai kecepatan aslinya)
# Webcam (angka 0, 1, ...) TIDAK didukung.
#
# Kamera di halaman VERIFIKASI (preview + foto plat). Plat diketik manual operator.
CAMERA_SOURCE = "onvif"       # "onvif" = alamat RTSP diambil dari kamera lewat ONVIF (lihat blok ONVIF di bawah)

# Kamera di halaman MONITORING (dipakai oleh detector, lihat DETECTOR_MODULE).
# Boleh sama dengan CAMERA_SOURCE kalau hanya ada satu CCTV.
POSTURE_SOURCE = "onvif"

# Di Jetson, RTSP lewat cv2.VideoCapture(url) biasa sering lambat / delay.
# True = RTSP dibuka lewat pipeline GStreamer + decoder hardware NVIDIA
# (butuh OpenCV build dengan GStreamer -- bawaan JetPack 4 sudah ada; khusus H.264).
RTSP_USE_GSTREAMER = False

# ---- CCTV lewat ONVIF (dipakai kalau CAMERA_SOURCE / POSTURE_SOURCE = "onvif") -----------------
# Aplikasi bertanya ke kamera lewat ONVIF, memilih profil, lalu membuka URL RTSP-nya.
# Lihat semua profil kamera:  python3 tools/onvif_profiles.py      (butuh: pip3 install onvif-zeep)
ONVIF_IP = "192.168.1.32"
ONVIF_PORT = 10000
ONVIF_USER = os.environ.get("PERTAMINA_CCTV_USER", "admin")
ONVIF_PASS = os.environ.get("PERTAMINA_CCTV_PASS", "12345")
# Profil: "auto" (paling dekat ONVIF_PREFER_WIDTH -- disarankan, stream lebih ringan untuk Nano),
#         nomor profil (0, 1, 2, ...) atau potongan nama profil ("sub", "main").
ONVIF_PROFILE = "auto"
ONVIF_PREFER_WIDTH = 1280
ONVIF_FORCE_HOST = True      # ganti host di URL RTSP dengan ONVIF_IP (kamera kadang melapor IP yang salah)
RTSP_LATENCY_MS = 200

# ---- upload ke backend (REST API) ----------------------------------------
API_URL = "http://192.168.1.6:5136/api/VehicleInspections/upload"
# API key dibaca dari environment variable supaya tidak ikut tersimpan di kode/git:
#     export PERTAMINA_API_KEY="isi-key-anda"
API_KEY = os.environ.get("PERTAMINA_API_KEY", "").strip()
API_TIMEOUT = 30            # detik

# Debug API: cetak ke terminal + simpan ke logs/api_debug.log -- URL, header (x-api-key disamarkan,
# Content-Type multipart + boundary), field form, daftar file (nama & ukuran), lalu status/header/isi
# jawaban server, waktu respons, dan penyebab kalau gagal (koneksi, timeout, 401/403, dll).
# Matikan dengan:  export PERTAMINA_API_DEBUG=0
API_DEBUG = os.environ.get("PERTAMINA_API_DEBUG", "1") != "0"
API_DEBUG_LOG = os.path.join(BASE_DIR, "logs", "api_debug.log")

IMAGE_MAX_DIMENSION = 1280  # px, sisi terpanjang gambar yang dikirim (None = ukuran asli)
IMAGE_QUALITY = 80          # kualitas JPEG 0-100

# True = JANGAN kirim ke server: payload JSON + gambar disimpan ke folder dry_run/<waktu>/ lalu
# dianggap berhasil. Untuk demo tanpa backend (atau jalankan: python3 main.py --dry-run).
DRY_RUN = False

# Foto plat yang diambil saat tombol Verifikasi (halaman Verifikasi) ditekan dikirim sebagai
# aktivitas "GateIn". (GateOut = foto kamera Monitoring saat tombol Verifikasi di halaman
# Monitoring ditekan -- selalu dikirim.) Set False kalau backend tidak menginginkan GateIn.
SEND_PLATE_AS_GATEIN = True

# ---- detector ------------------------------------------------------------
# Modul (di folder detection/) yang berisi class `Detector`. Lihat
# detection/null_detector.py untuk kontrak lengkapnya.
#   "detection.amt_detector"  -> detector asli: postur, tag (Dry Check + Installed ROI), AMT naik/turun
#   "detection.null_detector" -> tidak mendeteksi apa-apa (cuma tampilkan video)
#   "detection.demo_detector" -> event palsu untuk uji coba UI (juga: python main.py --demo)
#   "detection.engine_anda"   -> detector buatan Anda sendiri
DETECTOR_MODULE = "detection.amt_detector"

# ---- model pose untuk detection.amt_detector ------------------------------
# YOLOv8-pose, dua format (dipilih otomatis dari ekstensi file):
#   models/yolov8n-pose.onnx    -> ONNX Runtime   (tools/export_pose_onnx.py, dijalankan di PC)
#   models/yolov8n-pose.engine  -> TensorRT       (tools/build_engine.sh, dijalankan di JETSON; biasanya paling cepat)
POSE_MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov8n-pose.onnx")
POSE_INPUT_SIZE = 640       # dipakai kalau model ber-input dinamis; model ber-ukuran tetap memakai ukurannya
POSE_CONFIDENCE = 0.25      # skor minimum deteksi orang
POSE_USE_GPU = True         # pakai CUDAExecutionProvider kalau onnxruntime-gpu terpasang

# ---- penjaga memori (widgets/memory_guard.py) -----------------------------
# RAM Nano 4 GB dipakai bersama GPU. Di bawah MEM_WARN_MB -> bersihkan memori; di bawah MEM_CRIT_MB selama
# MEM_CRIT_STRIKES pemeriksaan berturut-turut -> deteksi dihentikan supaya perangkat tidak hang.
MEM_WARN_MB = 450
MEM_CRIT_MB = 200
SWAP_CRIT_PCT = 85
MEM_CRIT_STRIKES = 3
MEM_CHECK_MS = 2000

# ---- folder penyimpanan sementara ----------------------------------------
# (relatif terhadap folder proyek). Dihapus otomatis setelah upload sukses.
CAPTURED_PLATES_DIR = os.path.join(BASE_DIR, "captured_plates")
CAPTURED_TAGS_DIR = os.path.join(BASE_DIR, "captured_tags")

# ---- jendela -------------------------------------------------------------
MIN_WIDTH = 800
MIN_HEIGHT = 480
