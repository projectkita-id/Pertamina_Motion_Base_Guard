"""
Ukur kecepatan model pose di perangkat ini (jalankan DI Jetson Nano Anda).

    python3 tools/benchmark_engine.py                       # pakai POSE_MODEL_PATH di config.py
    python3 tools/benchmark_engine.py models/yolov8n-pose.engine   # bandingkan .onnx vs .engine
    python3 tools/benchmark_engine.py models/x.onnx videos/contoh.mp4   # frame nyata dari video Anda

Cetak provider yang dipakai (harus CUDAExecutionProvider / TensorRT kalau mau pakai GPU), ukuran input,
dan rata-rata ms / FPS untuk inferensi saja (belum termasuk baca video & UI).
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

import config
from detection.pose_engine import load_pose_engine

model = sys.argv[1] if len(sys.argv) > 1 else config.POSE_MODEL_PATH
frame = None
if len(sys.argv) > 2:
    cap = cv2.VideoCapture(sys.argv[2])
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit("Tidak bisa membaca video: %s" % sys.argv[2])
if frame is None:
    frame = (np.random.rand(720, 1280, 3) * 255).astype(np.uint8)

engine = load_pose_engine(model, imgsz=config.POSE_INPUT_SIZE, conf=config.POSE_CONFIDENCE,
                    use_gpu=config.POSE_USE_GPU)
print("Input model: %dx%d | frame: %dx%d" % (engine.imgsz, engine.imgsz, frame.shape[1], frame.shape[0]))

for _ in range(3):                      # pemanasan (kompilasi kernel CUDA, dsb)
    engine.infer(frame)
n = 30
t0 = time.time()
for _ in range(n):
    boxes = engine.infer(frame)[0]
dt = (time.time() - t0) / n
print("Rata-rata %.0f ms / frame  =  %.1f FPS  (orang terdeteksi di frame ini: %d)" % (dt * 1000, 1 / dt, len(boxes)))
if engine.providers[0] not in ("CUDAExecutionProvider", "TensorRT"):
    print("PERINGATAN: GPU tidak dipakai (provider: %s). Pasang onnxruntime-gpu, atau pakai .engine (TensorRT)." % engine.providers[0])
if 1 / dt < 3:
    print("Di bawah 3 FPS: logika dwell-time (naik tangki, GAP_TOL 0,7 dtk) bisa meleset. "
          "Export ulang dengan imgsz lebih kecil (480 / 416) atau coba FP16.")

engine.close()
