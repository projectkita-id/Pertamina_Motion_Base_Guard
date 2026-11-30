"""
Export model YOLOv8-pose ke ONNX. Jalankan di PC/laptop (Python >= 3.8, pip install ultralytics),
BUKAN di Jetson Python 3.6.

    python3 tools/export_pose_onnx.py yolov8n-pose.pt            # -> yolov8n-pose.onnx
    python3 tools/export_pose_onnx.py yolov8s-pose.pt 640

Lalu salin file .onnx ke folder models/ proyek Jetson dan isi POSE_MODEL_PATH di config.py.
Opset 12 dipilih supaya terbaca oleh ONNX Runtime versi lama yang tersedia untuk Python 3.6.
Jetson umumnya tidak kuat menjalankan yolov8m -- mulai dari n (nano) atau s (small).
"""
import sys

from ultralytics import YOLO

weights = sys.argv[1] if len(sys.argv) > 1 else "yolov8n-pose.pt"
imgsz = int(sys.argv[2]) if len(sys.argv) > 2 else 640
path = YOLO(weights).export(format="onnx", imgsz=imgsz, opset=12, simplify=True, dynamic=False)

# ONNX Runtime lama (yang tersedia untuk JetPack 4 / Python 3.6) menolak model dengan IR version > 8
# ("Unsupported model IR version"). Export baru kadang menyimpan IR 9/10 -- turunkan ke 8.
try:
    import onnx
    model = onnx.load(path)
    if model.ir_version > 8:
        model.ir_version = 8
        onnx.save(model, path)
        print("ir_version diturunkan ke 8 agar terbaca ONNX Runtime lama")
except ImportError:
    print("(paket 'onnx' tidak ada -- lewati pengecekan IR version)")
print("Selesai:", path)
