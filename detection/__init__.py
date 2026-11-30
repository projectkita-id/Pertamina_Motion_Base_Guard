"""
Detector yang bisa dipasang-lepas.

UI & worker (widgets/workers.py) tidak tahu-menahu soal model AI -- mereka
cuma memanggil Detector.process() tiap frame. Untuk memasang engine Anda
sendiri (TensorRT, jetson-inference, trt_pose, dll.), buat file baru di
folder ini dengan class `Detector` (tiru detection/null_detector.py), lalu
isi DETECTOR_MODULE di config.py.
"""
import importlib


def preload_detector(module_name):
    """Kalau modul punya preload() (memuat model berat), panggil. Aman dipanggil dari thread latar."""
    module = importlib.import_module(module_name)
    fn = getattr(module, "preload", None)
    if fn is not None:
        fn()


def shutdown_detector(module_name):
    module = importlib.import_module(module_name)
    fn = getattr(module, "shutdown", None)
    if fn is not None:
        fn()


def load_detector(module_name, save_dir):
    """Import `module_name` lalu buat instance `Detector(save_dir=...)`."""
    module = importlib.import_module(module_name)
    return module.Detector(save_dir=save_dir)
