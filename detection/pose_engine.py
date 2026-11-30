"""
pose_engine.py -- pengganti `ultralytics.YOLO(...).track(...)` yang TIDAK jalan di Python 3.6.

  PoseEngine         : model YOLOv8-pose hasil export ONNX (.onnx) lewat ONNX Runtime
                       (CUDA kalau tersedia, kalau tidak CPU).
  TensorRTPoseEngine : model TensorRT (.engine) -- biasanya paling cepat di Jetson.
  load_pose_engine() : pilih otomatis dari ekstensi file (.onnx / .engine).
  Pre/post-processing (letterbox, decode, NMS) ditulis dengan numpy dan dipakai bersama.
  SimpleTracker  : pelacak orang sederhana (cocokkan kotak antar frame dengan IoU) sebagai
                   pengganti ByteTrack. Cukup untuk logika pemasangan tag / naik tangki
                   karena yang dibutuhkan hanya ID yang stabil selama beberapa detik.

Cara membuat model:
  1. (di PC)     python3 tools/export_pose_onnx.py yolov8n-pose.pt     -> .onnx
  2. (di JETSON) bash tools/build_engine.sh models/yolov8n-pose.onnx   -> .engine
     File .engine HANYA berlaku untuk versi TensorRT + GPU tempat ia dibuat, jadi harus dibuat
     di Jetson yang akan memakainya (engine dari PC tidak bisa dipakai di Nano).
lalu isi POSE_MODEL_PATH di config.py.
"""
import os
import threading

import cv2
import numpy as np

NUM_KPTS = 17


def _nms(boxes, scores, iou_thresh):
    """NMS numpy. boxes: (N,4) xyxy. Return index yang dipertahankan."""
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-9)
        order = rest[iou <= iou_thresh]
    return np.array(keep, dtype=np.int64)


def decode_yolov8_pose(output, conf_thresh, iou_thresh, scale, pad_x, pad_y, frame_w, frame_h):
    """
    Output mentah YOLOv8-pose -> (boxes (N,4) xyxy, scores (N,), kpts (N,17,2), kconf (N,17))
    dalam koordinat frame ASLI. `output` berbentuk (1, 56, A) atau (1, A, 56):
    4 nilai kotak (cx,cy,w,h) + 1 skor "person" + 17 x (x, y, conf).
    """
    pred = np.asarray(output)[0]
    if pred.shape[0] == 4 + 1 + NUM_KPTS * 3:        # (56, A) -> (A, 56)
        pred = pred.T
    pred = pred[pred[:, 4] >= conf_thresh]
    if pred.shape[0] == 0:
        return (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                np.zeros((0, NUM_KPTS, 2), np.float32), np.zeros((0, NUM_KPTS), np.float32))

    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    scores = pred[:, 4]
    keep = _nms(boxes, scores, iou_thresh)
    boxes, scores, pred = boxes[keep], scores[keep], pred[keep]

    kp = pred[:, 5:].reshape(-1, NUM_KPTS, 3)
    boxes = boxes.copy()
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_x) / scale, 0, frame_w - 1)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_y) / scale, 0, frame_h - 1)
    kpts = np.empty((kp.shape[0], NUM_KPTS, 2), np.float32)
    kpts[:, :, 0] = (kp[:, :, 0] - pad_x) / scale
    kpts[:, :, 1] = (kp[:, :, 1] - pad_y) / scale
    return boxes.astype(np.float32), scores.astype(np.float32), kpts, kp[:, :, 2].astype(np.float32)


def letterbox_blob(frame, s, dtype):
    """frame BGR -> (blob NCHW RGB 0..1 ber-dtype, scale, pad_x, pad_y) untuk input model s x s."""
    fh, fw = frame.shape[:2]
    scale = min(s / float(fh), s / float(fw))
    nw, nh = int(round(fw * scale)), int(round(fh * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (s - nw) // 2, (s - nh) // 2
    canvas = np.full((s, s, 3), 114, np.uint8)
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None]            # BGR->RGB, HWC->NCHW
    blob = np.ascontiguousarray(blob, dtype=dtype) / dtype(255.0)
    return blob, scale, pad_x, pad_y


def _check_exists(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Model pose tidak ditemukan: %s\n"
            "Buat dulu: tools/export_pose_onnx.py (di PC) lalu tools/build_engine.sh (di Jetson, untuk .engine), "
            "dan isi POSE_MODEL_PATH di config.py." % model_path)


class PoseEngine(object):
    def __init__(self, model_path, imgsz=640, conf=0.25, iou=0.7, use_gpu=True):
        _check_exists(model_path)
        import onnxruntime as ort   # import di sini supaya modul ini bisa di-import tanpa ORT

        providers = []
        if use_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.providers = self.session.get_providers()
        print("[INFO] PoseEngine: %s | provider: %s" % (os.path.basename(model_path), self.providers[0]))

        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.dtype = np.float16 if "float16" in inp.type else np.float32
        h = inp.shape[2]
        self.imgsz = int(h) if isinstance(h, int) else int(imgsz)   # model ber-ukuran tetap menang
        self.conf = conf
        self.iou = iou

    def infer(self, frame):
        """frame BGR -> (boxes xyxy, scores, kpts (N,17,2), kconf (N,17)) di koordinat frame."""
        fh, fw = frame.shape[:2]
        blob, scale, pad_x, pad_y = letterbox_blob(frame, self.imgsz, self.dtype)
        out = self.session.run(None, {self.input_name: blob})[0]
        return decode_yolov8_pose(out, self.conf, self.iou, scale, pad_x, pad_y, fw, fh)

    def close(self):
        pass


class TensorRTPoseEngine(object):
    """
    Menjalankan file .engine (TensorRT 8.x API berbasis binding-index -- JetPack 4.6 = TensorRT 8.2)
    memakai PyCUDA. Hanya engine ber-ukuran TETAP (tanpa dynamic shape).

    Engine bisa DIMUAT SEKALI (mis. saat aplikasi start, di thread latar) lalu dipakai dari thread lain:
    context CUDA dilepas dari thread pembuatnya setelah __init__, dan infer()/close() memasangnya
    (push/pop) hanya selama dipakai. Akses diserialkan dengan lock.
    """

    def __init__(self, engine_path, imgsz=640, conf=0.25, iou=0.7, use_gpu=True):
        _check_exists(engine_path)
        import tensorrt as trt
        import pycuda.driver as cuda

        self._cuda = cuda
        cuda.init()
        self._ctx = cuda.Device(0).make_context()
        try:
            logger = trt.Logger(trt.Logger.WARNING)
            with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
                self.engine = runtime.deserialize_cuda_engine(f.read())
            if self.engine is None:
                raise RuntimeError(
                    "Gagal membaca %s. Engine harus dibuat di perangkat ini dengan versi TensorRT yang sama "
                    "(jalankan tools/build_engine.sh di Jetson)." % engine_path)
            self.context = self.engine.create_execution_context()

            self.stream = cuda.Stream()
            self._allocs = []                 # semua alokasi GPU/host -- dilepas manual di close()
            self.bindings = []
            self._host_out = self._dev_out = self._out_shape = None
            self._dev_in = None
            for i in range(self.engine.num_bindings):
                shape = tuple(self.engine.get_binding_shape(i))
                if any(d < 0 for d in shape):
                    raise RuntimeError("Engine dynamic-shape tidak didukung (binding %d: %s). "
                                       "Build ulang dari ONNX ber-ukuran tetap." % (i, shape))
                dtype = np.dtype(trt.nptype(self.engine.get_binding_dtype(i)))
                nbytes = int(np.prod(shape)) * dtype.itemsize
                dev = cuda.mem_alloc(nbytes)
                self._allocs.append(dev)
                self.bindings.append(int(dev))
                if self.engine.binding_is_input(i):
                    self._dev_in, self._in_dtype, self._in_shape = dev, dtype, shape
                elif self._host_out is None:          # output pertama = prediksi
                    self._dev_out, self._out_shape = dev, shape
                    self._host_out = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
                    self._allocs.append(self._host_out.base)
        except Exception:
            self._ctx.pop()
            raise

        self.imgsz = int(self._in_shape[2])
        self.conf = conf
        self.iou = iou
        self.providers = ["TensorRT"]
        self._lock = threading.Lock()
        print("[INFO] TensorRTPoseEngine: %s | input %s | output %s"
              % (os.path.basename(engine_path), self._in_shape, self._out_shape))
        self._ctx.pop()          # lepas dari thread ini; infer()/close() akan push lagi saat dipakai

    def infer(self, frame):
        cuda = self._cuda
        fh, fw = frame.shape[:2]
        blob, scale, pad_x, pad_y = letterbox_blob(frame, self.imgsz, self._in_dtype.type)
        with self._lock:
            self._ctx.push()
            try:
                cuda.memcpy_htod_async(self._dev_in, np.ascontiguousarray(blob), self.stream)
                self.context.execute_async_v2(self.bindings, self.stream.handle)
                cuda.memcpy_dtoh_async(self._host_out, self._dev_out, self.stream)
                self.stream.synchronize()
                out = np.array(self._host_out, dtype=np.float32).reshape(self._out_shape)
            finally:
                self._ctx.pop()
        return decode_yolov8_pose(out, self.conf, self.iou, scale, pad_x, pad_y, fw, fh)

    def close(self):
        """
        Lepas semuanya dengan URUTAN BENAR (panggil dari thread yang sama dengan pembuatnya).
        Objek TensorRT & memori GPU harus dibebaskan SELAGI context masih aktif; kalau context di-pop
        dulu lalu objeknya di-GC belakangan -> "invalid context" / SEGMENTATION FAULT.
        """
        if getattr(self, "_ctx", None) is None:
            return
        self._ctx.push()          # context sedang lepas dari thread mana pun -> pasang dulu agar bisa dibebaskan
        try:
            self.stream.synchronize()
        except Exception:
            pass
        self.context = None                       # execution context TensorRT
        self.engine = None
        for a in getattr(self, "_allocs", []):
            try:
                a.free()
            except Exception:
                pass
        self._allocs = []
        self._host_out = self._dev_in = self._dev_out = self.stream = None
        import gc
        gc.collect()
        try:
            self._ctx.pop()
            self._ctx.detach()
        except Exception:
            pass
        finally:
            self._ctx = None


def load_pose_engine(model_path, imgsz=640, conf=0.25, iou=0.7, use_gpu=True):
    """.engine -> TensorRT, selain itu (.onnx) -> ONNX Runtime."""
    if str(model_path).lower().endswith((".engine", ".trt", ".plan")):
        return TensorRTPoseEngine(model_path, imgsz, conf, iou, use_gpu)
    return PoseEngine(model_path, imgsz, conf, iou, use_gpu)


# ---------------------------------------------------------------------------
def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class SimpleTracker(object):
    """
    Pelacak IoU greedy. update(boxes, t) -> list ID (int) sejajar dengan `boxes`.
    Track yang tidak terlihat > max_age detik dibuang (ID-nya tidak dipakai lagi).
    Tahap 2: deteksi yang tersisa dicocokkan ke track yang baru hilang lewat jarak pusat kotak
    (kotak orang yang jongkok berubah bentuk cepat, IoU-nya bisa kecil walau orangnya sama).
    """

    def __init__(self, iou_thresh=0.2, max_age=3.0, center_gate=0.75, center_max_age=1.0):
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.center_gate = center_gate
        self.center_max_age = center_max_age
        self.tracks = {}      # id -> {"box": ndarray(4), "t": waktu terakhir terlihat}
        self.next_id = 1
        self._last_t = None

    def update(self, boxes, t):
        if self._last_t is not None and t < self._last_t - 1e-6:   # waktu mundur -> mulai baru
            self.tracks.clear()
        self._last_t = t
        self.tracks = {k: v for k, v in self.tracks.items() if t - v["t"] <= self.max_age}

        ids = [None] * len(boxes)
        used_t = set()

        pairs = sorted(((_iou(tr["box"], b), tid, di)
                        for tid, tr in self.tracks.items() for di, b in enumerate(boxes)), reverse=True)
        for iou, tid, di in pairs:
            if iou < self.iou_thresh:
                break
            if tid in used_t or ids[di] is not None:
                continue
            ids[di] = tid
            used_t.add(tid)

        for di, b in enumerate(boxes):
            if ids[di] is not None:
                continue
            cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            best, best_d = None, None
            for tid, tr in self.tracks.items():
                if tid in used_t or t - tr["t"] > self.center_max_age:
                    continue
                tb = tr["box"]
                d = np.hypot((tb[0] + tb[2]) / 2.0 - cx, (tb[1] + tb[3]) / 2.0 - cy)
                gate = self.center_gate * max(tb[3] - tb[1], b[3] - b[1])
                if d <= gate and (best_d is None or d < best_d):
                    best, best_d = tid, d
            if best is not None:
                ids[di] = best
                used_t.add(best)

        for di, b in enumerate(boxes):
            if ids[di] is None:
                ids[di] = self.next_id
                self.next_id += 1
            self.tracks[ids[di]] = {"box": np.asarray(b, np.float32), "t": t}
        return ids
