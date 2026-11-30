"""
Worker thread (QThread) -- jalan di BACKGROUND supaya UI tidak freeze.

  CameraWorker  : preview kamera biasa untuk halaman Verifikasi (tanpa AI/ANPR).
  PostureWorker : baca video + panggil Detector (lihat detection/null_detector.py
                  untuk kontraknya), lalu teruskan hasilnya ke halaman Monitoring
                  lewat signal: new_tag_signal / tank_climb_signal / tank_descend_signal.

Worker TIDAK tahu model AI apa yang dipakai -- itu urusan Detector.
Kompatibel Python 3.6 / PyQt5 5.10 (JetPack 4.x).
"""
import os
import re
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

import config
from widgets import onvif_camera
from detection import load_detector


# ---------------------------------------------------------------------------
# Helper video
# ---------------------------------------------------------------------------
def is_live_source(source):
    """True untuk CCTV (RTSP / HTTP, tidak bisa di-seek), False untuk file video."""
    return str(source).lower().startswith(("rtsp://", "http://", "https://", "onvif"))


def _gst_ok():
    """True kalau OpenCV ini dibangun dengan GStreamer (cv2 dari pip biasanya TIDAK)."""
    m = re.search(r"GStreamer:\s+(\w+)", cv2.getBuildInformation())
    return bool(m and m.group(1).upper() == "YES")


def _gst_rtsp_pipeline(url, codec="h264"):
    depay = "rtph265depay ! h265parse" if codec == "h265" else "rtph264depay ! h264parse"
    return (
        'rtspsrc location="{url}" latency={lat} protocols=tcp ! {depay} ! '
        "nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! "
        "videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false"
    ).format(url=url, lat=config.RTSP_LATENCY_MS, depay=depay)


def _open_rtsp_gstreamer(url, codec_first=None):
    """Coba GStreamer (codec dari profil ONVIF dulu, lalu H.264, H.265). Return capture yang SUNGGUH menghasilkan frame, atau None."""
    if not _gst_ok():
        print("[WARN] OpenCV ini dibangun TANPA GStreamer (GStreamer: NO). "
              "Pakai python3-opencv bawaan JetPack. Sementara pakai FFmpeg.")
        return None
    order = [c for c in (codec_first, "h264", "h265") if c]
    for codec in dict.fromkeys(order):            # tanpa duplikat, urutan terjaga
        cap = cv2.VideoCapture(_gst_rtsp_pipeline(url, codec), cv2.CAP_GSTREAMER)
        if cap.isOpened():
            ok, _frame = cap.read()      # pipeline bisa "terbuka" tapi tanpa frame (codec salah)
            if ok:
                print("[INFO] RTSP via GStreamer (%s, decoder hardware) OK" % codec)
                return cap
        cap.release()
        print("[WARN] Pipeline GStreamer %s gagal." % codec)
    return None


def _open_onvif_stream(url, codec_hint):
    """Buka URL RTSP hasil ONVIF: GStreamer (codec sesuai profil) kalau diaktifkan, kalau tidak FFmpeg."""
    if config.RTSP_USE_GSTREAMER:
        cap = _open_rtsp_gstreamer(url, codec_hint or None)
        if cap is not None:
            return cap
        print("[WARN] GStreamer gagal -> pakai FFmpeg.")
    cap = cv2.VideoCapture(url)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


def open_capture(source):
    """Buka cv2.VideoCapture dari CCTV (RTSP / HTTP) atau file video."""
    s = str(source)
    if s.isdigit():
        raise ValueError("webcam (%s) tidak didukung -- isi config.py dengan alamat CCTV "
                         "(rtsp://...) atau path file video" % s)

    codec_hint = None
    if onvif_camera.is_onvif_source(s):
        # alamat RTSP diambil dari kamera lewat ONVIF (profil sesuai config.ONVIF_PROFILE)
        try:
            info = onvif_camera.resolve()
        except Exception as e:
            onvif_camera.invalidate()
            print("[ERROR] ONVIF gagal (%s:%s): %s" % (config.ONVIF_IP, config.ONVIF_PORT, e))
            return cv2.VideoCapture()          # capture kosong (isOpened() False) -> worker menampilkan pesan & reconnect
        s, codec_hint = info["url"], info["codec"]
        cap = _open_onvif_stream(s, codec_hint)
        if not cap.isOpened():
            onvif_camera.invalidate()          # URL mungkin berubah -> tanya ulang kamera di percobaan berikut
        return cap

    low = s.lower()
    if low.startswith("rtsp://") and config.RTSP_USE_GSTREAMER:
        cap = _open_rtsp_gstreamer(s)
        if cap is not None:
            return cap
        print("[WARN] GStreamer gagal -> pakai FFmpeg (RTSP_USE_GSTREAMER diabaikan sampai diperbaiki).")
    if low.startswith(("rtsp://", "http://", "https://")):
        cap = cv2.VideoCapture(s)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # kurangi delay sumber live
        except Exception:
            pass
        return cap

    # file: path relatif dibaca dari folder proyek, bukan dari working directory
    if not os.path.isabs(s):
        s = os.path.join(config.BASE_DIR, s)
    return cv2.VideoCapture(s)


class FPSMeter(object):
    """
    FPS rata-rata dalam jendela WAKTU (default 2 dtk terakhir), digambar di pojok kanan atas frame.
    - jam monotonic (tidak loncat kalau jam sistem/NTP berubah)
    - berbasis waktu, bukan "30 frame terakhir": di Jetson yang lambat (3-5 FPS) 30 frame = 6-10 dtk,
      angkanya telat/ketinggalan; sekarang selalu menunjukkan kecepatan 2 dtk terakhir
    - kalau frame berhenti datang > 1,5 dtk (koneksi putus / macet) -> 0.0, bukan angka lama yang basi
    - ms = rata-rata waktu pemrosesan per frame (opsional, lihat mark_busy)
    """

    def __init__(self, window_sec=2.0):
        self._window = window_sec
        self._stamps = deque()
        self._busy = deque()          # (waktu, durasi proses detik)

    def tick(self):
        now = time.monotonic()
        self._stamps.append(now)
        self._trim(now)

    def mark_busy(self, seconds):
        self._busy.append((time.monotonic(), seconds))

    def _trim(self, now):
        while self._stamps and now - self._stamps[0] > self._window:
            self._stamps.popleft()
        while self._busy and now - self._busy[0][0] > self._window:
            self._busy.popleft()

    @property
    def fps(self):
        now = time.monotonic()
        self._trim(now)
        if len(self._stamps) < 2 or now - self._stamps[-1] > 1.5:
            return 0.0
        span = self._stamps[-1] - self._stamps[0]
        return (len(self._stamps) - 1) / span if span > 0 else 0.0

    @property
    def proc_ms(self):
        if not self._busy:
            return 0.0
        return 1000.0 * sum(d for _t, d in self._busy) / len(self._busy)

    def draw(self, frame):
        draw_fps(frame, self.fps, self.proc_ms)


def draw_fps(frame, fps, proc_ms=0.0):
    """Gambar teks FPS (+ ms proses per frame kalau ada) di pojok kanan atas frame (di tempat)."""
    text = "FPS: %.1f" % fps
    if proc_ms > 0:
        text += " (%d ms)" % int(round(proc_ms))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.putText(frame, text, (frame.shape[1] - tw - 16, 14 + th),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)


class LatestFrameReader(threading.Thread):
    """
    Baca CCTV terus-menerus di thread sendiri; yang disimpan HANYA frame TERBARU (frame lama dibuang).
    Tanpa ini, kalau pemrosesan lebih lambat dari kamera, frame menumpuk di buffer OpenCV -> gambar
    makin tertinggal (delay detik-an) lalu koneksi putus. Decode juga jalan paralel dengan inferensi.
    """

    def __init__(self, cap):
        threading.Thread.__init__(self)
        self.daemon = True
        self.cap = cap
        self._lock = threading.Lock()
        self._frame, self._seq, self._last_ok = None, 0, time.monotonic()
        self._run = True

    def run(self):
        while self._run:
            ok, frame = self.cap.read()
            with self._lock:
                if ok and frame is not None:
                    self._frame, self._seq, self._last_ok = frame, self._seq + 1, time.monotonic()
            if not ok:
                time.sleep(0.05)

    def get(self, last_seq):
        """(frame_baru atau None, seq, detik sejak frame valid terakhir)"""
        with self._lock:
            age = time.monotonic() - self._last_ok
            if self._seq == last_seq:
                return None, last_seq, age
            return self._frame, self._seq, age

    def stop(self):
        self._run = False

    def stop_and_join(self, timeout=4.0):
        """Hentikan & TUNGGU thread selesai. True kalau aman untuk cap.release().
        cap.release() saat thread lain masih di dalam cap.read() = SEGMENTATION FAULT."""
        self._run = False
        self.join(timeout)
        return not self.is_alive()


# ---------------------------------------------------------------------------
# Basis worker: buka sumber, baca frame, reconnect / ulang file
# ---------------------------------------------------------------------------
class _VideoThread(QThread):
    error_signal = pyqtSignal(str)   # pesan untuk ditampilkan di label video

    def __init__(self, source, name):
        QThread.__init__(self)
        self._run_flag = True
        self.source = source
        self.name = name
        self.is_live = is_live_source(source)

    # --- hook untuk subclass ---
    def on_start(self, cap):
        pass

    def handle_frame(self, frame, frame_no):
        raise NotImplementedError

    def on_stop(self):
        pass

    # ---
    def _sleep(self, seconds):
        """Tidur terputus-putus supaya stop() tidak harus menunggu lama."""
        end = time.time() + seconds
        while self._run_flag:
            remaining = end - time.time()
            if remaining <= 0:
                break
            time.sleep(min(0.05, remaining))

    def run(self):
        try:
            cap = open_capture(self.source)
        except ValueError as e:
            msg = "%s: %s" % (self.name, e)
            print("[ERROR] " + msg)
            self.error_signal.emit(msg)
            return
        if not cap.isOpened():
            msg = "%s: tidak bisa membuka '%s' (cek alamat CCTV / path file)" % (self.name, self.source)
            print("[ERROR] " + msg)
            self.error_signal.emit(msg)
            return

        try:
            self.on_start(cap)
        except Exception as e:
            msg = "%s gagal start: %s" % (self.name, e)
            print("[ERROR] " + msg)
            self.error_signal.emit(msg)
            cap.release()
            return

        frame_no = 0
        fail_streak = 0
        # FILE video diputar sesuai kecepatan aslinya (bukan secepat mungkin): kalau pemrosesan
        # kebut -> tunggu; kalau lambat (mis. Jetson Nano) -> lewati frame supaya waktu video
        # tetap sama dengan waktu nyata. Dengan begitu durasi (mis. jongkok 5 dtk) benar.
        src_fps = 0.0
        if not self.is_live:
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            if src_fps < 1.0 or src_fps > 120.0:
                src_fps = 25.0
        t_begin = time.time()
        reader = LatestFrameReader(cap) if self.is_live else None   # CCTV: selalu ambil frame TERBARU
        if reader is not None:
            reader.start()
        last_seq = 0
        try:
            while self._run_flag:
                if src_fps:
                    due = t_begin + frame_no / src_fps
                    now_t = time.time()
                    if due > now_t:
                        self._sleep(min(due - now_t, 0.25))
                        continue
                    for _ in range(min(int((now_t - due) * src_fps), 120)):   # ketinggalan -> skip
                        if not cap.grab():
                            break
                        frame_no += 1
                if reader is not None:
                    frame, last_seq, age = reader.get(last_seq)
                    if frame is None:
                        if age > 5.0:      # 5 dtk tanpa frame valid -> sambung ulang
                            print("[WARN] %s: tidak ada frame 5 dtk dari '%s', reconnect..." % (self.name, self.source))
                            if reader.stop_and_join():
                                cap.release()
                            else:
                                print("[WARN] %s: thread baca macet, capture lama tidak dilepas (hindari crash)." % self.name)
                            self._sleep(1.0)
                            if not self._run_flag:
                                break
                            cap = open_capture(self.source)
                            reader = LatestFrameReader(cap)
                            reader.start()
                            last_seq = 0
                        else:
                            time.sleep(0.005)
                        continue
                    ok = True
                else:
                    ok, frame = cap.read()
                if not ok or frame is None:
                    fail_streak += 1
                    if self.is_live:
                        print("[WARN] %s: koneksi ke '%s' putus, reconnect..." % (self.name, self.source))
                        cap.release()
                        self._sleep(2.0)
                        if self._run_flag:
                            cap = open_capture(self.source)
                    elif fail_streak > 2:
                        msg = "%s: gagal membaca file '%s'" % (self.name, self.source)
                        print("[ERROR] " + msg)
                        self.error_signal.emit(msg)
                        break
                    else:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)   # video pendek -> ulang dari awal
                        frame_no = 0
                        t_begin = time.time()
                    continue

                fail_streak = 0
                frame_no += 1
                self.handle_frame(frame, frame_no)
                time.sleep(0.001)   # cukup memberi giliran thread lain (dulu 10 ms -> menahan FPS)
        finally:
            if reader is None or reader.stop_and_join():
                cap.release()
            else:
                print("[WARN] %s: thread baca macet saat berhenti, capture tidak dilepas (hindari crash)." % self.name)
            try:
                self.on_stop()
            except Exception as e:
                print("[WARN] %s on_stop: %s" % (self.name, e))

    def stop(self):
        self._run_flag = False
        self.wait()


# ---------------------------------------------------------------------------
# Halaman Verifikasi: preview kamera + frame bersih untuk foto plat
# ---------------------------------------------------------------------------
class CameraWorker(_VideoThread):
    frame_signal = pyqtSignal(np.ndarray)   # frame bersih (tanpa overlay) -- UI yang menggambar FPS

    def __init__(self, source=None):
        _VideoThread.__init__(self, config.CAMERA_SOURCE if source is None else source, "Kamera")
        self._fps = FPSMeter()

    def handle_frame(self, frame, frame_no):
        self._fps.tick()
        self.frame_signal.emit(frame)

    @property
    def fps(self):
        return self._fps.fps


# ---------------------------------------------------------------------------
# Halaman Monitoring: video + Detector
# ---------------------------------------------------------------------------
class PostureWorker(_VideoThread):
    frame_signal = pyqtSignal(np.ndarray)
    new_tag_signal = pyqtSignal(dict)
    tank_climb_signal = pyqtSignal(dict)     # AMT NAIK ke atas tangki
    tank_descend_signal = pyqtSignal(dict)   # AMT TURUN dari tangki

    def __init__(self, current_plate="TANPA_PLAT", source=None):
        _VideoThread.__init__(self, config.POSTURE_SOURCE if source is None else source, "Deteksi")
        self.current_plate = current_plate or "TANPA_PLAT"
        self.detector = None
        self.last_frame = None        # frame bersih terakhir -- dipakai main.py untuk foto GateOut
        self._detector_ok = True
        self._fps = FPSMeter()
        self._src_fps = 25.0
        self._emit_by_type = {
            "tag": self.new_tag_signal,
            "climb": self.tank_climb_signal,
            "descend": self.tank_descend_signal,
        }

    def set_plate_number(self, plate_number):
        self.current_plate = plate_number if plate_number else "TANPA_PLAT"

    # Detector dibuat DI DALAM thread ini (bukan di __init__) -- memuat model itu
    # berat, dan konteks CUDA/TensorRT harus dipakai di thread yang membuatnya.
    def on_start(self, cap):
        self._src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        os.makedirs(config.CAPTURED_TAGS_DIR, exist_ok=True)
        self.detector = load_detector(config.DETECTOR_MODULE, config.CAPTURED_TAGS_DIR)

    def on_stop(self):
        if self.detector is not None:
            self.detector.close()

    def handle_frame(self, frame, frame_no):
        self.last_frame = frame
        # jam untuk deteksi berbasis waktu: live -> monotonic, file -> waktu di dalam video
        t_clock = time.monotonic() if self.is_live else frame_no / self._src_fps

        annotated = frame
        if self._detector_ok:
            try:
                t_proc = time.monotonic()
                out, events = self.detector.process(frame, time.time(), t_clock, self.current_plate)
                self._fps.mark_busy(time.monotonic() - t_proc)
                if out is not None:
                    annotated = out
                for ev in events or []:
                    self._dispatch(ev, t_clock)
            except Exception as e:
                # jangan matikan video kalau detector error -- tampilkan saja video mentah
                print("[ERROR] Detector error, dimatikan sampai Reset: %s" % e)
                self._detector_ok = False
                self.error_signal.emit("Detector error: %s" % e)

        if annotated is frame:
            annotated = frame.copy()
        self._fps.tick()
        self._fps.draw(annotated)
        self.frame_signal.emit(annotated)

    def _dispatch(self, event, t_clock):
        ev = dict(event)
        kind = ev.pop("type", None)
        signal = self._emit_by_type.get(kind)
        if signal is None:
            print("[WARN] Event dengan type tidak dikenal diabaikan: %r" % (kind,))
            return
        ev.setdefault("time", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        ev["plate"] = self.current_plate
        if not self.is_live and kind in ("climb", "descend"):
            ev.setdefault("video_time", "%02d:%02d" % (int(t_clock // 60), int(t_clock % 60)))
        signal.emit(ev)
