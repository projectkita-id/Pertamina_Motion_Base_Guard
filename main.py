"""
Entry point aplikasi (Python 3.6 / JetPack 4.x).

ALUR SISTEM
  1. App dibuka -> halaman VERIFIKASI. CameraWorker menampilkan preview
     kamera (tanpa ANPR). Operator MENGETIK nomor plat sendiri.
  2. Tombol "Verifikasi" (halaman Verifikasi)
     -> simpan foto plat BERSIH ke captured_plates/ (= foto GateIn),
        hentikan CameraWorker, pindah ke halaman Monitoring dan jalankan
        PostureWorker (Detector) dengan nomor plat tsb.
  3. Tombol "Monitoring" (halaman Verifikasi)
     -> CUMA pindah halaman (tanpa foto plat, tanpa memulai PostureWorker).
  4. Tombol "Kembali" (halaman Monitoring)
     -> balik ke halaman Verifikasi; PostureWorker TETAP jalan.
  5. Tombol "Verifikasi" (halaman Monitoring)
     -> ambil foto GateOut dari kamera Monitoring, lalu upload foto plat + semua tag + waktu naik/turun tangki ke backend
        (widgets/api_client.py, REST API). Kalau berhasil: file lokal dihapus dan aplikasi
        di-reset untuk kendaraan berikutnya.
  6. Tombol "Reset" (halaman Verifikasi)
     -> hentikan semua worker, kosongkan layar, jalankan ulang kamera.

Jalankan:
    python3 main.py            (ada title bar)
    python3 main.py --kiosk    (fullscreen tanpa title bar)
    python3 main.py --demo     (detector palsu untuk uji coba UI)
    python3 main.py --video videos/contoh.mp4   (pakai file video ini untuk Verifikasi DAN Monitoring)
    python3 main.py --dry-run  (jangan kirim ke server; simpan hasil upload ke folder dry_run/)
"""
import os
import sys
from datetime import datetime

import cv2
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QApplication, QMainWindow, QStackedWidget, QMessageBox

# RTSP lewat FFmpeg: TCP (tanpa paket hilang/gambar rusak) + buffer minimal. Harus diset sebelum capture dibuka.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")

import faulthandler
import config
# Saat SEGMENTATION FAULT terjadi, tulis jejak Python (thread mana, baris mana) ke logs/crash.log.
os.makedirs(os.path.join(config.BASE_DIR, "logs"), exist_ok=True)
_crash_log = open(os.path.join(config.BASE_DIR, "logs", "crash.log"), "a")
faulthandler.enable(file=_crash_log, all_threads=True)   # (hanya SATU tujuan yang bisa aktif -- pilih file)

from widgets.page_monitoring import MonitoringPage
from widgets.page_verifikasi import VerifikasiPage
from widgets.memory_guard import MemoryGuard, free_memory
from widgets.workers import CameraWorker, PostureWorker, draw_fps
from widgets import api_client
from detection import preload_detector, shutdown_detector
from widgets.api_client import upload_records

KIOSK_MODE = "--kiosk" in sys.argv or "--fullscreen" in sys.argv
if "--video" in sys.argv:
    _i = sys.argv.index("--video")
    if _i + 1 >= len(sys.argv):
        sys.exit("--video butuh path file, mis.: --video videos/contoh.mp4")
    config.CAMERA_SOURCE = config.POSTURE_SOURCE = sys.argv[_i + 1]
if "--dry-run" in sys.argv:
    config.DRY_RUN = True
if "--demo" in sys.argv:
    config.DETECTOR_MODULE = "detection.demo_detector"

ICON_PATH = os.path.join(config.BASE_DIR, "assets", "app_icon.png")
STYLE_PATH = os.path.join(config.BASE_DIR, "assets", "style.qss")


class ModelPreloader(QThread):
    """Muat model AI di latar belakang saat aplikasi start (UI tetap responsif)."""
    done_signal = pyqtSignal(bool, str)

    def run(self):
        try:
            preload_detector(config.DETECTOR_MODULE)
            self.done_signal.emit(True, "")
        except Exception as e:
            print("[ERROR] Preload model gagal (akan dicoba lagi saat Monitoring dibuka): %s" % e)
            self.done_signal.emit(False, str(e))


class MainWindow(QMainWindow):
    def __init__(self, kiosk=False):
        super().__init__()
        self.setWindowTitle("Monitoring Plat & Postur - Pertamina Patra Niaga")
        self.setWindowIcon(QIcon(ICON_PATH))
        self.setMinimumSize(config.MIN_WIDTH, config.MIN_HEIGHT)

        if kiosk:
            self.setWindowFlags(Qt.FramelessWindowHint)
        else:
            self.resize(1366, 850)

        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)

        self.page_verifikasi = VerifikasiPage(
            on_verified=self.handle_verify,
            on_go_monitoring=self.goto_monitoring_only,
            on_reset=self.handle_reset,
        )
        self.page_monitoring = MonitoringPage(
            on_upload=self.handle_upload,
            on_kembali=self.goto_verifikasi,
            on_plate_corrected=self.handle_plate_corrected,
        )

        self.stack.addWidget(self.page_verifikasi)  # index 0 -- halaman AWAL
        self.stack.addWidget(self.page_monitoring)  # index 1

        self.camera_thread = None
        self.posture_thread = None
        self.last_clean_frame = None
        self.last_captured_plate_path = None
        self.last_captured_plate_time = None  # waktu FOTO plat diambil (beda dgn waktu upload)
        self.last_gate_out_path = None        # foto GateOut (diambil saat Verifikasi di Monitoring ditekan)
        self.last_gate_out_time = None

        self._pending_cam = None       # frame terbaru dari kamera (belum digambar)
        self._pending_post = None      # frame terbaru dari PostureWorker
        self._render_timer = QTimer(self)
        self._render_timer.timeout.connect(self._render_pending)
        self._render_timer.start(66)   # gambar maks ~15 FPS; frame yang menumpuk dibuang (UI tidak macet)

        self.preloader = ModelPreloader()
        self.preloader.start()                     # model dimuat sekarang, bukan saat Monitoring dibuka

        self.mem_guard = MemoryGuard(self)         # pantau RAM -- cegah freeze karena kehabisan memori
        self.mem_guard.warn_signal.connect(self._on_mem_warn)
        self.mem_guard.critical_signal.connect(self._on_mem_critical)

        self.start_camera_thread()

    # ------------------------------------------------------------------
    # PENJAGA MEMORI
    # ------------------------------------------------------------------
    def _on_mem_warn(self, _msg):
        # buang frame yang menunggu digambar (masing-masing beberapa MB di 1080p) + bersihkan memori
        self._pending_cam = None
        self._pending_post = None
        free_memory()

    def _on_mem_critical(self, msg):
        """RAM nyaris habis: hentikan deteksi (melepas memori TensorRT/CUDA) SEBELUM sistem membeku.
        Daftar tag yang sudah tertangkap tetap ada & masih bisa diupload (tombol Verifikasi)."""
        self._pending_cam = None
        self._pending_post = None
        if self.posture_thread is not None and self.posture_thread.isRunning():
            self.posture_thread.stop()
        if self.camera_thread is not None and self.camera_thread.isRunning():
            self.camera_thread.stop()
        free_memory()
        self.page_monitoring.show_error("Deteksi dihentikan: RAM hampir habis.\nTekan Verifikasi untuk upload data "
                                        "yang sudah tertangkap, lalu Reset.")
        box = QMessageBox(QMessageBox.Warning, "Memori hampir habis",
                          msg + "\n\nData tag yang sudah tertangkap TIDAK hilang: tekan 'Verifikasi' untuk "
                                "mengupload, lalu 'Reset' untuk memulai ulang.", QMessageBox.Ok, self)
        box.setWindowModality(Qt.NonModal)
        box.show()

    # ------------------------------------------------------------------
    # NAVIGASI
    # ------------------------------------------------------------------
    def goto_verifikasi(self):
        """Tombol 'Kembali' di halaman Monitoring -- PostureWorker TETAP jalan."""
        self.stack.setCurrentWidget(self.page_verifikasi)

    def goto_monitoring_only(self):
        """Tombol 'Monitoring' di halaman Verifikasi -- CUMA pindah halaman."""
        self.stack.setCurrentWidget(self.page_monitoring)

    def handle_verify(self, plate_text):
        """Tombol 'Verifikasi' di halaman Verifikasi -- simpan foto plat lalu pindah."""
        plate = plate_text.strip() if plate_text else "TANPA_PLAT"

        if self.last_clean_frame is not None:
            os.makedirs(config.CAPTURED_PLATES_DIR, exist_ok=True)
            capture_time = datetime.now()
            filename = "{}_{}.jpg".format(plate, capture_time.strftime("%Y%m%d_%H%M%S"))
            filepath = os.path.join(config.CAPTURED_PLATES_DIR, filename)
            if cv2.imwrite(filepath, self.last_clean_frame):
                self.last_captured_plate_path = filepath
                self.last_captured_plate_time = capture_time
                print("[INFO] Foto plat disimpan: {} (waktu capture: {})".format(filepath, capture_time))
            else:
                print("[WARN] Gagal menyimpan foto plat: {}".format(filepath))

        self.page_monitoring.set_verified_plate(plate)
        self.page_monitoring.set_plate_image_path(
            self.last_captured_plate_path, self.last_captured_plate_time
        )
        self.stop_camera_thread()  # kamera preview tidak dibutuhkan lagi -- hemat resource
        self._ensure_posture_running(plate)
        self.stack.setCurrentWidget(self.page_monitoring)

    def _ensure_posture_running(self, plate):
        if self.posture_thread is not None and self.posture_thread.isRunning():
            self.posture_thread.set_plate_number(plate)
        else:
            self.start_posture_thread(plate)

    def handle_plate_corrected(self, new_plate):
        """Operator mengoreksi plat di halaman Monitoring -> kabari PostureWorker."""
        if self.posture_thread is not None and self.posture_thread.isRunning():
            self.posture_thread.set_plate_number(new_plate)

    # ------------------------------------------------------------------
    # UPLOAD KE DATABASE (tombol 'Verifikasi' di halaman Monitoring)
    # ------------------------------------------------------------------
    def handle_upload(self):
        records = self.page_monitoring.tag_records
        if not records:
            QMessageBox.information(self, "Info", "Belum ada tag yang tertangkap untuk diupload.")
            return

        plate_number = self.page_monitoring.plate_input.text().strip() or "TANPA_PLAT"
        self._capture_gate_out(plate_number)
        self.page_monitoring.set_gate_out(self.last_gate_out_path, self.last_gate_out_time)
        tank_climb_records = list(self.page_monitoring.tank_climb_records)
        tank_descend_records = list(self.page_monitoring.tank_descend_records)
        ok = upload_records(
            plate_number, self.last_captured_plate_path, self.last_captured_plate_time,
            records, tank_climb_records, tank_descend_records,
            self.last_gate_out_path, self.last_gate_out_time,
        )
        if ok:
            self._delete_local_capture_files(records)
            extra = ((" + waktu AMT naik tangki" if tank_climb_records else "")
                     + (" + waktu AMT turun tangki" if tank_descend_records else ""))
            QMessageBox.information(
                self, "Berhasil",
                "{} data tag{} & foto plat berhasil diupload, "
                "daftar dikosongkan dan file lokal dihapus.".format(len(records), extra)
            )
            self.handle_reset()
            self.stack.setCurrentWidget(self.page_verifikasi)
        else:
            QMessageBox.warning(
                self, "Gagal",
                "Upload gagal:\n{}\n\nDaftar tag TIDAK dihapus, silakan coba lagi.".format(
                    api_client.last_error or "(tidak ada keterangan)")
            )

    def _capture_gate_out(self, plate):
        """
        GateOut = foto dari kamera Monitoring TEPAT saat tombol 'Verifikasi' di halaman
        Monitoring ditekan (GateIn = foto plat saat tombol 'Verifikasi' di halaman Verifikasi).
        Kalau upload gagal lalu dicoba lagi, foto GateOut lama diganti dengan yang baru.
        """
        frame = self.posture_thread.last_frame if self.posture_thread is not None else None
        if frame is None:
            print("[WARN] Belum ada frame dari kamera Monitoring -- GateOut tidak dikirim.")
            self.last_gate_out_path = self.last_gate_out_time = None
            return
        if self.last_gate_out_path and os.path.exists(self.last_gate_out_path):
            try:
                os.remove(self.last_gate_out_path)
            except OSError:
                pass
        os.makedirs(config.CAPTURED_PLATES_DIR, exist_ok=True)
        when = datetime.now()
        path = os.path.join(config.CAPTURED_PLATES_DIR,
                            "{}_gateout_{}.jpg".format(plate, when.strftime("%Y%m%d_%H%M%S")))
        if cv2.imwrite(path, frame):
            self.last_gate_out_path, self.last_gate_out_time = path, when
            print("[INFO] Foto GateOut disimpan: {}".format(path))
        else:
            print("[WARN] Gagal menyimpan foto GateOut: {}".format(path))
            self.last_gate_out_path = self.last_gate_out_time = None

    def _delete_local_capture_files(self, tag_records):
        """Setelah tersimpan di database, file .jpg lokalnya dihapus supaya disk tidak penuh."""
        pm = self.page_monitoring
        paths = (
            [self.last_captured_plate_path, self.last_gate_out_path]
            + [r.get("filepath") for r in tag_records]
            + [r.get("after_filepath") for r in tag_records]   # capture "Installed"
            + [r.get("filepath") for r in pm.tank_climb_records]
            + [r.get("filepath") for r in pm.tank_descend_records]
        )
        for path in paths:
            if not path:
                continue
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception as e:
                print("[WARN] Gagal hapus file lokal '{}': {}".format(path, e))

    # ------------------------------------------------------------------
    # KONTROL WORKER
    # ------------------------------------------------------------------
    def start_camera_thread(self):
        if self.camera_thread is not None and self.camera_thread.isRunning():
            self.camera_thread.stop()
        self.camera_thread = CameraWorker()
        self.camera_thread.frame_signal.connect(self.update_camera_frame)
        self.camera_thread.error_signal.connect(self.page_verifikasi.show_error)
        self.camera_thread.start()

    def stop_camera_thread(self):
        if self.camera_thread is not None and self.camera_thread.isRunning():
            self.camera_thread.stop()
        self.page_verifikasi.set_live(False)
        self.page_verifikasi.video_label.setText(
            "Kamera nonaktif.\n(sedang di halaman Monitoring)"
        )

    def start_posture_thread(self, plate_text):
        if self.posture_thread is not None and self.posture_thread.isRunning():
            self.posture_thread.stop()
        self.posture_thread = PostureWorker(current_plate=plate_text)
        self.posture_thread.frame_signal.connect(self.update_posture_frame)
        self.posture_thread.error_signal.connect(self.page_monitoring.show_error)
        self.posture_thread.new_tag_signal.connect(self.page_monitoring.add_tag)
        self.posture_thread.tank_climb_signal.connect(self.page_monitoring.add_tank_climb)
        self.posture_thread.tank_descend_signal.connect(self.page_monitoring.add_tank_descend)
        self.posture_thread.start()

    def update_camera_frame(self, frame):
        # frame penuh disimpan untuk foto plat; DIGAMBAR nanti oleh timer (_render_pending)
        self.last_clean_frame = frame
        self.page_verifikasi.set_live(True)
        self._pending_cam = frame

    def update_posture_frame(self, annotated_frame):
        self.page_monitoring.set_live(True)
        self._pending_post = annotated_frame

    @staticmethod
    def _fit(frame, label):
        """Perkecil frame ke ukuran label SEBELUM dikonversi ke Qt (jauh lebih murah dari 1080p)."""
        h, w = frame.shape[:2]
        k = min(max(1, label.width()) / float(w), max(1, label.height()) / float(h))
        if k < 1.0:
            frame = cv2.resize(frame, (max(1, int(w * k)), max(1, int(h * k))),
                               interpolation=cv2.INTER_LINEAR)
        return frame

    def _render_pending(self):
        cur = self.stack.currentWidget()
        if cur is self.page_verifikasi:
            frame, self._pending_cam = self._pending_cam, None
            if frame is not None and self.camera_thread is not None:
                shown = self._fit(frame, self.page_verifikasi.video_label)   # hasil resize = salinan baru
                if shown is frame:
                    shown = frame.copy()          # frame kecil: salin supaya foto plat tetap bersih
                draw_fps(shown, self.camera_thread.fps)
                self.page_verifikasi.update_frame(shown)
        elif cur is self.page_monitoring:
            frame, self._pending_post = self._pending_post, None
            if frame is not None:
                self.page_monitoring.update_frame(self._fit(frame, self.page_monitoring.video_label))

    # ------------------------------------------------------------------
    # RESET TOTAL (tombol 'Reset' di halaman Verifikasi)
    # ------------------------------------------------------------------
    def handle_reset(self):
        if self.camera_thread and self.camera_thread.isRunning():
            self.camera_thread.stop()
        if self.posture_thread and self.posture_thread.isRunning():
            self.posture_thread.stop()
        self.posture_thread = None

        self.page_verifikasi.reset_view()
        self.page_monitoring.clear_tags()
        self.page_monitoring.set_verified_plate("")
        self.page_monitoring.clear_plate_image()
        self.page_monitoring.set_live(False)
        self.page_monitoring.video_label.setText(
            "Memuat kamera deteksi postur...\nMohon tunggu sebentar."
        )
        self.last_clean_frame = None
        self.last_captured_plate_path = None
        self.last_captured_plate_time = None
        self.last_gate_out_path = None
        self.last_gate_out_time = None

        self.mem_guard.rearm()
        free_memory()
        self.start_camera_thread()
        print("[INFO] Reset total selesai -- kamera dijalankan ulang dari nol.")

    # ------------------------------------------------------------------
    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        if self.camera_thread and self.camera_thread.isRunning():
            self.camera_thread.stop()
        if self.posture_thread and self.posture_thread.isRunning():
            self.posture_thread.stop()
        self.preloader.wait()                      # tunggu kalau model masih dimuat
        try:
            shutdown_detector(config.DETECTOR_MODULE)   # lepas model & memori GPU dengan urutan benar
        except Exception as e:
            print("[WARN] shutdown model: %s" % e)
        event.accept()


def load_stylesheet(app, path=STYLE_PATH):
    try:
        with open(path, "r", encoding="utf-8") as f:
            app.setStyleSheet(f.read())
    except FileNotFoundError:
        pass


def main():
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(ICON_PATH))
    load_stylesheet(app)

    window = MainWindow(kiosk=KIOSK_MODE)
    if KIOSK_MODE:
        window.showFullScreen()
    else:
        window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
