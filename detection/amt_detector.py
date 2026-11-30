"""
amt_detector.py -- detector asli: postur AMT -> pemasangan tag (Dry Check + capture ROI "Installed")
dan AMT NAIK / TURUN tangki. Kontraknya sama dengan detection/null_detector.py.

Alur per frame (sama dengan PostureWorker versi asli):
  1. mesin pose (YOLOv8-pose .onnx / .engine) + SimpleTracker -> kotak, 17 keypoint, ID tiap orang
  2. classify_posture -> HeightCalibrator -> PostureSmoother  = label postur yang stabil
  3. TagInstallationTracker: menunduk/jongkok >= ALERT_SECONDS lalu berdiri = 1 tag terpasang
       capture 1 "Dry Check"  : frame bersih saat mulai memasang
       capture 2 "Installed"  : TagROICapture meng-crop area orang (ROI) saat selesai
  4. TankClimbMonitor: garis pembagi layar -> event NAIK / TURUN tangki + foto

Kalibrasi per kamera ada di: TANK_LINE (detection/tank_climb_monitor.py) dan konstanta di bawah.
"""
import os
import re
import threading
from datetime import datetime

import cv2
import numpy as np

import config
from detection.pose_engine import load_pose_engine, SimpleTracker
from detection.posture import classify_posture, COLORS, SKELETON, CONF_THRESHOLD
from detection.tag_roi_capture import TagROICapture
from detection.tank_climb_monitor import TankClimbMonitor

# ============================================================
# KONFIGURASI POSTUR / TAG
# ============================================================
ALERT_SECONDS = 5.0        # menunduk/jongkok selama ini = sedang memasang tag
CONFIRM_FRAMES = 4         # label postur baru harus muncul N frame berturut-turut
RATIO_JONGKOK = 0.55       # tinggi kotak / tinggi berdiri orang itu < ini -> Jongkok (kaki tertutup)
RATIO_MENUNDUK = 0.80      # < ini (tapi >= RATIO_JONGKOK) -> Menunduk


def _safe_name(text):
    """Nomor plat -> aman untuk nama file ('B 1234/AB' -> 'B_1234_AB')."""
    return re.sub(r"[^\w\-]+", "_", text or "TANPA_PLAT").strip("_") or "TANPA_PLAT"


def draw_detection(frame, box, track_id, label, detail, color):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    id_txt = "ID%s " % track_id if track_id is not None else ""
    cv2.putText(frame, "%s%s" % (id_txt, label if label else "Tidak jelas"), (x1, max(y1 - 25, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(frame, detail, (x1, max(y1 - 5, 30)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)


def draw_skeleton(frame, kpts, confs, color):
    for p1, p2 in SKELETON:
        if confs[p1] > CONF_THRESHOLD and confs[p2] > CONF_THRESHOLD:
            cv2.line(frame, tuple(kpts[p1].astype(int)), tuple(kpts[p2].astype(int)), color, 2)
    for j in range(len(kpts)):
        if confs[j] > CONF_THRESHOLD:
            cv2.circle(frame, (int(kpts[j][0]), int(kpts[j][1])), 3, color, -1)


class HeightCalibrator(object):
    """
    Kalibrasi tinggi badan per-orang otomatis: tinggi kotak saat orang itu 'Berdiri' yakin
    (tier 1) jadi baseline. Saat kaki tertutup (tier 2), rasio tinggi kotak terhadap baseline
    dipakai untuk mendeteksi jongkok/menunduk walau torso terlihat tegak.
    """

    def __init__(self, ratio_jongkok=0.55, ratio_menunduk=0.80):
        self.max_height = {}
        self.ratio_jongkok = ratio_jongkok
        self.ratio_menunduk = ratio_menunduk

    def observe(self, track_id, raw_label, tier, bbox_height):
        if track_id is None:
            return
        if tier == 1 and raw_label == "Berdiri":
            if bbox_height > self.max_height.get(track_id, 0):
                self.max_height[track_id] = bbox_height

    def refine(self, track_id, raw_label, tier, bbox_height):
        if track_id is None or tier != 2:
            return raw_label, None
        baseline = self.max_height.get(track_id)
        if not baseline:
            return raw_label, None
        ratio = bbox_height / baseline
        if ratio < self.ratio_jongkok:
            return "Jongkok (kaki tak terlihat)", ratio
        if ratio < self.ratio_menunduk:
            return "Menunduk/Membungkuk (kaki tak terlihat)", ratio
        return raw_label, ratio


class PostureSmoother(object):
    """Label yang ditampilkan baru berubah kalau label mentah baru muncul N frame berturut-turut."""

    def __init__(self, confirm_frames=4):
        self.confirm_frames = confirm_frames
        self.confirmed = {}
        self.candidate = {}

    def update(self, track_id, raw_label):
        if track_id is None:
            return raw_label
        cand_label, cand_count = self.candidate.get(track_id, (raw_label, 0))
        if raw_label == cand_label:
            cand_count += 1
        else:
            cand_label, cand_count = raw_label, 1
        self.candidate[track_id] = (cand_label, cand_count)

        confirmed = self.confirmed.get(track_id)
        if confirmed is None or cand_count >= self.confirm_frames:
            confirmed = cand_label
            self.confirmed[track_id] = confirmed
        return confirmed


class TagInstallationTracker(object):
    """
    1. Menunduk/Jongkok >= hold_threshold -> 'Sedang Memasang Tag' (frame bersih disimpan di memori)
    2. Berdiri setelahnya -> tag selesai: masuk ke tag_history (dengan frame "Dry Check" di key "image").
    File gambar ditulis oleh Detector (butuh nomor plat) -- tracker ini tidak menyentuh disk.
    """

    def __init__(self, hold_threshold=5.0, status_display_time=3.0):
        self.hold_threshold = hold_threshold
        self.status_display_time = status_display_time
        self.tracker_data = {}
        self.global_tag_counter = 1
        self.tag_history = []

    def update(self, track_id, current_label, now, clean_frame):
        if track_id is None:
            return current_label, COLORS.get(current_label, (200, 200, 200)), ""

        if track_id not in self.tracker_data:
            self.tracker_data[track_id] = {
                "last_posture": current_label, "start_time": now, "is_installing": False,
                "done_until": 0.0, "captured_frame": None, "install_start_time": 0.0,
            }
        data = self.tracker_data[track_id]

        if current_label != data["last_posture"]:
            if data["is_installing"] and current_label == "Berdiri":
                data["done_until"] = now + self.status_display_time
                data["is_installing"] = False
                total_duration = now - data["install_start_time"]
                if data["captured_frame"] is not None:
                    frame = data["captured_frame"]
                    print("[SUCCESS] Tag #%d terpasang! (Durasi: %.1fs)" % (self.global_tag_counter, total_duration))
                    self.tag_history.append({
                        "tag_num": self.global_tag_counter,
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "duration": "%.1fs" % total_duration,
                        "thumb": cv2.resize(frame, (90, 60)),
                        "image": frame,
                    })
                    self.global_tag_counter += 1
                    data["captured_frame"] = None
            data["last_posture"] = current_label
            data["start_time"] = now

        duration = now - data["start_time"]

        if current_label in ("Jongkok", "Menunduk/Membungkuk") and duration >= self.hold_threshold:
            if not data["is_installing"]:
                data["is_installing"] = True
                data["install_start_time"] = data["start_time"]
                data["captured_frame"] = clean_frame.copy()
                print("[INFO] ID%s sedang memasang tag. Menangkap gambar bersih..." % track_id)

        display_label = current_label
        color = COLORS.get(current_label, (200, 200, 200))
        extra_status = ""
        if data["is_installing"]:
            display_label = "%s (Sedang Memasang Tag)" % current_label
            color = (0, 165, 255)
            extra_status = " | MEMASANG TAG (%.0fs)" % duration
        elif now < data["done_until"]:
            display_label = "Berdiri (Tag Terpasang)"
            color = (255, 0, 0)
            extra_status = " | TAG TERPASANG!"
        return display_label, color, extra_status


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Mesin pose DIMUAT SEKALI & dipakai bersama (preload saat aplikasi start -> masuk halaman Monitoring
# tidak menunggu memuat model lagi). Detector baru per sesi hanya membuat tracker/state baru.
# ---------------------------------------------------------------------------
_ENGINE = None
_ENGINE_LOCK = threading.Lock()


def get_engine():
    """Muat model kalau belum (thread-safe; pemanggil lain menunggu sampai selesai), lalu kembalikan."""
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            import time
            t0 = time.time()
            eng = load_pose_engine(config.POSE_MODEL_PATH, imgsz=config.POSE_INPUT_SIZE,
                                   conf=config.POSE_CONFIDENCE, use_gpu=config.POSE_USE_GPU)
            # pemanasan: 2 inferensi pada frame kosong (inisialisasi kernel/cache GPU) -> frame pertama tidak lambat
            blank = np.zeros((720, 1280, 3), np.uint8)
            for _ in range(2):
                eng.infer(blank)
            _ENGINE = eng
            print("[INFO] Model pose siap (dimuat + dipanaskan dalam %.1f dtk)." % (time.time() - t0))
        return _ENGINE


def preload():
    """Dipanggil main.py di thread latar saat aplikasi start."""
    get_engine()


def shutdown():
    """Dipanggil saat aplikasi ditutup: lepas model & memori GPU."""
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is not None:
            _ENGINE.close()
            _ENGINE = None


class Detector(object):
    def __init__(self, save_dir="captured_tags"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        self.engine = get_engine()          # sudah dimuat (preload) -> instan
        self.tracker = SimpleTracker()
        self.smoother = PostureSmoother(confirm_frames=CONFIRM_FRAMES)
        self.height_calib = HeightCalibrator(RATIO_JONGKOK, RATIO_MENUNDUK)
        self.tags = TagInstallationTracker(hold_threshold=ALERT_SECONDS, status_display_time=3.0)
        self.roi = TagROICapture(save_dir=save_dir)
        self.tank = TankClimbMonitor(save_dir=save_dir)
        self._emitted = 0            # berapa item tags.tag_history yang sudah dikirim sebagai event
        self._pending_after = {}     # tag_num -> {"after_filepath", "after_thumb"}

    def _tag_num_provider(self, hist_before):
        # nomor tag yang BARU SAJA dicatat untuk orang ini (None kalau tidak ada)
        return lambda: (self.tags.tag_history[-1]["tag_num"]
                        if len(self.tags.tag_history) > hist_before else None)

    def process(self, frame, now, t_clock, plate):
        safe_plate = _safe_name(plate)
        clean = frame                      # kontrak: frame tidak diubah -- gambar hanya di `annotated`
        annotated = frame.copy()
        events = []

        boxes, _scores, kpts_all, confs_all = self.engine.infer(frame)
        track_ids = self.tracker.update(boxes, now)
        persons = []

        for i in range(len(boxes)):
            kpts, confs, box, tid = kpts_all[i], confs_all[i], boxes[i], track_ids[i]
            raw_label, _angle, tier, detail = classify_posture(kpts, confs)
            persons.append((tid, box))
            bbox_height = float(box[3] - box[1])

            self.height_calib.observe(tid, raw_label, tier, bbox_height)
            refined, ratio = self.height_calib.refine(tid, raw_label, tier, bbox_height)
            if ratio is not None:
                detail += " | rasio_tinggi:%.2f" % ratio
            label = self.smoother.update(tid, refined)
            base_label = label.replace(" (kaki tak terlihat)", "") if label else "Tidak jelas"

            hist_before = len(self.tags.tag_history)
            display_label, color, extra = self.tags.update(tid, base_label, now, clean)
            detail += extra

            is_installing = self.tags.tracker_data.get(tid, {}).get("is_installing", False)
            self.roi.update(tid, box, is_installing, now, clean,
                            tag_num_provider=self._tag_num_provider(hist_before))

            draw_skeleton(annotated, kpts, confs, color)
            draw_detection(annotated, box, tid, display_label, detail, color)

        # capture ROI yang jedanya habis -- dicek tiap frame walau tidak ada orang terdeteksi
        for tag_num, crop in self.roi.collect(now, clean):
            self._pending_after[tag_num] = self.roi.save(crop, safe_plate, tag_num)
        self.roi.prune(now)
        self.roi.draw(annotated, now)

        # AMT naik / turun tangki -- juga dipanggil tiap frame (hitungan "zona kosong" harus jalan)
        tc_event = self.tank.update(persons, t_clock, frame.shape)
        # NAIK selalu difoto. TURUN hanya difoto kalau AMT benar-benar TERLIHAT turun; TURUN karena
        # jaring pengaman ("tidak terlihat >= 120 dtk") tidak punya foto yang berarti.
        if tc_event == "NAIK" or (tc_event == "TURUN" and self.tank.last_turun_reason == "terlihat"):
            kind = "naik" if tc_event == "NAIK" else "turun"
            info = self.tank.save(clean, safe_plate, kind=kind)
            if info:
                events.append({"type": "climb" if kind == "naik" else "descend",
                               "filepath": info["filepath"], "thumb": info["thumb"]})
        elif tc_event == "TURUN":
            print("[INFO] AMT dianggap sudah turun (tidak terlihat lama) -- tidak ada foto capture turun.")
        self.tank.draw(annotated, row=-1)

        # tag yang barusan selesai terpasang -> tulis foto Dry Check, gabungkan foto Installed, kirim
        while self._emitted < len(self.tags.tag_history):
            item = self.tags.tag_history[self._emitted]
            if self.roi.is_waiting(item["tag_num"]):
                break    # tahan sampai capture ROI-nya diambil
            path = os.path.join(self.save_dir, "%s_tag%d.jpg" % (safe_plate, item["tag_num"]))
            cv2.imwrite(path, item.pop("image"))
            event = {"type": "tag", "tag_num": item["tag_num"], "time": item["time"],
                     "duration": item["duration"], "thumb": item["thumb"], "filepath": path}
            event.update(self._pending_after.pop(item["tag_num"], {}))
            events.append(event)
            self._emitted += 1

        return annotated, events

    def close(self):
        pass                     # mesin pose dipakai bersama -- dilepas oleh shutdown() saat aplikasi ditutup
