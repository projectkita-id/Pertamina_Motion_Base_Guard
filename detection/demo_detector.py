"""
demo_detector.py -- event PALSU, hanya untuk menguji UI tanpa model AI.

Setelah worker jalan:  tag tiap ~8 dtk (dengan foto Installed 3 dtk kemudian),
AMT naik tangki di detik ke-5, turun di detik ke-30. Foto diambil dari frame
video saat itu.
"""
import os
import time

import cv2

from detection.null_detector import Detector as _NullDetector


def _save(frame, path, size):
    cv2.imwrite(path, frame)
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


class Detector(_NullDetector):
    def __init__(self, save_dir="captured_tags"):
        _NullDetector.__init__(self, save_dir)
        os.makedirs(save_dir, exist_ok=True)
        self._t0 = None
        self._tag_no = 0
        self._next_tag = 8.0
        self._pending_installed = None   # (waktu_due, tag_event)
        self._climbed = False
        self._descended = False

    def process(self, frame, now, t_clock, plate):
        if self._t0 is None:
            self._t0 = now
        elapsed = now - self._t0
        events = []
        stamp = int(now * 1000)

        annotated = frame.copy()
        cv2.putText(annotated, "DEMO DETECTOR  %.0fs" % elapsed, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)

        if not self._climbed and elapsed >= 5.0:
            self._climbed = True
            path = os.path.join(self.save_dir, "%s_naik_%d.jpg" % (plate, stamp))
            events.append({"type": "climb", "filepath": path, "thumb": _save(frame, path, (96, 54))})

        if elapsed >= self._next_tag:
            self._next_tag += 8.0
            self._tag_no += 1
            path = os.path.join(self.save_dir, "%s_tag%d_%d.jpg" % (plate, self._tag_no, stamp))
            ev = {"type": "tag", "tag_num": self._tag_no, "duration": "6.2s",
                  "filepath": path, "thumb": _save(frame, path, (90, 60))}
            self._pending_installed = (elapsed + 3.0, ev)
            # tag baru dikirim bersama foto Installed-nya (lihat bawah), seperti detector asli
        if self._pending_installed and elapsed >= self._pending_installed[0]:
            ev = self._pending_installed[1]
            self._pending_installed = None
            h, w = frame.shape[:2]
            crop = frame[h // 4:3 * h // 4, w // 4:3 * w // 4]
            path = os.path.join(self.save_dir, "%s_tag%d_installed_%d.jpg" % (plate, ev["tag_num"], stamp))
            ev["after_filepath"] = path
            ev["after_thumb"] = _save(crop, path, (90, 60))
            events.append(ev)

        if not self._descended and elapsed >= 30.0:
            self._descended = True
            path = os.path.join(self.save_dir, "%s_turun_%d.jpg" % (plate, stamp))
            events.append({"type": "descend", "filepath": path, "thumb": _save(frame, path, (96, 54))})

        return annotated, events
