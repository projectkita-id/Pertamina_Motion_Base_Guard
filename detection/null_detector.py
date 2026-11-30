"""
null_detector.py -- detector kosong + KONTRAK untuk detector asli.

Salin file ini sebagai titik awal engine Anda. Worker memanggil:

    annotated, events = detector.process(frame, now, t_clock, plate)

Argumen
    frame   : ndarray BGR (jangan diubah di tempat -- gambar overlay di salinannya)
    now     : time.time() saat frame diambil
    t_clock : jam untuk deteksi berbasis waktu. Sumber live -> time.monotonic();
              sumber FILE -> detik di dalam video (nomor frame / fps)
    plate   : nomor plat aktif (str) -- pakai untuk nama file capture

Return
    annotated : ndarray BGR yang ditampilkan di halaman Monitoring
    events    : list of dict (boleh kosong). Setiap event:

      {"type": "tag",
       "tag_num": 1,                      # nomor global; UI menomori ulang sendiri
       "duration": "6.2s",
       "filepath": "captured_tags/..jpg", # capture "Dry Check" (saat memasang tag)
       "thumb": ndarray BGR ~90x60,
       # opsional -- capture "Installed" (crop area tag setelah terpasang):
       "after_filepath": "...jpg", "after_thumb": ndarray}

      {"type": "climb",   "filepath": "...jpg", "thumb": ndarray}   # AMT naik tangki
      {"type": "descend", "filepath": "...jpg", "thumb": ndarray}   # AMT turun tangki

    Kunci "time" ("YYYY-MM-DD HH:MM:SS"), "plate" dan "video_time" (khusus
    sumber file) diisi worker kalau tidak Anda isi.

    File capture harus sudah tertulis di disk saat event dikembalikan
    (UI membaca filepath untuk preview & upload, lalu menghapusnya setelah upload).
"""


class Detector(object):
    def __init__(self, save_dir="captured_tags"):
        self.save_dir = save_dir

    def process(self, frame, now, t_clock, plate):
        return frame, []

    def close(self):
        """Dipanggil sekali saat worker berhenti (lepas model/GPU di sini)."""
        pass
