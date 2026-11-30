"""
memory_guard.py -- penjaga memori (OOM handler tingkat aplikasi) untuk Jetson Nano 4 GB.

Masalah: RAM Nano dipakai bersama CPU+GPU. Saat RAM habis, Linux mulai swap berat -> seluruh sistem
MEMBEKU (mouse/keyboard mati) lama sebelum OOM-killer sempat membunuh sesuatu. Kita tidak bisa "menangkap"
OOM kernel dari Python, jadi modul ini MENCEGAHNYA: memantau /proc/meminfo tiap beberapa detik dan bertindak
BERTAHAP sebelum sistem macet:

    OK        : MemAvailable >= MEM_WARN_MB
    WARN      : MemAvailable <  MEM_WARN_MB            -> gc.collect() + malloc_trim + buang frame tertunda
    CRITICAL  : MemAvailable <  MEM_CRIT_MB (atau swap > SWAP_CRIT_PCT% dan RAM tipis) selama
                CRIT_STRIKES pemeriksaan berturut-turut -> sinyal critical (main.py menghentikan deteksi
                supaya TensorRT/CUDA melepas memori; data tag yang sudah tertangkap TETAP ada di daftar)

Juga mencatat pemakaian memori aplikasi (RSS) berkala -- kalau RSS terus naik tanpa henti = ada kebocoran.
Kompatibel Python 3.6. Hanya Linux (/proc); di OS lain otomatis tidak aktif.
"""
import ctypes
import gc
import os

from PyQt5.QtCore import QObject, QTimer, pyqtSignal

import config

MEM_WARN_MB = getattr(config, "MEM_WARN_MB", 450)
MEM_CRIT_MB = getattr(config, "MEM_CRIT_MB", 200)
SWAP_CRIT_PCT = getattr(config, "SWAP_CRIT_PCT", 85)
CRIT_STRIKES = getattr(config, "MEM_CRIT_STRIKES", 3)
CHECK_MS = getattr(config, "MEM_CHECK_MS", 2000)
LOG_EVERY = 15                      # catat ke terminal tiap 15 pemeriksaan (~30 dtk)


def read_meminfo():
    """/proc/meminfo -> dict dalam MB (kosong kalau tidak tersedia)."""
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                key, _, rest = line.partition(":")
                parts = rest.split()
                if parts:
                    out[key] = int(parts[0]) / 1024.0
    except (OSError, ValueError):
        pass
    return out


def rss_mb():
    """Memori fisik yang dipakai proses ini (MB)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError):
        pass
    return 0.0


def free_memory():
    """Kembalikan memori yang bisa dilepas: garbage collector Python + malloc_trim (glibc)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


class MemoryGuard(QObject):
    warn_signal = pyqtSignal(str)        # RAM mulai tipis (pesan ringkas)
    critical_signal = pyqtSignal(str)    # RAM nyaris habis -- hentikan pekerjaan berat sekarang

    def __init__(self, parent=None):
        QObject.__init__(self, parent)
        self.level = "OK"
        self._strikes = 0
        self._n = 0
        self._tripped = False            # critical sudah dikirim -- jangan ulang terus
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.check)
        self.enabled = os.path.exists("/proc/meminfo")
        if self.enabled:
            self._timer.start(CHECK_MS)

    def rearm(self):
        """Dipanggil setelah deteksi dijalankan ulang (Reset) supaya critical bisa terpicu lagi."""
        self._tripped = False
        self._strikes = 0

    def snapshot(self):
        m = read_meminfo()
        avail = m.get("MemAvailable", m.get("MemFree", 0.0))
        swap_total = m.get("SwapTotal", 0.0)
        swap_used = swap_total - m.get("SwapFree", 0.0)
        swap_pct = (100.0 * swap_used / swap_total) if swap_total > 0 else 0.0
        return avail, swap_used, swap_pct

    def check(self):
        avail, swap_used, swap_pct = self.snapshot()
        self._n += 1
        if self._n % LOG_EVERY == 1:
            print("[MEM] tersedia=%.0f MB | swap terpakai=%.0f MB (%.0f%%) | aplikasi (RSS)=%.0f MB"
                  % (avail, swap_used, swap_pct, rss_mb()))

        critical = avail < MEM_CRIT_MB or (swap_pct > SWAP_CRIT_PCT and avail < MEM_WARN_MB)
        if critical:
            self._strikes += 1
        else:
            self._strikes = 0

        if avail < MEM_WARN_MB:
            if self.level == "OK":
                print("[MEM][WARN] RAM tipis: tersedia %.0f MB (batas %d MB) -- membersihkan memori."
                      % (avail, MEM_WARN_MB))
                self.warn_signal.emit("RAM tipis (%.0f MB tersedia)" % avail)
            free_memory()
            self.level = "WARN"
        else:
            self.level = "OK"

        if self._strikes >= CRIT_STRIKES and not self._tripped:
            self._tripped = True
            self.level = "CRITICAL"
            msg = ("RAM hampir habis (tersedia %.0f MB, swap %.0f%%). Deteksi dihentikan agar perangkat "
                   "tidak hang." % (avail, swap_pct))
            print("[MEM][CRITICAL] " + msg)
            self.critical_signal.emit(msg)
