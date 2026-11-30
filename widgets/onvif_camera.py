"""
onvif_camera.py -- ambil alamat RTSP CCTV lewat ONVIF (profil bebas dipilih), lalu dipakai oleh workers.py.

Pakai di config.py:
    CAMERA_SOURCE  = "onvif"
    POSTURE_SOURCE = "onvif"
    ONVIF_IP = "192.168.1.32"; ONVIF_PORT = 10000; ONVIF_USER = "admin"; ONVIF_PASS = "12345"
    ONVIF_PROFILE = "auto"      # "auto" | nomor profil (0,1,..) | potongan nama profil ("sub", "main")

Lihat profil yang tersedia (nama, resolusi, codec, fps, URL RTSP):   python3 tools/onvif_profiles.py

Butuh:  pip3 install onvif-zeep      (modul `onvif`; di-import saat dipakai, jadi aplikasi tetap jalan tanpanya
        selama CAMERA_SOURCE tidak memakai "onvif")
"""
import threading
from urllib.parse import quote, urlsplit, urlunsplit

import config

_LOCK = threading.Lock()
_CACHE = {}          # {"url":..., "codec":..., "profile":...}


def is_onvif_source(source):
    return str(source).strip().lower().startswith("onvif")


def _cfg(name, default):
    return getattr(config, name, default)


def _profile_info(p):
    """Ringkas satu profil ONVIF: nama, token, resolusi, codec, fps, bitrate (nilai yang tak ada -> None)."""
    vec = getattr(p, "VideoEncoderConfiguration", None)
    res = getattr(vec, "Resolution", None) if vec is not None else None
    rate = getattr(vec, "RateControl", None) if vec is not None else None
    return {
        "name": getattr(p, "Name", None),
        "token": getattr(p, "token", None),
        "width": int(getattr(res, "Width", 0) or 0) if res is not None else 0,
        "height": int(getattr(res, "Height", 0) or 0) if res is not None else 0,
        "codec": str(getattr(vec, "Encoding", "") or "").upper() if vec is not None else "",
        "fps": getattr(rate, "FrameRateLimit", None) if rate is not None else None,
        "bitrate": getattr(rate, "BitrateLimit", None) if rate is not None else None,
    }


def pick_profile(infos, selector):
    """Pilih indeks profil dari daftar `infos`.
    selector: int / "2" -> nomor urut | "auto" -> yang lebarnya paling dekat ONVIF_PREFER_WIDTH
              (profil bervideo saja) | teks lain -> potongan nama profil (tanpa membedakan huruf besar/kecil)."""
    sel = str(selector).strip()
    if sel.isdigit():
        i = int(sel)
        if i >= len(infos):
            raise ValueError("ONVIF_PROFILE=%d, tetapi kamera hanya punya %d profil" % (i, len(infos)))
        return i
    if sel.lower() in ("", "auto"):
        want = _cfg("ONVIF_PREFER_WIDTH", 1280)
        video = [(abs(inf["width"] - want), i) for i, inf in enumerate(infos) if inf["width"] > 0]
        if not video:
            return 0
        return min(video)[1]
    for i, inf in enumerate(infos):
        if sel.lower() in str(inf["name"]).lower():
            return i
    raise ValueError("Tidak ada profil bernama mengandung '%s'. Tersedia: %s"
                     % (sel, ", ".join(str(x["name"]) for x in infos)))


def authenticate_url(uri, username, password, force_host=None):
    """Sisipkan user:password (di-encode, aman untuk karakter khusus) ke URL RTSP dari kamera.
    force_host: ganti host di URL (kamera kadang melaporkan IP internal/salah)."""
    parts = urlsplit(uri)
    host = parts.hostname or ""
    if force_host and host != force_host:
        host = force_host
    netloc = host + (":%d" % parts.port if parts.port else "")
    cred = "%s:%s@" % (quote(username, safe=""), quote(password, safe=""))
    return urlunsplit((parts.scheme, cred + netloc, parts.path, parts.query, parts.fragment))


def list_profiles(ip=None, port=None, user=None, password=None):
    """Sambung ke kamera, kembalikan [(info, rtsp_uri_tanpa_kredensial), ...] untuk semua profil."""
    from onvif import ONVIFCamera            # di sini supaya aplikasi tidak wajib punya onvif-zeep
    cam = ONVIFCamera(ip or config.ONVIF_IP, port or config.ONVIF_PORT,
                      user or config.ONVIF_USER, password if password is not None else config.ONVIF_PASS)
    media = cam.create_media_service()
    out = []
    for p in media.GetProfiles():
        try:
            uri = media.GetStreamUri({"StreamSetup": {"Stream": "RTP-Unicast", "Transport": {"Protocol": "RTSP"}},
                                      "ProfileToken": p.token}).Uri
        except Exception as e:
            uri = None
            print("[ONVIF] profil %s: gagal ambil URL (%s)" % (getattr(p, "Name", "?"), e))
        out.append((_profile_info(p), uri, p))
    return out


def resolve(force=False):
    """Kembalikan {"url": rtsp://user:pass@ip:port/..., "codec": "h264"/"h265"/"", "profile": nama}.
    Hasil disimpan (cache) -- CameraWorker & PostureWorker memakai satu hasil yang sama."""
    with _LOCK:
        if _CACHE and not force:
            return dict(_CACHE)
        print("[ONVIF] Menghubungi kamera %s:%s ..." % (config.ONVIF_IP, config.ONVIF_PORT))
        entries = [e for e in list_profiles() if e[1]]
        if not entries:
            raise RuntimeError("Kamera ONVIF tidak memberi URL stream untuk profil mana pun.")
        infos = [e[0] for e in entries]
        i = pick_profile(infos, _cfg("ONVIF_PROFILE", "auto"))
        info, uri = infos[i], entries[i][1]
        force_host = config.ONVIF_IP if _cfg("ONVIF_FORCE_HOST", True) else None
        url = authenticate_url(uri, config.ONVIF_USER, config.ONVIF_PASS, force_host)
        codec = "h265" if "265" in info["codec"] or "HEVC" in info["codec"] else ("h264" if "264" in info["codec"] else "")
        _CACHE.update({"url": url, "codec": codec, "profile": info["name"]})
        print("[ONVIF] Profil dipakai: #%d '%s' %dx%d %s %s fps -> %s"
              % (i, info["name"], info["width"], info["height"], info["codec"] or "?", info["fps"] or "?",
                 url.replace(quote(config.ONVIF_PASS, safe=""), "***")))
        return dict(_CACHE)


def invalidate():
    """Lupakan hasil lama (dipanggil kalau stream gagal dibuka) -> sambungan berikutnya tanya kamera lagi."""
    with _LOCK:
        _CACHE.clear()
