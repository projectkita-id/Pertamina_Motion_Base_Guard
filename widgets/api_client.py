"""
api_client.py -- kirim hasil inspeksi ke backend lewat REST API (SATU-SATUNYA jalur upload).

    POST {API_URL}                         (lihat config.py)
    Header : x-api-key: <API_KEY>
    Body   : multipart/form-data
        InspectionData                 = JSON string (lihat di bawah)
        ActivityImages[i].TagNumber    = nomor aktivitas (sama dengan tagNumber di JSON)
        ActivityImages[i].Image        = file JPEG aktivitas itu

    InspectionData:
    {
      "licensePlate": "B 1234 ABD",
      "activities": [
        {"tagNumber": 1, "activityType": "GateIn",   "capturedAt": "2026-11-09T09:00:00", "isValid": true},
        {"tagNumber": 2, "activityType": "Climb",    "capturedAt": "...", "isValid": true},
        {"tagNumber": 3, "activityType": "DryCheck", "compartmentNumber": 1, "capturedAt": "...",
                                                      "durationSeconds": 52.6, "isValid": true},
        {"tagNumber": 4, "activityType": "Sealing",  "compartmentNumber": 1, "capturedAt": "...", "isValid": true},
        {"tagNumber": 5, "activityType": "Descend",  "capturedAt": "...", "isValid": true}
      ]
    }

PEMETAAN dari data aplikasi ke activityType
    foto plat saat Verifikasi        -> GateIn   (tombol Verifikasi di halaman Verifikasi)
    AMT naik tangki                  -> Climb    (capture PERTAMA kalau berulang)
    tag: foto "Dry Check"            -> DryCheck (+ durationSeconds)
    tag: foto "Installed"            -> Sealing  (hanya kalau fotonya ada)
    AMT turun tangki                 -> Descend  (capture TERAKHIR kalau berulang)
    foto kamera Monitoring saat Verifikasi -> GateOut (tombol Verifikasi di halaman Monitoring)
    compartmentNumber = nomor tag (tag #1 = kompartemen 1, dst).
    Handrail tidak dikirim (aplikasi ini tidak mendeteksinya).
    tagNumber = nomor urut aktivitas 1..N setelah diurutkan menurut waktu.

Kompatibel Python 3.6.
"""
import json
import os
import re
import time
import traceback
from datetime import datetime

import cv2

import config

# Pesan kegagalan terakhir -- dibaca main.py untuk ditampilkan ke operator.
last_error = ""


def _fail(message):
    global last_error
    last_error = message
    print("[ERROR] " + message)
    _dbg("GAGAL: " + message)    # masuk juga ke logs/api_debug.log
    return False


def _dbg(message):
    """Log debug API: ke terminal dan logs/api_debug.log (hanya kalau config.API_DEBUG)."""
    if not getattr(config, "API_DEBUG", False):
        return
    line = "[API %s] %s" % (datetime.now().strftime("%H:%M:%S"), message)
    print(line)
    try:
        os.makedirs(os.path.dirname(config.API_DEBUG_LOG), exist_ok=True)
        with open(config.API_DEBUG_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def _mask(value):
    """Samarkan rahasia untuk log: 'abcd1234xyz' -> 'abcd***(11 char)'."""
    value = str(value or "")
    return "(KOSONG)" if not value else "%s***(%d char)" % (value[:4], len(value))


def _dbg_request(prepared, payload, files_info):
    _dbg("=" * 60)
    _dbg("REQUEST  %s %s" % (prepared.method, prepared.url))
    for k, v in prepared.headers.items():
        _dbg("  header  %s: %s" % (k, _mask(v) if k.lower() == "x-api-key" else v))
    _dbg("  body    %d bytes (multipart/form-data)" % len(prepared.body or b""))
    _dbg("  field   InspectionData = %s" % json.dumps(payload, ensure_ascii=False))
    for name, fname, size in files_info:
        _dbg("  file    %s  <- %s (%d bytes, image/jpeg)" % (name, fname, size))


def _dbg_response(resp, elapsed):
    _dbg("RESPONSE HTTP %d %s  (%.2f dtk)" % (resp.status_code, resp.reason, elapsed))
    for k, v in resp.headers.items():
        _dbg("  header  %s: %s" % (k, v))
    body = resp.text or ""
    _dbg("  body    %s%s" % (body[:2000], " ...(dipotong)" if len(body) > 2000 else ""))
    hint = {
        400: "Request tidak valid -- cek InspectionData & nama field ActivityImages[i].TagNumber / .Image.",
        401: "Tidak terautentikasi -- header x-api-key kosong/salah.",
        403: "Ditolak -- API key tidak punya izin untuk endpoint ini.",
        404: "URL tidak ditemukan -- cek config.API_URL.",
        413: "Body terlalu besar -- kecilkan config.IMAGE_MAX_DIMENSION / IMAGE_QUALITY.",
        415: "Content-Type tidak didukung server -- harus multipart/form-data.",
        422: "Data tidak lolos validasi server -- lihat body respons di atas.",
    }.get(resp.status_code)
    if hint:
        _dbg("  HINT    " + hint)
    elif resp.status_code >= 500:
        _dbg("  HINT    Error di sisi server -- cek log backend.")


def _iso(text):
    """'YYYY-MM-DD HH:MM:SS' (format di aplikasi) -> '2026-11-09T09:00:00' (ISO 8601)."""
    return str(text).strip().replace(" ", "T", 1) if text else None


def _parse_seconds(text):
    """'6.2s' / '52.6' -> 6.2 / 52.6 (None kalau tidak ada angkanya)."""
    m = re.search(r"\d+(?:\.\d+)?", str(text or ""))
    return float(m.group(0)) if m else None


def _encode_jpeg(path, lines):
    """
    Baca gambar, perkecil (config.IMAGE_MAX_DIMENSION), cap teks info ke piksel,
    kembalikan bytes JPEG. Kalau gagal di-decode -> kirim file mentah. None kalau file hilang.
    """
    if not path or not os.path.exists(path):
        return None
    img = cv2.imread(path)
    if img is None:
        with open(path, "rb") as f:
            return f.read()

    longest = max(img.shape[:2])
    if config.IMAGE_MAX_DIMENSION and longest > config.IMAGE_MAX_DIMENSION:
        scale = config.IMAGE_MAX_DIMENSION / float(longest)
        img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)),
                         interpolation=cv2.INTER_AREA)

    overlay = img.copy()
    cv2.rectangle(overlay, (10, 10), (370, 20 + 26 * len(lines)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    y = 32
    for line in lines:
        cv2.putText(img, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        y += 26

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, config.IMAGE_QUALITY])
    return buf.tobytes() if ok else None


def build_activities(plate_image_path, plate_captured_at, tag_records,
                     tank_climb_records, tank_descend_records,
                     gate_out_image_path=None, gate_out_time=None):
    """
    Susun daftar aktivitas MENTAH (belum bernomor) -- list of dict:
        {"type", "time" (ISO), "compartment", "duration", "image_path"}
    diurutkan menurut waktu (stabil: urutan kejadian sama tetap seperti disusun di bawah).
    """
    fallback = _iso((plate_captured_at or datetime.now()).strftime("%Y-%m-%d %H:%M:%S"))
    acts = []

    def add(kind, time_text, path, compartment=None, duration=None):
        acts.append({"type": kind, "time": _iso(time_text) or fallback, "image_path": path,
                     "compartment": compartment, "duration": duration})

    if config.SEND_PLATE_AS_GATEIN and plate_captured_at is not None:
        add("GateIn", plate_captured_at.strftime("%Y-%m-%d %H:%M:%S"), plate_image_path)

    climbs = sorted(tank_climb_records or [], key=lambda r: r.get("time") or "")
    if climbs:
        add("Climb", climbs[0].get("time"), climbs[0].get("filepath"))

    for r in sorted(tag_records or [], key=lambda r: r.get("tag_num") or 0):
        n = r.get("tag_num")
        add("DryCheck", r.get("time"), r.get("filepath"), n, _parse_seconds(r.get("duration")))
        if r.get("after_filepath"):
            add("Sealing", r.get("time"), r.get("after_filepath"), n)

    descends = sorted(tank_descend_records or [], key=lambda r: r.get("time") or "")
    if descends:
        add("Descend", descends[-1].get("time"), descends[-1].get("filepath"))

    if gate_out_time is not None:
        add("GateOut", gate_out_time.strftime("%Y-%m-%d %H:%M:%S"), gate_out_image_path)

    acts.sort(key=lambda a: a["time"])   # sort() stabil di Python -> DryCheck tetap sebelum Sealing
    return acts


def build_payload(plate_number, activities):
    """Dari aktivitas mentah -> (InspectionData dict, daftar (tagNumber, image_path))."""
    items, images = [], []
    for i, a in enumerate(activities, start=1):
        item = {"tagNumber": i, "activityType": a["type"]}
        if a["compartment"] is not None:
            item["compartmentNumber"] = a["compartment"]
        item["capturedAt"] = a["time"]
        if a["duration"] is not None:
            item["durationSeconds"] = a["duration"]
        item["isValid"] = True
        items.append(item)
        if a["image_path"]:
            images.append((i, a["image_path"], a))
    return {"licensePlate": plate_number or "TANPA_PLAT", "activities": items}, images


def upload_records(plate_number, plate_image_path, plate_captured_at, tag_records,
                   tank_climb_records=None, tank_descend_records=None,
                   gate_out_image_path=None, gate_out_time=None):
    """Kirim 1 kali inspeksi. Return True kalau server menjawab 2xx. Alasan gagal: last_error."""
    global last_error
    last_error = ""

    try:
        import requests
    except ImportError:
        return _fail("Modul 'requests' belum terinstall. Jalankan: pip3 install requests")
    if not config.DRY_RUN:
        if not config.API_URL:
            return _fail("API_URL di config.py masih kosong.")
        if not config.API_KEY:
            return _fail("API key belum diisi (config.API_KEY atau environment variable PERTAMINA_API_KEY).")

    _dbg("upload_records: plat=%r tag=%d climb=%d descend=%d gate_in=%s gate_out=%s dry_run=%s"
         % (plate_number, len(tag_records or []), len(tank_climb_records or []), len(tank_descend_records or []),
            bool(plate_image_path), bool(gate_out_image_path), config.DRY_RUN))
    acts = build_activities(plate_image_path, plate_captured_at, tag_records,
                            tank_climb_records, tank_descend_records,
                            gate_out_image_path, gate_out_time)
    if not acts:
        return _fail("Tidak ada aktivitas untuk dikirim.")
    payload, images = build_payload(plate_number, acts)

    # SEMUA field dikirim sebagai part multipart (value, bukan data=) supaya Content-Type SELALU
    # multipart/form-data; boundary diisi otomatis oleh requests -- jangan diset manual.
    fields = [("InspectionData", (None, json.dumps(payload)))]
    files = []
    files_info = []
    j = 0
    for tag_number, path, act in images:
        lines = ["Plat: %s" % (plate_number or "TANPA_PLAT"),
                 "%s #%d" % (act["type"], tag_number),
                 "Waktu: %s" % act["time"].replace("T", " ")]
        jpg = _encode_jpeg(path, lines)
        if jpg is None:
            print("[WARN] Foto %s tidak ditemukan, dikirim tanpa gambar: %s" % (act["type"], path))
            continue
        fields.append(("ActivityImages[%d].TagNumber" % j, (None, str(tag_number))))
        files.append(("ActivityImages[%d].Image" % j, (os.path.basename(path), jpg, "image/jpeg")))
        files_info.append(("ActivityImages[%d].Image" % j, os.path.basename(path), len(jpg)))
        j += 1

    if config.DRY_RUN:
        out_dir = os.path.join(config.BASE_DIR, "dry_run", datetime.now().strftime("%Y%m%d_%H%M%S"))
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "InspectionData.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        for key, (name, blob, _mime) in files:
            with open(os.path.join(out_dir, "%s_%s" % (key.split("]")[0].split("[")[1], name)), "wb") as f:
                f.write(blob)
        print("[DRY-RUN] Tidak dikirim ke server. Hasil disimpan di: %s" % out_dir)
        return True

    headers = {"x-api-key": config.API_KEY}          # Authentication: x-api-key (wajib)
    t0 = time.time()
    try:
        req = requests.Request("POST", config.API_URL, headers=headers, files=fields + files)
        session = requests.Session()
        prepared = session.prepare_request(req)   # Content-Type multipart + boundary dibuat di sini
        _dbg_request(prepared, payload, files_info)
        _dbg("  x-api-key = %s" % _mask(config.API_KEY))
        resp = session.send(prepared, timeout=config.API_TIMEOUT)
    except requests.exceptions.Timeout as e:
        _dbg("GAGAL: timeout setelah %.1f dtk (API_TIMEOUT=%s): %s" % (time.time() - t0, config.API_TIMEOUT, e))
        _dbg(traceback.format_exc())
        return _fail("Server tidak menjawab dalam %s dtk (%s)." % (config.API_TIMEOUT, config.API_URL))
    except requests.exceptions.ConnectionError as e:
        _dbg("GAGAL: tidak bisa terhubung ke %s -- cek IP/port server, jaringan, firewall: %s" % (config.API_URL, e))
        _dbg(traceback.format_exc())
        return _fail("Tidak bisa menghubungi server (%s): %s" % (config.API_URL, e))
    except Exception as e:
        _dbg("GAGAL: %s: %s" % (type(e).__name__, e))
        _dbg(traceback.format_exc())
        return _fail("Tidak bisa menghubungi server (%s): %s" % (config.API_URL, e))
    _dbg_response(resp, time.time() - t0)

    if 200 <= resp.status_code < 300:
        print("[UPLOAD] Berhasil: %d aktivitas, %d gambar. Respons: %s"
              % (len(payload["activities"]), j, resp.text[:200]))
        return True
    return _fail("Server menolak (HTTP %d): %s" % (resp.status_code, resp.text[:300]))