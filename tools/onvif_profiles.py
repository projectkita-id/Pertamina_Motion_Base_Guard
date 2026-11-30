#!/usr/bin/env python3
"""Tampilkan semua profil ONVIF kamera (nama, resolusi, codec, fps, URL RTSP) dan profil mana yang akan dipakai.
Jalankan dari folder proyek:  python3 tools/onvif_profiles.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config
from widgets import onvif_camera as oc

entries = oc.list_profiles()
infos = [e[0] for e in entries]
chosen = oc.pick_profile(infos, getattr(config, "ONVIF_PROFILE", "auto"))
print("\nKamera %s:%s  (ONVIF_PROFILE = %r)\n" % (config.ONVIF_IP, config.ONVIF_PORT, getattr(config, "ONVIF_PROFILE", "auto")))
for i, (inf, uri, _p) in enumerate(entries):
    mark = "  <== DIPAKAI" if i == chosen else ""
    print("[%d] %-20s %4dx%-4d %-5s fps=%-3s bitrate=%-6s%s" % (
        i, inf["name"], inf["width"], inf["height"], inf["codec"] or "?", inf["fps"], inf["bitrate"], mark))
    print("     %s" % uri)
print("\nIsi di config.py: ONVIF_PROFILE = 0/1/... (nomor) atau potongan nama, atau \"auto\".")
