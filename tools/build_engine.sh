#!/bin/bash
# Bangun file TensorRT (.engine) dari .onnx. JALANKAN DI JETSON yang akan memakainya
# (engine terikat ke versi TensorRT + GPU perangkat ini -- engine dari PC tidak bisa dipakai).
#
#   bash tools/build_engine.sh models/yolov8n-pose.onnx          # FP16 (default, disarankan di Nano)
#   PRECISION=fp32 bash tools/build_engine.sh models/yolov8n-pose.onnx
#
# Hasil: models/yolov8n-pose.engine  -> isi POSE_MODEL_PATH di config.py.
# Build memakan beberapa menit dan banyak RAM: tutup aplikasi lain dan aktifkan swap dulu.
set -e
ONNX="${1:?Pemakaian: bash tools/build_engine.sh models/xxx.onnx}"
ENGINE="${ONNX%.onnx}.engine"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"   # lokasi bawaan JetPack
[ -x "$TRTEXEC" ] || { echo "trtexec tidak ditemukan di $TRTEXEC (set TRTEXEC=/path/ke/trtexec)"; exit 1; }
FLAGS="--workspace=1024"                               # MiB (flag untuk TensorRT 8.2 / JetPack 4.6)
[ "${PRECISION:-fp16}" = "fp16" ] && FLAGS="$FLAGS --fp16"
"$TRTEXEC" --onnx="$ONNX" --saveEngine="$ENGINE" $FLAGS
echo "Selesai: $ENGINE"
