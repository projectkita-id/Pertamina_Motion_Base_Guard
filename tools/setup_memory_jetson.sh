#!/bin/bash
# Siapkan Jetson Nano 4 GB supaya tidak membeku saat RAM habis. Jalankan SEKALI:  sudo bash tools/setup_memory_jetson.sh
#   1. swapfile 4 GB di disk (kalau belum ada)      -- cadangan saat RAM penuh
#   2. swappiness rendah                            -- swap dipakai hanya kalau benar-benar perlu
#   3. earlyoom                                     -- bunuh proses yang paling rakus SEBELUM sistem membeku
set -e
[ "$(id -u)" -eq 0 ] || { echo "Jalankan dengan sudo."; exit 1; }

SWAPFILE=/swapfile
SIZE_GB=${SIZE_GB:-4}
if ! swapon --show | grep -q "$SWAPFILE"; then
    avail_gb=$(df --output=avail -BG / | tail -1 | tr -dc '0-9')
    if [ "$avail_gb" -le $((SIZE_GB + 2)) ]; then
        echo "Disk kosong cuma ${avail_gb} GB -- swapfile ${SIZE_GB} GB dilewati (set SIZE_GB lebih kecil)."
    else
        echo "Membuat swapfile ${SIZE_GB} GB ..."
        fallocate -l ${SIZE_GB}G $SWAPFILE
        chmod 600 $SWAPFILE
        mkswap $SWAPFILE
        swapon $SWAPFILE
        grep -q "^$SWAPFILE" /etc/fstab || echo "$SWAPFILE none swap sw 0 0" >> /etc/fstab
    fi
else
    echo "Swapfile sudah aktif."
fi

echo "vm.swappiness=20" > /etc/sysctl.d/99-pertamina-mem.conf
sysctl -p /etc/sysctl.d/99-pertamina-mem.conf >/dev/null

echo "Memasang earlyoom ..."
apt-get install -y earlyoom
# bunuh bila RAM tersedia < 5% DAN swap tersedia < 10%; utamakan membunuh browser/IDE, JANGAN aplikasi ini
cat > /etc/default/earlyoom <<'CFG'
EARLYOOM_ARGS="-m 5 -s 10 -r 60 --prefer '(chromium|firefox|code|gedit)' --avoid '(Xorg|gnome-shell|systemd|sshd)'"
CFG
systemctl enable --now earlyoom
systemctl restart earlyoom

echo; free -h; swapon --show
echo "Selesai. (Tip: matikan program lain & tab browser saat aplikasi berjalan.)"
