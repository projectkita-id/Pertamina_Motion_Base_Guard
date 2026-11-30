"""
Deteksi orang + klasifikasi postur (Berdiri / Menunduk / Jongkok)
dari keypoint YOLOv8-pose (inferensinya ada di detection/pose_engine.py).

Pendekatan:
1. YOLOv8-pose mendeteksi orang + 17 keypoint tubuh (format COCO).
2. Hitung sudut lutut (hip-knee-ankle) dan sudut pinggang (shoulder-hip-knee).
3. Klasifikasikan postur berdasarkan kombinasi kedua sudut tsb.

Index keypoint COCO (urutan output YOLOv8-pose):
0: nose, 1: left_eye, 2: right_eye, 3: left_ear, 4: right_ear,
5: left_shoulder, 6: right_shoulder, 7: left_elbow, 8: right_elbow,
9: left_wrist, 10: right_wrist, 11: left_hip, 12: right_hip,
13: left_knee, 14: right_knee, 15: left_ankle, 16: right_ankle
"""

import numpy as np

KP = {
    "l_shoulder": 5, "r_shoulder": 6,
    "l_hip": 11, "r_hip": 12,
    "l_knee": 13, "r_knee": 14,
    "l_ankle": 15, "r_ankle": 16,
}

CONF_THRESHOLD = 0.35  # keypoint dianggap valid jika confidence di atas ini


def angle_between(a, b, c):
    """Sudut di titik b, dibentuk oleh garis b-a dan b-c (dalam derajat)."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def pick_side(kpts, confs, side):
    """Pilih sisi kiri/kanan yang keypoint-nya lebih confident & lengkap."""
    idxs = [KP[f"{side}_shoulder"], KP[f"{side}_hip"], KP[f"{side}_knee"], KP[f"{side}_ankle"]]
    if all(confs[i] > CONF_THRESHOLD for i in idxs):
        return [kpts[i] for i in idxs]
    return None


def classify_posture(kpts, confs):
    """
    Klasifikasi bertingkat (graceful degradation) tergantung keypoint
    mana saja yang berhasil terdeteksi dengan confidence cukup:

    Tier 1 (paling akurat): bahu+pinggul+lutut+pergelangan kaki terlihat
        -> pakai sudut lutut & sudut pinggang
    Tier 2 (kaki tertutup/occluded, umum terjadi di CCTV):
        bahu+pinggul terlihat -> pakai sudut kemiringan badan
        (bahu-pinggul) terhadap garis vertikal
    Tier 3: keypoint tidak cukup -> None ("tidak jelas"), lebih baik
        jujur tidak tahu daripada menebak dari data yang tidak lengkap.

    Return: (label, angle_utama, tier, detail_str)
    """
    side_data = pick_side(kpts, confs, "l") or pick_side(kpts, confs, "r")
    if side_data is not None:
        shoulder, hip, knee, ankle = side_data
        knee_angle = angle_between(hip, knee, ankle)
        hip_angle = angle_between(shoulder, hip, knee)

        if knee_angle < 130:
            label = "Jongkok"
        elif hip_angle < 145:
            label = "Menunduk/Membungkuk"
        else:
            label = "Berdiri"
        return label, knee_angle, 1, f"lutut:{knee_angle:.0f} pinggang:{hip_angle:.0f}"

    # Tier 2: hanya bahu+pinggul yang terlihat (kaki occluded)
    for side in ("l", "r"):
        s_idx, h_idx = KP[f"{side}_shoulder"], KP[f"{side}_hip"]
        if confs[s_idx] > CONF_THRESHOLD and confs[h_idx] > CONF_THRESHOLD:
            shoulder, hip = kpts[s_idx], kpts[h_idx]
            dx = shoulder[0] - hip[0]
            dy = shoulder[1] - hip[1]  # y ke bawah positif di gambar
            # sudut torso terhadap garis vertikal (0 = tegak lurus berdiri)
            torso_tilt = np.degrees(np.arctan2(abs(dx), abs(dy) + 1e-6))
            if torso_tilt > 40:
                label = "Menunduk/Membungkuk"
            else:
                label = "Berdiri (kaki tak terlihat)"
            return label, torso_tilt, 2, f"kemiringan torso:{torso_tilt:.0f}"

    return None, None, 3, "keypoint tidak cukup"


COLORS = {
    "Berdiri": (0, 200, 0),
    "Menunduk/Membungkuk": (0, 165, 255),
    "Jongkok": (0, 0, 255),
}

SKELETON = [
    (5, 6), (5, 11), (6, 12), (11, 12),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
]
