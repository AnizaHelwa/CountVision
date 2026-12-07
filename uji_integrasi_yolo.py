"""Uji integrasi mode YOLO: bandingkan hasil website dengan acuan M3 (5 foto validasi).

Jalankan dari ROOT repositori:   python uji_integrasi_yolo.py
Butuh: app/models/best.pt dan app/models/validation_samples/ (salin isi M3_deployment/app/models/),
paket ultralytics, dan foto asli di M1/data/raw/ (untuk uji alur dari foto mentah).

Dua pemeriksaan:
  A. Input sudah P4 (gambar contoh M3)  -> jumlah harus SAMA dengan kolom predicted_count.
  B. Foto mentah -> preprocessing P4 milik website -> bandingkan piksel dengan gambar P4 contoh M3,
     dan jumlah prediksinya dengan acuan.
"""
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "M1"), str(ROOT / "app")]
from predictors import yolo            # noqa: E402

folder = ROOT / "app" / "models" / "validation_samples"
if not (folder / "predictions.csv").exists():
    sys.exit(f"Tidak ada {folder / 'predictions.csv'}. Salin isi M3_deployment/app/models/ ke app/models/.")
with (folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

hasil = []
for r in rows:
    nama = r["filename"]
    p4 = cv2.imread(str(folder / nama))
    if p4 is None:
        print(f"LEWATI {nama}: gambar tidak terbaca")
        continue
    acuan = int(r["predicted_count"])
    a = yolo.predict(p4, already_p4=True).count
    b = selisih = None
    m = re.search(r"grape_\d{3}", nama)
    raw = ROOT / "M1" / "data" / "raw" / f"{m.group(0)}.jpg" if m else None
    if raw is not None and raw.exists():
        img = cv2.imread(str(raw))
        mine = yolo.preprocess_p4(img)
        if mine.shape == p4.shape:
            selisih = float(np.abs(mine.astype(int) - p4.astype(int)).mean())
        b = yolo.predict(img).count
    hasil.append((nama[:28], acuan, a, b, selisih))

print(f"{'foto':28} {'acuan':>6} {'A:inputP4':>10} {'B:mentah':>9} {'beda_piksel':>12}")
for nama, acuan, a, b, s in hasil:
    print(f"{nama:28} {acuan:>6} {a:>10} {str(b) if b is not None else '-':>9} "
          f"{('%.2f' % s) if s is not None else '-':>12}")
n = len(hasil)
print(f"\nA (input sudah P4)   : sesuai acuan di {sum(1 for h in hasil if h[1] == h[2])}/{n} foto")
bb = [h for h in hasil if h[3] is not None]
if bb:
    print(f"B (foto mentah)      : sesuai acuan di {sum(1 for h in bb if h[1] == h[3])}/{len(bb)} foto")
ss = [h[4] for h in hasil if h[4] is not None]
if ss:
    print(f"Selisih piksel rata-rata (skala 0-255) preprocessing website vs M3: {np.mean(ss):.2f}")
