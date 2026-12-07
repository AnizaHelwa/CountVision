"""diagnosis_tandan.py - di mana pipeline M1 (P0 + B1) kehilangan buah? HANYA membaca, tidak mengubah apa pun.

Jalankan dari dalam folder M1/:   python diagnosis_tandan.py
Memakai TRAIN dan VAL saja (test tidak disentuh). Untuk tiap kotak label (GT) ditentukan penyebabnya:
  cocok          : ada kotak prediksi dengan IoU >= 0,3
  hilang_mask    : titik tengah buah TIDAK ada di mask  -> masalah pembuatan mask (warna)
  tak_terpisah   : titik tengah ada di mask, tetapi tak ada kotak yang cocok -> masalah pemisahan/lokalisasi
"""
import cv2
import numpy as np
import pandas as pd

import counting as ct
import evaluate as ev
import preprocess as pp
from grape_pipeline import FINAL_PARAMS

IOU = 0.3
sp = pd.read_csv("data/splits/split.csv")
sp = sp[sp["split"].isin(["train", "val"])]
gt = ev.load_gt()
cfg = pp.FINAL_CONFIG

rows, fp_rows = [], []
for r in sp.itertuples():
    img = cv2.imread(f"data/raw/{r.filename}")
    img = pp.resize_max(img, 1024)
    mask = pp.make_mask(pp.preprocess(img, cfg), cfg)
    H, W = mask.shape
    boxes = ct.count_b1(mask, **FINAL_PARAMS)
    pred = np.array([(x1 / W, y1 / H, x2 / W, y2 / H) for x1, y1, x2, y2 in boxes], float).reshape(-1, 4)
    g = gt[r.filename]
    iou = ev.iou_matrix(g, pred)
    terbaik = iou.max(1) if pred.size else np.zeros(len(g))
    cx = np.clip(((g[:, 0] + g[:, 2]) / 2 * W).astype(int), 0, W - 1)
    cy = np.clip(((g[:, 1] + g[:, 3]) / 2 * H).astype(int), 0, H - 1)
    di_mask = mask[cy, cx] > 0
    for i in range(len(g)):
        sebab = "cocok" if terbaik[i] >= IOU else ("tak_terpisah" if di_mask[i] else "hilang_mask")
        rows.append(dict(filename=r.filename, split=r.split, domain=r.domain, sebab=sebab))
    # kotak prediksi yang menutup >= 2 titik tengah buah = buah yang tergabung
    gabung = 0
    for p in pred:
        in_box = ((g[:, 0] + g[:, 2]) / 2 > p[0]) & ((g[:, 0] + g[:, 2]) / 2 < p[2]) & \
                 ((g[:, 1] + g[:, 3]) / 2 > p[1]) & ((g[:, 1] + g[:, 3]) / 2 < p[3])
        gabung += int(in_box.sum() >= 2)
    palsu = int((iou.max(0) < IOU).sum()) if pred.size and len(g) else len(pred)
    fp_rows.append(dict(filename=r.filename, split=r.split, domain=r.domain, n_gt=len(g),
                        n_pred=len(pred), palsu=palsu, kotak_gabungan=gabung))

D = pd.DataFrame(rows)
F = pd.DataFrame(fp_rows)
pd.set_option("display.width", 160)
for kunci in (["split", "domain"], ["domain"]):
    t = pd.crosstab([D[k] for k in kunci], D["sebab"], normalize="index").round(3) * 100
    t.insert(0, "n_buah", D.groupby(kunci).size())
    print(f"\n=== Penyebab buah tidak ditemukan (% dari buah berlabel), per {'/'.join(kunci)} ===")
    print(t.to_string())
g2 = F.groupby("domain").agg(foto=("filename", "count"), buah_gt=("n_gt", "sum"), kotak_pred=("n_pred", "sum"),
                             kotak_palsu=("palsu", "sum"), kotak_gabungan=("kotak_gabungan", "sum"))
print("\n=== Kotak prediksi: palsu (tanpa buah yang cocok) dan kotak gabungan (menutup >= 2 buah) ===")
print(g2.to_string())
D.to_csv("hasil_diagnosis_tandan_per_buah.csv", index=False)
print("\nTersimpan: hasil_diagnosis_tandan_per_buah.csv")
