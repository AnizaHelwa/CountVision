"""Mode 3: YOLO11n varian P4 (milik M3), sesuai M3/INTEGRASI_WEB.md.

Bobot : app/models/best.pt  (salinan P4_best.pt; salin isi M3_deployment/app/models/ ke app/models/)
Alur  : foto -> preprocessing P4 (resize 1024, gamma 1,4, CLAHE di L, bilateral, sharpening, lalu
        JPEG kualitas 95) -> YOLO (imgsz 640, conf 0,50, NMS IoU 0,70, max_det 300, CPU).
Model P4 TIDAK memakai mask segmentasi. Jangan menjalankan preprocessing P4 dua kali: untuk gambar yang
sudah P4 pakai already_p4=True.
Parameter di atas diambil dari dokumen M3; fungsi M3 sendiri (inference.py) belum dipakai langsung.
Kesetaraannya diperiksa oleh uji_integrasi_yolo.py.
"""
from functools import lru_cache
from pathlib import Path

import cv2

import preprocess as pp                    # dari folder M1/
from grape_pipeline import VARIANTS         # varian P4 = preprocessing yang sama dengan M3

from .common import Hasil, ModelBelumTersedia

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best.pt"
CONF_DEFAULT, IMGSZ, IOU, MAX_DET, DEVICE = 0.50, 640, 0.70, 300, "cpu"
JPEG_QUALITY = 95


def tersedia():
    return MODEL_PATH.exists()


@lru_cache(maxsize=1)
def _muat():
    from ultralytics import YOLO
    return YOLO(str(MODEL_PATH))


def preprocess_p4(img_bgr):
    img = pp.preprocess(img_bgr, pp.get_config(**VARIANTS["P4"]))
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])   # data latih berformat JPEG
    return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else img


def predict(img_bgr, conf=CONF_DEFAULT, already_p4=False):
    if not MODEL_PATH.exists():
        raise ModelBelumTersedia("Mode YOLO belum tersedia: file app/models/best.pt tidak ditemukan "
                                 "(salin isi M3_deployment/app/models/ ke app/models/).")
    try:
        model = _muat()
    except ImportError:
        raise ModelBelumTersedia("Paket 'ultralytics' belum terpasang (pip install ultralytics).")
    masukan = img_bgr if already_p4 else preprocess_p4(img_bgr)
    res = model.predict(masukan, conf=conf, iou=IOU, imgsz=IMGSZ, max_det=MAX_DET,
                        device=DEVICE, verbose=False)[0]
    boxes = [tuple(float(v) for v in b) for b in res.boxes.xyxyn.cpu().numpy()]
    tampil = masukan if already_p4 else pp.resize_max(img_bgr, 1024)     # tampilkan gambar asli, bukan hasil P4
    return Hasil(img=tampil, boxes=boxes, info={"model": "YOLO11n (P4)", "conf": conf, "iou": IOU, "imgsz": IMGSZ})
