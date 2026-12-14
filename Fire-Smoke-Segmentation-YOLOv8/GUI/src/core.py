"""Fungsi inti segmentasi api/asap: anotasi, mask, fitur, dan evaluasi pixel-level.

Metrik di modul ini merupakan *pixel-level class-union metrics*, BUKAN mask-mAP
atau instance-matching AP. Tiap kelas diuji terhadap gabungan piksel instance.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLORS = {"fire": (250, 95, 65), "smoke": (59, 193, 213)}  # RGB


def class_index(names: list[str] | dict[Any, str]) -> dict[str, int]:
    """Cari indeks aktual dari data.yaml / model.names (jangan hardcode urutan)."""
    if isinstance(names, dict):
        indexed = {int(k): str(v) for k, v in names.items()}
    else:
        indexed = {i: str(v) for i, v in enumerate(names)}
    norm = {v.strip().lower(): k for k, v in indexed.items()}
    if set(norm) != {"fire", "smoke"} or len(indexed) != 2:
        raise ValueError(f"Dataset harus memuat tepat dua kelas fire/smoke, ditemukan: {indexed}")
    return norm


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder citra tidak ditemukan: {folder}")
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED_EXT)


def label_path(image_path: Path) -> Path:
    """.../test/images/a.jpg -> .../test/labels/a.txt"""
    return image_path.parent.parent / "labels" / (image_path.stem + ".txt")


def polygons_from_text(text: str, width: int, height: int, nclasses: int = 2):
    """Ambil label YOLO-seg: <class> <x1> <y1> <x2> <y2> ... (normalized)."""
    polygons: list[tuple[int, np.ndarray]] = []
    for line_no, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        cols = line.split()
        if len(cols) < 7 or (len(cols) - 1) % 2:
            raise ValueError(f"Baris label {line_no}: polygon perlu >= 3 titik XY")
        try:
            raw_class = float(cols[0]); cls = int(raw_class)
            if raw_class != cls or cls < 0 or cls >= nclasses:
                raise ValueError("kelas tidak dikenal")
            values = np.array([float(c) for c in cols[1:]], dtype=np.float64).reshape(-1, 2)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"Baris label {line_no}: kelas/koordinat tidak valid") from exc
        if not np.isfinite(values).all() or np.any(values < -1e-5) or np.any(values > 1 + 1e-5):
            raise ValueError(f"Baris label {line_no}: koordinat harus 0..1")
        values = np.clip(values, 0, 1)
        points = np.rint(values * np.array([width - 1, height - 1])).astype(np.int32)
        polygons.append((cls, points))
    return polygons


def masks_from_polygons(text: str, width: int, height: int, nclasses: int = 2) -> dict[int, np.ndarray]:
    masks = {c: np.zeros((height, width), dtype=bool) for c in range(nclasses)}
    for cls, points in polygons_from_text(text, width, height, nclasses):
        layer = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(layer, [points.reshape((-1, 1, 2))], 1)
        masks[cls] |= layer.astype(bool)
    return masks


def normalize_instance_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask.shape != (height, width):
        mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    return mask > 0.5


def instances_from_yolo_result(result: Any, width: int, height: int) -> list[dict[str, Any]]:
    """Ultralytics result -> mask pada resolusi citra ORIGINAL (retina_masks=True)."""
    if result.masks is None or result.boxes is None:
        return []
    masks = result.masks.data.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy().astype(int)
    confidences = result.boxes.conf.cpu().numpy()
    if len(masks) != len(classes):
        raise ValueError("Jumlah prediksi mask dan class tidak sama")
    result_list = []
    for cls, conf, mask in zip(classes, confidences, masks):
        b = normalize_instance_mask(mask, width, height)
        if not np.any(b):
            continue
        result_list.append({"class_id": int(cls), "confidence": float(conf), "mask": b})
    return result_list


def union_masks(instances: list[dict[str, Any]], width: int, height: int, nclasses: int = 2):
    output = {c: np.zeros((height, width), dtype=bool) for c in range(nclasses)}
    for item in instances:
        c = int(item["class_id"])
        if c not in output:
            raise ValueError(f"class prediksi tak dikenal: {c}")
        output[c] |= normalize_instance_mask(item["mask"], width, height)
    return output


def instance_features(instances: list[dict[str, Any]], names: list[str] | dict[Any, str]):
    indexed = ({int(k): str(v) for k, v in names.items()} if isinstance(names, dict)
               else {i: str(v) for i, v in enumerate(names)})
    rows = []
    for i, item in enumerate(instances, 1):
        mask = item["mask"]
        yy, xx = np.nonzero(mask)
        if not len(xx):
            continue
        x0, y0, x1, y1 = int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())
        h, w = mask.shape
        rows.append({
            "instance": i, "kelas": indexed[int(item["class_id"])],
            "confidence": round(float(item["confidence"]), 4),
            "luas_mask_px": int(len(xx)),
            "rasio_area_persen": round(100.0 * len(xx) / (h * w), 3),
            "centroid_x_px": round(float(xx.mean()), 2),
            "centroid_y_px": round(float(yy.mean()), 2),
            "bbox_x_px": x0, "bbox_y_px": y0,
            "bbox_lebar_px": x1 - x0 + 1, "bbox_tinggi_px": y1 - y0 + 1,
        })
    return rows


@dataclass
class PixelCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def update(self, predicted: np.ndarray, truth: np.ndarray):
        if predicted.shape != truth.shape:
            raise ValueError(f"Mask prediksi {predicted.shape} != GT {truth.shape}")
        pred, gt = predicted.astype(bool), truth.astype(bool)
        self.tp += int(np.count_nonzero(pred & gt))
        self.fp += int(np.count_nonzero(pred & ~gt))
        self.fn += int(np.count_nonzero(~pred & gt))

    def metrics(self):
        tp, fp, fn = self.tp, self.fp, self.fn
        # Jika kedua mask kosong, tidak ada objek untuk dievaluasi; jangan beri skor sempurna.
        if tp + fp + fn == 0:
            return {"IoU": None, "Dice": None, "Precision": None, "Recall": None,
                    "TP": tp, "FP": fp, "FN": fn}
        return {
            "IoU": tp / (tp + fp + fn),
            "Dice": 2 * tp / (2 * tp + fp + fn),
            # Prediksi kosong namun GT berisi objek -> Precision = 0, bukan 1.
            "Precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "Recall": tp / (tp + fn) if (tp + fn) else None,
            "TP": tp, "FP": fp, "FN": fn,
        }


def overlay_masks(image: np.ndarray, instances: list[dict[str, Any]],
                  names: list[str] | dict[Any, str], alpha: float = 0.42) -> np.ndarray:
    """Citra RGB berlapis mask aktual; tidak merekonstruksi isi citra asli."""
    image = np.asarray(image).copy()
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Citra masukan harus RGB")
    names_by_id = ({int(k): str(v) for k, v in names.items()} if isinstance(names, dict)
                   else {i: str(v) for i, v in enumerate(names)})
    out = image.copy()
    for obj in instances:
        cls_name = names_by_id[obj["class_id"]].lower()
        color = np.array(COLORS.get(cls_name, (171, 124, 250)), dtype=np.float32)
        mask = normalize_instance_mask(obj["mask"], image.shape[1], image.shape[0])
        out[mask] = (1 - alpha) * out[mask].astype(np.float32) + alpha * color
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, tuple(int(x) for x in color), 2)
        ys, xs = np.nonzero(mask)
        if len(xs):
            tag = f"{cls_name} {obj['confidence']:.2f}"
            cv2.putText(out, tag, (int(xs.min()), max(20, int(ys.min()) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.42, min(image.shape[:2]) / 800),
                        (255, 255, 255), 2, cv2.LINE_AA)
    return out


def paired_visual(original: np.ndarray, output: np.ndarray) -> Image.Image:
    h, w = original.shape[:2]
    max_side = 900
    scale = min(1, max_side / max(w, h))
    sw, sh = int(w * scale), int(h * scale)
    pad, bar = 24, 58
    panel = Image.new("RGB", (sw * 2 + 3 * pad, sh + bar + 2 * pad), (240, 245, 249))
    a = Image.fromarray(original).resize((sw, sh))
    b = Image.fromarray(output).resize((sw, sh))
    panel.paste(a, (pad, bar + pad))
    panel.paste(b, (sw + 2 * pad, bar + pad))
    draw = __import__("PIL.ImageDraw", fromlist=["ImageDraw"]).Draw(panel)
    draw.text((pad, 18), "SEBELUM / CITRA INPUT", fill=(30, 48, 64))
    draw.text((sw + 2 * pad, 18), "SESUDAH / MASK YOLOv8-Seg", fill=(30, 48, 64))
    return panel
