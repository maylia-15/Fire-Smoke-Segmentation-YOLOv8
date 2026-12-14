"""Fire & Smoke Lab — redesigned GUI for YOLOv8n-seg epoch-6 model."""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from src.core import (
    COLORS, class_index, instance_features, instances_from_yolo_result,
    overlay_masks, union_masks,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "best.pt"
st.set_page_config(page_title="Fire & Smoke Lab | YOLOv8-Seg", page_icon="🔥", layout="wide", initial_sidebar_state="expanded")

st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root {--orange:#ff8058;--cyan:#68d9e8}
html, body, [class*="css"] {font-family:'DM Sans',sans-serif}
.stApp {background:radial-gradient(ellipse 950px 400px at 75% 0%, rgba(33,121,144,.18), transparent 70%),#0b111b;color:#ecf5fc}
[data-testid="stSidebar"] {background:#111b29;border-right:1px solid #243446}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif;letter-spacing:-.025em}
h1{font-size:2.35rem!important;margin:.35rem 0 0!important}
.block-container{max-width:1500px;padding-top:2rem;padding-bottom:3rem}
.hero{border:1px solid #30445a;border-radius:22px;padding:26px 30px;background:linear-gradient(115deg,#17283b 10%,#112738 70%,#103346);margin-bottom:24px}
.eyebrow{font-size:.75rem;color:#86d5e5;letter-spacing:.15em;font-weight:700;text-transform:uppercase}
.hero p{color:#a8becf;margin:9px 0 0;line-height:1.65}
.metric-card{min-height:116px;border:1px solid #2a3d51;border-radius:18px;background:#162334;padding:18px 21px}
.metric-label{font-size:.77rem;text-transform:uppercase;letter-spacing:.09em;color:#a5bbcd}
.metric-value{font-family:'Space Grotesk';font-size:2.15rem;font-weight:700;margin-top:8px;line-height:1.1}
.metric-foot{font-size:.77rem;color:#91aabb;margin-top:7px}
.section-kicker{font-size:.76rem;letter-spacing:.11em;text-transform:uppercase;color:#83cdda;font-weight:700;padding-top:15px}
.stButton>button[kind="primary"], .stDownloadButton>button[kind="primary"]{background:#f58261;color:#07121c;border:none;font-weight:700}
[data-testid="stFileUploader"] {border-radius:18px}
[data-testid="stDataFrame"]{border-radius:14px;overflow:hidden}
.small-note{border-left:3px solid #f58261;padding-left:12px;color:#b9c8d5;font-size:.85rem;line-height:1.6;margin-top:17px}
[data-testid="stImage"] img{border-radius:14px}
</style>''', unsafe_allow_html=True)


def card(label: str, value: str, foot: str = "", color: str = "#f2f7fa"):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value" style="color:{color}">{value}</div><div class="metric-foot">{foot}</div></div>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat bobot segmentasi...")
def load_model(model_path: str):
    return YOLO(model_path)


def annotated_boxes(image: np.ndarray, instances: list[dict], names):
    arr = np.asarray(image).copy()
    by_id = {int(k): str(v).lower() for k, v in (names.items() if isinstance(names,dict) else enumerate(names))}
    for i, instance in enumerate(instances, 1):
        mask = instance["mask"]
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            continue
        cls = by_id[int(instance["class_id"])]
        color = COLORS.get(cls, (170, 125, 230))
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        cx, cy = int(round(xs.mean())), int(round(ys.mean()))
        thick = max(2, min(arr.shape[:2]) // 320)
        cv2.rectangle(arr, (x0, y0), (x1, y1), color, thick)
        cv2.drawMarker(arr, (cx, cy), color, cv2.MARKER_CROSS, 13, 2)
        cv2.putText(arr, f"{cls.upper()} #{i}  {instance['confidence']:.2f}",
                    (x0, max(18, y0 - 9)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(.45, min(arr.shape[:2]) / 850), color, 2, cv2.LINE_AA)
    return arr


def png_bytes(arr: np.ndarray):
    file = io.BytesIO()
    Image.fromarray(arr).save(file, format="PNG")
    return file.getvalue()


with st.sidebar:
    st.markdown('### 🔥 Fire & Smoke Lab')
    st.caption("Computer Vision · UAS Pengolahan Citra Digital")
    st.divider()
    st.markdown("##### ⚙️ Pengaturan model")
    model_input = st.text_input("Lokasi bobot `best.pt`", value=str(DEFAULT_MODEL), help="Salin bobot epoch 6 ke models/best.pt, atau masukkan lokasi lokal bobot.")
    conf = st.slider("Confidence minimum", min_value=.05, max_value=.95, value=.25, step=.05)
    iou = st.slider("NMS IoU", min_value=.10, max_value=.95, value=.70, step=.05)
    imgsz = st.selectbox("Resolusi inferensi", [320,416,512,640], index=0)
    st.divider()
    st.markdown("##### 🎨 Legenda")
    st.markdown('🟠 **Fire** — Area api  \n🔵 **Smoke** — Area asap')
    st.caption("Model: YOLOv8n-Seg • Checkpoint terbaik epoch 6")
    st.markdown('<div class="small-note">Aplikasi ini untuk demonstrasi akademik, bukan sistem peringatan kebakaran. Area ditampilkan dalam piksel, bukan m².</div>', unsafe_allow_html=True)

st.markdown('''<div class="hero"><div class="eyebrow">Computer vision / Deep learning / Instance segmentation</div>
<h1>Fire &amp; Smoke <span style="color:#ff9977">Intelligence</span></h1>
<p>Eksplorasi area api dan asap pada citra digital melalui segmentasi YOLOv8n-Seg, visualisasi mask, dan pengukuran fitur geometris.</p></div>''', unsafe_allow_html=True)

st.markdown('<div class="section-kicker">01 / Input image</div>', unsafe_allow_html=True)
file = st.file_uploader("Pilih gambar untuk dianalisis", type=["jpg", "jpeg", "png"], help="Unggah foto api atau asap. Inferensi berlangsung di perangkat yang menjalankan Streamlit.")

if file is None:
    st.info("Unggah satu gambar untuk mulai. Pastikan bobot epoch 6 sudah ditempatkan di folder `models/best.pt`.")
    st.stop()

model_path = Path(model_input).expanduser()
if not model_path.is_file():
    st.error(f"Model tidak ditemukan: `{model_path}`. Unduh best.pt dari folder training Google Drive, lalu salin ke `models/best.pt`.")
    st.stop()

try:
    img = Image.open(io.BytesIO(file.getvalue())).convert("RGB")
    if img.width * img.height > 24_000_000:
        st.error("Resolusi gambar terlalu besar. Gunakan gambar maksimal 24 megapiksel.")
        st.stop()
    original = np.asarray(img)
    h, w = original.shape[:2]
    model = load_model(str(model_path.resolve()))
    idx = class_index(model.names)
    with st.spinner("Mendeteksi area api dan asap..."):
        r = model.predict(source=original[:, :, ::-1].copy(), conf=conf, iou=iou, imgsz=imgsz, retina_masks=True, verbose=False)[0]
        instances = instances_from_yolo_result(r, w, h)
    overlay = overlay_masks(original, instances, model.names)
    annotated = annotated_boxes(original, instances, model.names)
    details = instance_features(instances, model.names)
    union = union_masks(instances, w, h, nclasses=2)
except Exception as exc:
    st.error("Gagal menjalankan inferensi. Pastikan bobot kompatibel dan file gambar valid.")
    st.exception(exc)
    st.stop()

fire_rows = [x for x in details if x['kelas'].strip().lower() == 'fire']
smoke_rows = [x for x in details if x['kelas'].strip().lower() == 'smoke']
fire_area = int(np.count_nonzero(union[idx['fire']]))
smoke_area = int(np.count_nonzero(union[idx['smoke']]))

st.markdown('<div class="section-kicker">02 / Live analysis</div>', unsafe_allow_html=True)
cols = st.columns(4, gap="medium")
with cols[0]: card("Objek terdeteksi", str(len(details)), "Total instance")
with cols[1]: card("Area Fire", f"{fire_area / (w*h) * 100:.2f}%", f"{len(fire_rows)} objek • {fire_area:,} px", "#ff9977")
with cols[2]: card("Area Smoke", f"{smoke_area / (w*h) * 100:.2f}%", f"{len(smoke_rows)} objek • {smoke_area:,} px", "#83d9ee")
with cols[3]: card("Resolusi input", f"{w} × {h}", f"Confidence ≥ {conf:.2f}")

st.markdown('<div class="section-kicker">03 / Visual comparison</div>', unsafe_allow_html=True)
tabs = st.tabs(["◉  Mask segmentasi", "▣  Bounding box & centroid", "◫  Citra asli"])
with tabs[0]:
    st.image(overlay, caption="Prediksi mask — fire (oranye) dan smoke (biru)", use_container_width=True)
with tabs[1]:
    st.image(annotated, caption="Kotak pembatas, label confidence, dan tanda centroid", use_container_width=True)
with tabs[2]:
    st.image(original, caption="Citra input tanpa anotasi", use_container_width=True)

st.markdown('<div class="section-kicker">04 / Geometric features</div>', unsafe_allow_html=True)
st.subheader("Data objek tersegmentasi")
if details:
    df = pd.DataFrame(details)
    st.dataframe(df, use_container_width=True, hide_index=True)
else:
    df = pd.DataFrame(columns=["instance", "kelas", "confidence", "luas_mask_px", "rasio_area_persen", "centroid_x_px", "centroid_y_px"])
    st.warning("Tidak ada mask yang terdeteksi pada ambang confidence ini. Ini tidak membuktikan gambar bebas api atau asap.")

summary = pd.DataFrame([
    {"kelas": "fire", "jumlah_instance": len(fire_rows), "area_union_px": fire_area, "area_union_persen": round(fire_area/(w*h)*100, 4)},
    {"kelas": "smoke", "jumlah_instance": len(smoke_rows), "area_union_px": smoke_area, "area_union_persen": round(smoke_area/(w*h)*100, 4)},
])
with st.expander("Lihat ringkasan luas gabungan per kelas"):
    st.dataframe(summary, hide_index=True, use_container_width=True)
    st.caption("Area union menghindari penghitungan ganda antar-instance dalam kelas yang sama. Luas antar-kelas dapat saling tumpang tindih.")

st.markdown('<div class="section-kicker">05 / Export analysis</div>', unsafe_allow_html=True)
d1, d2, d3, d4 = st.columns(4)
with d1: st.download_button("↓ Overlay PNG", png_bytes(overlay), file_name="fire_smoke_overlay.png", mime="image/png", use_container_width=True)
with d2: st.download_button("↓ Bounding box PNG", png_bytes(annotated), file_name="fire_smoke_bbox_centroid.png", mime="image/png", use_container_width=True)
with d3: st.download_button("↓ Fitur CSV", df.to_csv(index=False).encode('utf-8-sig'), file_name="fitur_geometris.csv", mime="text/csv", use_container_width=True)
with d4: st.download_button("↓ Ringkasan CSV", summary.to_csv(index=False).encode('utf-8-sig'), file_name="ringkasan_area.csv", mime="text/csv", use_container_width=True)

st.caption("Prediksi model ≠ ground truth. Aplikasi ini tidak menghitung IoU, Dice, atau mask mAP tanpa anotasi referensi.")
