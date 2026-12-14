# Fire & Smoke Lab — GUI

Aplikasi segmentasi area api dan asap menggunakan
YOLOv8n-Seg dan Streamlit.

## Model

Bobot terbaik hasil pelatihan pada epoch ke-6
telah tersedia pada:

```text
models/best.pt
```

Tidak diperlukan pelatihan ulang untuk menjalankan aplikasi.

## Instalasi

Jalankan perintah berikut dari folder gui:

```bash
python -m pip install -r requirements.txt
```

## Menjalankan Aplikasi

```bash
python -m streamlit run app.py
```

Buka http://localhost:8501 melalui browser.

## Fitur

- Segmentasi Fire dan Smoke.
- Visualisasi mask, bounding box, dan centroid.
- Ekstraksi fitur geometris.
- Pengaturan parameter inferensi.
- Ekspor PNG dan CSV.

Untuk informasi dataset, metode, dan hasil evaluasi,
lihat [README utama](../README.md).
