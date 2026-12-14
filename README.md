# 🔥 Fire & Smoke Lab

### Segmentasi Area Api dan Asap pada Citra Digital Menggunakan YOLOv8-Seg dan Ekstraksi Fitur

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Instance%20Segmentation-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-27338e?logo=opencv&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google-Colab-F9AB00?logo=googlecolab&logoColor=white)

## 👩‍💻 Identitas Mahasiswa

| Keterangan | Informasi |
|---|---|
| Nama | Rabiah Riska Amaliah |
| NIM | 2410817320010 |
| Program Studi | Teknologi Informasi |
| Fakultas | Teknik |
| Universitas | Universitas Lambung Mangkurat |
| Mata Kuliah | Pengolahan Citra Digital |
| Tahun | 2026 |

## 📌 Deskripsi Proyek

Fire & Smoke Lab merupakan proyek Ujian Akhir Semester (UAS)
mata kuliah Pengolahan Citra Digital yang berfokus pada
segmentasi area api dan asap pada citra digital menggunakan
model YOLOv8n-Seg.

Berbeda dengan deteksi objek yang hanya menghasilkan
bounding box, instance segmentation menghasilkan mask
untuk merepresentasikan bentuk dan area setiap objek.

Mask hasil prediksi kemudian digunakan untuk memperoleh
informasi geometris berupa luas area, rasio area, centroid,
dan ukuran bounding box.

Hasil segmentasi dan ekstraksi fitur ditampilkan melalui
antarmuka grafis berbasis Streamlit.

## 🎯 Tujuan

- Menerapkan YOLOv8-Seg untuk segmentasi objek api dan asap.
- Mengekstraksi fitur geometris dari mask hasil prediksi.
- Mengembangkan antarmuka grafis berbasis Streamlit.
- Mengevaluasi performa segmentasi menggunakan Precision,
  Recall, mAP50, dan mAP50-95.

## 📂 Dataset

Dataset yang digunakan adalah Fire and Smoke Segmentation
versi 11 dari Roboflow Universe.

- Kelas 0: Fire
- Kelas 1: Smoke
- Jenis anotasi: Polygon
- Format anotasi: YOLO Segmentation
- Ukuran citra: 312 × 312 piksel

### Sumber Dataset

[Fire and Smoke Segmentation - Roboflow Universe](https://universe.roboflow.com/roboflow-universe-projects/fire-and-smoke-segmentation/dataset/11)

### Pembagian Dataset

| Subset | Sebelum Kurasi | Setelah Kurasi |
|---|---:|---:|
| Training | 7.050 | 6.600 |
| Validation | 40 | 40 |
| Testing | 20 | 20 |
| Total | 7.110 | 6.660 |

Audit dataset dilakukan menggunakan SHA-256 dan Difference
Hash (dHash) untuk mengidentifikasi kandidat kemiripan
citra antar-subset.

Sebanyak 450 citra training dari sembilan keluarga citra
dikeluarkan untuk mengurangi potensi data leakage.

Proses kurasi merupakan langkah mitigasi dan tidak menjamin
bahwa dataset sepenuhnya bebas dari data leakage.

Dataset berukuran besar tidak disertakan dalam repository.

## ⚙️ Metode

Model yang digunakan adalah YOLOv8n-Seg dengan pendekatan
transfer learning menggunakan bobot pralatih yolov8n-seg.pt.

Model menghasilkan:

- Kelas objek Fire dan Smoke
- Confidence score
- Bounding box
- Mask segmentasi

### Konfigurasi Pelatihan

| Parameter | Nilai |
|---|---|
| Model | YOLOv8n-Seg |
| Pretrained weights | yolov8n-seg.pt |
| Training images | 6.600 |
| Validation images | 40 |
| Image size | 320 × 320 |
| Batch size | 16 |
| Maximum epochs | 50 |
| Actual epochs | 21 |
| Patience | 15 |
| Optimizer | Auto |
| Seed | 42 |
| GPU | NVIDIA Tesla T4 |
| Best checkpoint | Epoch 6 |

Pelatihan dihentikan pada epoch ke-21 melalui mekanisme
early stopping. Checkpoint terbaik pada epoch ke-6
disimpan sebagai best.pt dan digunakan dalam aplikasi.

## 🔄 Alur Pengolahan Citra

```mermaid
flowchart TD
    A[Dataset Fire and Smoke] --> B[Audit Dataset]
    B --> C[Kurasi Dataset]
    C --> D[Training YOLOv8n-Seg]
    D --> E[Validasi dan Pemilihan Checkpoint]
    E --> F[Evaluasi Kuantitatif]
    E --> G[Inferensi Citra]
    G --> H[Mask Segmentasi]
    H --> I[Ekstraksi Fitur Geometris]
    I --> J[Visualisasi GUI]
    F --> K[Analisis Hasil]
    J --> K
```

## 📊 Hasil Evaluasi

Evaluasi kuantitatif dilakukan terhadap 40 citra validasi
dengan total 97 instance ground truth.

### Evaluasi Keseluruhan

| Metrik | Bounding Box | Mask |
|---|---:|---:|
| Precision | 69,92% | 78,38% |
| Recall | 57,00% | 55,88% |
| mAP50 | 58,59% | 62,26% |
| mAP50-95 | 36,64% | 38,82% |

### Evaluasi Mask Per Kelas

| Kelas | Precision | Recall | AP50 | AP50-95 |
|---|---:|---:|---:|---:|
| Fire | 90,6% | 75,9% | 82,0% | 56,1% |
| Smoke | 66,0% | 35,9% | 42,5% | 21,6% |

Hasil evaluasi menunjukkan bahwa model memiliki performa
segmentasi yang lebih baik pada kelas Fire dibandingkan
kelas Smoke.

Nilai keseluruhan diambil dari results.csv pada epoch
ke-6, sedangkan nilai per kelas berasal dari keluaran
validasi best.pt pada notebook pelatihan.

Hasil tersebut merupakan evaluasi pada data validation,
bukan evaluasi independen pada data testing.

### Training Performance

![Training Results](results/results.png)

### Precision-Recall Curve

![Mask PR Curve](results/MaskPR_curve.png)

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

Confusion matrix menunjukkan kesalahan prediksi pada
tingkat objek, bukan pada tingkat piksel.

## 🖼️ Contoh Hasil Validasi

| Ground Truth | Prediksi Model |
|---|---|
| ![Ground Truth](results/val_batch0_labels.jpg) | ![Prediction](results/val_batch0_pred.jpg) |

Visualisasi tersebut memperlihatkan perbandingan anotasi
acuan dan prediksi model pada batch validasi.

## 📐 Ekstraksi Fitur Geometris

Fitur yang dihasilkan dari mask segmentasi meliputi:

| Fitur | Keterangan |
|---|---|
| Instance Count | Jumlah objek yang diprediksi |
| Mask Area | Jumlah piksel dalam mask |
| Area Ratio | Persentase luas mask terhadap citra |
| Centroid | Koordinat titik pusat mask |
| Bounding Box | Posisi dan dimensi kotak pembatas |

Luas mask dalam piksel tidak merepresentasikan luas
fisik kebakaran di dunia nyata.

## 💻 Graphical User Interface

Fire & Smoke Lab dikembangkan menggunakan Streamlit.

### Fitur Aplikasi

- Upload citra JPG, JPEG, dan PNG.
- Pengaturan confidence threshold.
- Pengaturan NMS IoU.
- Pengaturan resolusi inferensi.
- Visualisasi overlay mask.
- Visualisasi bounding box dan centroid.
- Informasi kelas dan confidence score.
- Tabel hasil ekstraksi fitur geometris.
- Ekspor gambar dalam format PNG.
- Ekspor informasi fitur dalam format CSV.

## 🚀 Cara Menjalankan Aplikasi

### 1. Download Repository

Klik tombol Code pada halaman GitHub, kemudian pilih
Download ZIP dan ekstrak file tersebut.

### 2. Masuk ke Folder GUI

```bash
cd Fire-Smoke-Segmentation-YOLOv8-main/gui
```

Sesuaikan nama folder dengan hasil ekstraksi repository.

### 3. Instal Dependencies

Pastikan Python telah terpasang.

```bash
python -m pip install -r requirements.txt
```

### 4. Pastikan Model Tersedia

Bobot model terbaik harus berada pada:

```text
gui/models/best.pt
```

### 5. Jalankan Streamlit

```bash
python -m streamlit run app.py
```

Buka aplikasi melalui browser:

http://localhost:8501

### Pengaturan Awal Inferensi

| Parameter | Nilai |
|---|---|
| Confidence Threshold | 0.25 |
| NMS IoU | 0.70 |
| Image Size | 320 |

## 📁 Struktur Repository

```text
Fire-Smoke-Segmentation-YOLOv8/
├── notebooks/
│   ├── 01_Audit_Dataset.ipynb
│   ├── 02_Kurasi_Dataset.ipynb
│   ├── 03_Training_YOLOv8Seg.ipynb
│   └── 04_Visualisasi_Ekstraksi_Fitur.ipynb
├── gui/
│   ├── app.py
│   ├── requirements.txt
│   ├── models/
│   │   └── best.pt
│   └── src/
│       ├── core.py
│       └── __init__.py
├── results/
│   ├── args.yaml
│   ├── results.csv
│   ├── results.png
│   ├── confusion_matrix.png
│   ├── MaskPR_curve.png
│   └── ...
├── .gitignore
└── README.md
```

Notebook disertakan bersama hasil eksekusinya.
Untuk menjalankan ulang notebook di Google Colab,
dataset dan lokasi Google Drive perlu disesuaikan
dengan lingkungan pengguna.

## ⚠️ Keterbatasan

- Performa segmentasi Smoke masih lebih rendah
  dibandingkan Fire.
- Model belum konsisten menghasilkan mask asap
  pada citra eksternal.
- Jumlah citra validasi relatif terbatas.
- Evaluasi kuantitatif pada 20 citra testing
  belum dilakukan.
- GUI belum menyediakan evaluasi terhadap ground truth.
- Aplikasi belum dirancang sebagai sistem peringatan
  kebakaran operasional.

## 💡 Insight

Jumlah data hasil augmentasi yang besar belum tentu
menjamin kemampuan generalisasi model.

Keberhasilan segmentasi juga dipengaruhi oleh karakteristik
objek, keragaman citra sumber, kualitas anotasi, dan
konfigurasi model.

Evaluasi per kelas diperlukan karena nilai rata-rata
keseluruhan dapat menutupi keterbatasan model pada
kelas tertentu.

## 🔮 Pengembangan Selanjutnya

- Menambah variasi citra sumber api dan asap.
- Meningkatkan kualitas anotasi polygon.
- Membandingkan beberapa resolusi masukan model.
- Melakukan evaluasi kuantitatif pada data testing.
- Menguji citra eksternal yang memiliki ground truth.
- Menambahkan fitur evaluasi mask pada GUI.

## 🛠️ Teknologi

- Python
- Ultralytics YOLOv8
- PyTorch
- OpenCV
- NumPy
- Pandas
- Pillow
- Streamlit
- Google Colaboratory

## 📚 Referensi dan Atribusi

- [Roboflow Universe - Fire and Smoke Segmentation](https://universe.roboflow.com/roboflow-universe-projects/fire-and-smoke-segmentation/dataset/11)
- [Ultralytics Instance Segmentation](https://docs.ultralytics.com/tasks/segment/)
- [Ultralytics Segmentation Dataset](https://docs.ultralytics.com/datasets/segment/)
- [Ultralytics Performance Metrics](https://docs.ultralytics.com/guides/yolo-performance-metrics/)
- [Streamlit Documentation](https://docs.streamlit.io/)

Dataset dan komponen model pihak ketiga mengikuti
ketentuan lisensi masing-masing sumber.

---

Dikembangkan sebagai proyek Ujian Akhir Semester
Pengolahan Citra Digital, Program Studi Teknologi
Informasi, Fakultas Teknik, Universitas Lambung Mangkurat.

© 2026 Rabiah Riska Amaliah
