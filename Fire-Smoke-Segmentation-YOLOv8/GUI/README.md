# Fire & Smoke Intelligence — GUI UAS (modern)

Dashboard Streamlit untuk inferensi YOLOv8n-Seg menggunakan **`best.pt` terbaik dari epoch 6** pada dataset 6.600 train / 40 validation / 20 test. Ini adalah tampilan visualisasi dan ekstraksi fitur, **bukan evaluasi ulang pada test set**.

## Menjalankan di Windows / VS Code

1. Ekstrak ZIP, buka folder `GUI_FireSmoke_Modern` di VS Code.
2. Dari Google Drive, unduh file: `UAS_PCD_FireSmoke/training/yolov8n_seg_6600/weights/best.pt`.
3. Letakkan file tersebut di **`models/best.pt`**. File bobot tidak disertakan dalam ZIP.
4. Buka terminal pada direktori ini, lalu jalankan:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

5. Buka halaman lokal yang ditampilkan terminal (umumnya http://localhost:8501). Upload foto JPG/PNG untuk memulai.

## Fitur

- Input citra, confidence threshold, NMS IoU, ukuran inferensi.
- Tiga panel: overlay mask, bounding box & centroid, citra asli.
- Jumlah instance Fire/Smoke dan persentase area mask kelas (union).
- Per-instance confidence, luas mask (piksel), area %, centroid dan bounding box.
- Ekspor overlay dan bounding-box PNG serta tabel detail dan ringkasan CSV.

**Catatan akademik:** Luas dalam piksel bukan luas fisik. Area gabungan menghitung union per kelas; fire/smoke dapat overlap antar kelas. Tidak ada IoU/Dice/mAP di aplikasi karena tidak ada ground truth gambar upload. Ini bukan perangkat peringatan kebakaran.

## Troubleshooting

- `Model tidak ditemukan`: pastikan `best.pt` ada di `models/` dan bukan `best.pt.pt`.
- Model gagal dibuka: pastikan file yang dipakai benar hasil training YOLOv8n-Seg epoch 6.
- Prediksi kosong: uji dengan gambar validation yang memang mempunyai Fire/Smoke, lalu sesuaikan confidence; jangan menafsirkan prediksi kosong sebagai ketiadaan bahaya.
- CPU bisa digunakan, tetapi inferensi mungkin lebih lambat.
