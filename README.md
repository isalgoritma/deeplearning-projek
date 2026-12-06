# Klasifikasi Sampah RealWaste

Aplikasi Streamlit untuk klasifikasi sampah RealWaste menggunakan MobileNetV2
dan ResNet50, menampilkan Grad-CAM, serta membandingkan hasil evaluasi.

## Menjalankan aplikasi

Gunakan Python 3.13 dan lingkungan virtual:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Jika berkas model belum tersedia, aplikasi tetap dapat dibuka dalam mode
tampilan. Prediksi hanya dijalankan untuk berkas model yang ada.

## Struktur data

- `models/MobileNetV2.keras` dan `models/ResNet50.keras`: model terlatih.
- `class_names.json` dan `config.json`: urutan kelas, ukuran citra, layer
  Grad-CAM, dan kelompok kelas.
- `contoh/`: foto contoh dengan nama berkas berbahasa Inggris, seperti
  `Food_Organics.jpg`.
- `assets/`: tabel evaluasi, laporan per kelas, kurva, confusion matrix, dan
  gambar ringkasan Grad-CAM.

## Optimasi aset dan tes

Perkecil PNG di `assets/` yang lebarnya melebihi 1800 piksel:

```powershell
python scripts/optimize_assets.py
```

Jalankan tes UI dan tes inferensi kedua model pada seluruh foto contoh:

```powershell
python -m unittest discover -s tests -v
```
