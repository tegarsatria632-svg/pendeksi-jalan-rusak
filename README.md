# Road Damage Inspection (Smart City Monitor)

Aplikasi web inspeksi kerusakan jalan berbasis **Python**, **Streamlit**, **Ultralytics YOLOv11n**, **MobileSAM**, **OpenCV**, dan **Folium**.

## Kelas Deteksi (`models/best.pt`)
- `0: Pothole` (lubang jalan, bobot keparahan `3`)
- `1: Crack` (retakan jalan, bobot keparahan `1`)
- `2: Manhole` (tutup gorong-gorong, infrastruktur non-kerusakan, bobot `0`)

## Fitur Utama
- **Inspeksi File (Foto & Video):** perbandingan sebelum dan sesudah deteksi, ekstraksi GPS EXIF otomatis dari foto, penanda **Bentuk Organik** (MobileSAM untuk foto, kontur adaptif OpenCV untuk video, atau mask native bila memakai `yolo11-seg`) maupun **Kotak (BBox)**, serta pelacakan `model.track()` (ByteTrack) pada video agar objek tidak terhitung ganda.
- **Kamera Langsung:** mode **Live Webcam (OpenCV)** untuk lokal di PC dan **Foto Instan (Browser)** untuk hosting web/HP, dilengkapi tombol **Tukar Kamera Depan / Belakang** tanpa efek mirror.
- **Skor Keparahan & KPI:** memisahkan total kerusakan (`Pothole + Crack`) dari infrastruktur (`Manhole`), lalu menghitung skor keparahan `0-100` berbasis bobot kelas dan rasio luas kerusakan (`Baik`, `Ringan`, `Sedang`, `Parah`).
- **Peta Interaktif & Ekspor CSV:** peta Folium OpenStreetMap dengan dukungan **GPS perangkat** (`navigator.geolocation` + `LocateControl`), pin berwarna sesuai status keparahan, riwayat sesi, dan tombol **Unduh laporan CSV**.

## Struktur Proyek
```text
.
├── app.py
├── requirements.txt
├── packages.txt
├── .streamlit/config.toml
├── assets/style.css
├── design/road-damage-inspection.figcraft
├── models/
│   ├── best.pt
│   └── mobile_sam.pt
└── utils/
    ├── camera_helper.py
    ├── detector.py
    ├── map_helper.py
    └── severity.py
```

## Menjalankan Secara Lokal (Windows / Linux / macOS)
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Hosting di Streamlit Community Cloud
Repositori ini sudah dikonfigurasi untuk langsung di-deploy di [share.streamlit.io](https://share.streamlit.io):
1. Pilih **Create app** > **Deploy a public app from GitHub**.
2. Isi konfigurasi berikut:
   - **Repository:** `tegarsatria632-svg/pendeksi-jalan-rusak`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Advanced settings > Python version:** `3.11`
3. Klik **Deploy**.

**Catatan hosting web:** saat aplikasi dibuka melalui HTTPS di Streamlit Community Cloud (termasuk dari HP), gunakan tab **Foto Instan (Browser)** pada menu *Kamera Langsung* agar kamera depan/belakang dan GPS perangkat diakses langsung dari browser pengguna.
