# Road Damage Inspection (Smart City Monitor)

Aplikasi web berbasis visi komputer untuk mendeteksi, mengukur tingkat keparahan, dan memetakan kerusakan permukaan jalan secara interaktif. Dirancang untuk mendukung inspeksi lapangan maupun pemantauan infrastruktur jalan kota secara terstruktur dari desktop hingga perangkat mobile.

---

## Fitur Utama

### 1. Deteksi 3 Kelas & Pemisahan Infrastruktur
Model [models/best.pt](models/best.pt) mengenali tiga kelas objek jalan dengan pemisahan fungsi yang jelas:
- **`0: Pothole` (Lubang Jalan):** ditandai **Merah**, dihitung sebagai kerusakan jalan dengan bobot keparahan **`3`**.
- **`1: Crack` (Retakan Jalan):** ditandai **Oranye**, dihitung sebagai kerusakan jalan dengan bobot keparahan **`1`**.
- **`2: Manhole` (Tutup Gorong-Gorong):** ditandai **Biru**, dipisahkan sebagai **infrastruktur non-kerusakan** (bobot **`0`**) sehingga tidak menggelembungkan jumlah maupun skor kerusakan jalan.

### 2. Penanda Bentuk Organik (Tanpa Training Ulang) & Kotak (BBox)
Lubang dan retakan jalan jarang berbentuk persegi sempurna. Aplikasi menyediakan pilihan **Mode Penanda** di sidebar:
- **Bentuk Organik (Default):**
  - Pada **Foto** (*Upload Foto* dan *Foto Instan Kamera*), kotak deteksi dari YOLOv11n dikirim otomatis dalam satu batch sebagai *box prompt* ke **MobileSAM** (`models/mobile_sam.pt`) untuk memotong masker poligon organik sesuai bentuk lubang/retakan serta menghitung luas piksel aktualnya.
  - Pada **Video & Live Webcam**, sistem memakai ekstraksi **kontur adaptif OpenCV per kelas** (filter *black-hat* untuk garis retakan, *Otsu + adaptive threshold* untuk cekungan lubang, dan kontur/elips untuk manhole) agar tetap ringan dan lancar.
  - Jika suatu saat `models/best.pt` diganti dengan model segmentasi (`yolo11n-seg`), aplikasi otomatis memakai mask bawaan (`result.masks`) dari model tersebut.
- **Kotak (BBox):** mode bounding box standar bila pengguna ingin membandingkan anotasi kotak dengan kontur organik.

### 3. Inspeksi File (Foto & Video dengan Pelacakan Objek)
- Mendukung unggahan gambar (`.jpg`, `.jpeg`, `.png`) dan video (`.mp4`, `.avi`, `.mov`) hingga `200 MB`.
- Menampilkan perbandingan berdampingan **Sebelum Deteksi** dan **Sesudah Deteksi** beserta tabel detail objek (kelas, kategori, bobot, *confidence*, rasio luas piksel, dan metode bentuk).
- **Ekstraksi EXIF GPS Otomatis:** membaca koordinat lintang dan bujur langsung dari metadata EXIF foto lapangan jika tersedia.
- **Video Tracking (ByteTrack):** pemrosesan frame-by-frame dengan *progress bar* dan `model.track(persist=True, tracker="bytetrack.yaml")` agar lubang/retakan yang sama di beberapa frame berurutan hanya dihitung **satu kali**, lalu menghasilkan video teranotasi format WebM (`VP80`) yang langsung dapat diputar di browser dan diunduh.

### 4. Kamera Live Real-Time di Mobile & Desktop (Depan / Belakang, Tanpa Mirror)
- **Kamera Browser (Live & Mobile):** berjalan langsung di browser HP maupun laptop melalui HTTPS menggunakan `st.components.v2` (`navigator.mediaDevices.getUserMedia`) + `<canvas>` overlay terkoordinat dengan `@st.fragment`. Tombol **Mulai Live** menampilkan deteksi kerusakan real-time (bentuk organik atau kotak) langsung di atas aliran kamera beserta penghitung kerusakan dan FPS, tombol **Tukar** mengganti **Kamera Belakang / Depan** tanpa efek mirror, dan tombol **Ambil Foto** menangkap gambar resolusi penuh dengan segmentasi MobileSAM.
- **OpenCV (Lokal PC):** opsi tambahan khusus saat dijalankan lokal di PC dengan webcam OpenCV.

### 5. Kalkulasi Severity Score & Rekomendasi Tindak Lanjut
Skor keparahan ruas jalan (`0 - 100`) dihitung dari gabungan bobot kelas kerusakan (`Pothole = 3`, `Crack = 1`, `Manhole = 0`) dan rasio luas kerusakan terhadap luas frame, kemudian diklasifikasikan otomatis:
- **Baik (`0`):** tidak ada kerusakan permukaan terdeteksi.
- **Ringan (`1 - 30`):** jadwal penambalan ringan atau *sealing* retakan rutin.
- **Sedang (`31 - 65`):** prioritas pemeliharaan menengah sebelum kerusakan meluas.
- **Parah (`66 - 100`):** perlu penanganan segera demi keselamatan lalu lintas.

### 6. Peta Interaktif Folium, GPS Perangkat & Ekspor CSV
- **GPS Perangkat:** tombol **Gunakan GPS perangkat** (komponen native `navigator.geolocation`) dan kontrol `LocateControl` di peta otomatis memusatkan peta ke lokasi pengguna saat ini sekaligus mengisi koordinat Latitude/Longitude formulir simpan.
- **Pemetaan Status:** setiap titik inspeksi yang disimpan ke `st.session_state` tampil di peta OpenStreetMap dengan pin berwarna sesuai keparahan (**Merah** = Parah, **Oranye** = Sedang, **Hijau** = Ringan/Baik) lengkap dengan popup ringkasan.
- **Klik Koordinat Manual:** pengguna dapat mengklik titik mana saja di peta untuk menyalin koordinatnya.
- **Ekspor Laporan CSV:** tombol **Unduh laporan CSV** menghasilkan file UTF-8 BOM (`utf-8-sig`) yang rapi dibuka langsung di Microsoft Excel.

### 7. Kontrol Sidebar & Tema Terang / Gelap
- Pengaturan **Confidence Threshold** (default `0.35`), filter multi-kelas (`Pothole`, `Crack`, `Manhole`), pemilih mode penanda (`Bentuk Organik` / `Kotak`), serta switcher tema **Terang** dan **Gelap** dengan kontras warna lolos standar **WCAG AA** dan tombol berukuran besar (`44px - 46px`) yang nyaman di desktop maupun mobile.

---

## Teknologi yang Digunakan

| Teknologi | Peran dalam Aplikasi |
| :--- | :--- |
| **Python 3.11** | Bahasa pemrograman utama untuk inferensi visi komputer, logika keparahan, dan antarmuka web. |
| **Streamlit (`>= 1.57`)** | Framework aplikasi web interaktif, manajemen `st.session_state`, caching model (`@st.cache_resource`), dan tata letak responsif. |
| **Streamlit Components v2 (`st.components.v2`)** | Komponen frontend native berbasis Shadow DOM untuk tombol **GPS Perangkat** (`navigator.geolocation`) dan **Kamera Browser Depan/Belakang tanpa mirror** (`getUserMedia` + `<canvas>`). |
| **Ultralytics YOLOv11n** | Model deteksi objek utama (`models/best.pt`) untuk 3 kelas jalan (`pothole`, `crack`, `manhole`) serta pelacakan multi-objek video via **ByteTrack** (`lap`). |
| **MobileSAM (`ultralytics.SAM`)** | Model segmentasi ringan (`models/mobile_sam.pt`) yang menerima *box prompt* dari YOLOv11n untuk menghasilkan masker poligon organik pada foto tanpa training ulang. |
| **PyTorch (`torch`, `torchvision`)** | Mesin eksekusi tensor dan inferensi neural network di balik YOLOv11n dan MobileSAM (mendukung CPU cloud maupun GPU lokal). |
| **OpenCV (`opencv-python-headless`)** | Pemrosesan gambar/video, ekstraksi kontur adaptif per kelas (CLAHE, *black-hat*, Otsu), penggambaran poligon semi-transparan, encoding video WebM (`VP80`), dan tangkapan webcam lokal. |
| **Folium & `streamlit-folium`** | Visualisasi peta geospasial interaktif berbasis **OpenStreetMap**, pin warna keparahan, popup ringkasan HTML, klik koordinat peta, dan plugin `LocateControl`. |
| **Pillow (PIL)** | Pembacaan metadata EXIF GPS (konversi DMS ke koordinat desimal) dari foto unggahan. |
| **Pandas & NumPy** | Pengolahan struktur tabel riwayat inspeksi, operasi array piksel/masker, dan ekspor laporan CSV (`utf-8-sig`). |
| **FigCraft** | Perancangan sistem desain, token warna Terang/Gelap, skala tombol, dan wireframe layar ([design/road-damage-inspection.figcraft](design/road-damage-inspection.figcraft)). |

---

## Struktur Proyek

```text
.
├── app.py                              # Entry point utama Streamlit (3 menu & kontrol sidebar)
├── requirements.txt                    # Dependensi Python (Streamlit Cloud & lokal)
├── packages.txt                        # Dependensi apt Linux (libgl1, ffmpeg, dll.) untuk Streamlit Cloud
├── .streamlit/
│   └── config.toml                     # Tema dasar light, font Plus Jakarta Sans & IBM Plex Mono, batas upload 200 MB
├── assets/
│   └── style.css                       # Custom stylesheet dari sistem desain FigCraft (responsif & aksesibel)
├── design/
│   ├── road-damage-inspection.figcraft # File desain native FigCraft
│   └── previews/                       # Ekspor pratinjau PNG halaman desain
├── models/
│   ├── best.pt                         # Model YOLOv11n hasil training (3 kelas: pothole, crack, manhole)
│   └── mobile_sam.pt                   # Model MobileSAM untuk segmentasi bentuk organik pada foto
└── utils/
    ├── __init__.py
    ├── camera_helper.py                # Komponen CCv2 kamera browser Depan/Belakang tanpa mirror
    ├── detector.py                     # Loader model, inferensi foto/video/live, MobileSAM, kontur OpenCV, EXIF GPS
    ├── map_helper.py                   # Komponen CCv2 GPS perangkat, peta Folium, dan ekspor CSV
    └── severity.py                     # Perhitungan KPI terpisah (Manhole = bobot 0) dan skor keparahan 0-100
```

---

## Menjalankan Secara Lokal

```bash
git clone https://github.com/tegarsatria632-svg/pendeksi-jalan-rusak.git
cd pendeksi-jalan-rusak
pip install -r requirements.txt
streamlit run app.py
```

## Hosting di Streamlit Community Cloud

Repositori ini siap langsung di-deploy melalui [share.streamlit.io](https://share.streamlit.io):
1. Pilih **Create app** > **Deploy a public app from GitHub**.
2. Gunakan konfigurasi:
   - **Repository:** `tegarsatria632-svg/pendeksi-jalan-rusak`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Advanced settings > Python version:** `3.11`
3. Klik **Deploy**.

Saat dibuka lewat web hosting atau HP, menu **Kamera** langsung menjalankan **Kamera Browser (Live & Mobile)** sehingga deteksi live real-time, tukar kamera depan/belakang (tanpa mirror), dan GPS perangkat berjalan langsung melalui HTTPS.
