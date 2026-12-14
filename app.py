from __future__ import annotations

import html
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from utils.camera_helper import render_browser_camera
from utils.detector import (
    DEFAULT_MODEL_PATH,
    DEFAULT_SAM_PATH,
    decode_uploaded_image,
    detect_image,
    detect_live_frame,
    extract_gps_from_image,
    load_yolo_model,
    process_video,
)
from utils.map_helper import (
    DEFAULT_CENTER,
    build_inspection_map,
    records_to_csv_bytes,
    records_to_dataframe,
    render_device_gps_button,
)
from utils.severity import CLASS_WEIGHTS

st.set_page_config(
    page_title="Road Damage Inspection | Smart City Monitor",
    page_icon=":material/add_road:",
    layout="wide",
    initial_sidebar_state="auto",
)

CSS_PATH = Path(__file__).resolve().parent / "assets" / "style.css"

DARK_THEME_OVERRIDES = """
:root {
    --rd-canvas: #111417;
    --rd-surface: #1A1F24;
    --rd-sidebar: #15191D;
    --rd-subtle: #20262D;
    --rd-text: #F1F4F2;
    --rd-muted: #A7B2BA;
    --rd-border: #2E3740;
    --rd-border-strong: #586A7A;
    --rd-accent: #0F6B6E;
    --rd-accent-hover: #0B5558;
    --rd-accent-text: #5EEAD4;
    --rd-accent-tint: #163A3D;
    --rd-focus: #5EEAD4;

    --rd-btn-sec-bg: #24303B;
    --rd-btn-sec-fg: #F1F4F2;
    --rd-btn-sec-hover: #163A3D;
    --rd-btn-dis-bg: #1E262E;
    --rd-btn-dis-fg: #A7B2BA;

    --rd-pothole-fg: #FCA5A5;
    --rd-pothole-bg: #3B1517;
    --rd-pothole-dot: #F87171;

    --rd-crack-fg: #FDBA74;
    --rd-crack-bg: #3B200B;
    --rd-crack-dot: #FB923C;

    --rd-manhole-fg: #93C5FD;
    --rd-manhole-bg: #172554;
    --rd-manhole-dot: #60A5FA;

    --rd-good-fg: #86EFAC;
    --rd-good-bg: #112E1D;
    --rd-good-dot: #4ADE80;
}

[data-testid="stApp"] p,
[data-testid="stApp"] label,
[data-testid="stApp"] h1,
[data-testid="stApp"] h2,
[data-testid="stApp"] h3,
[data-testid="stApp"] h4,
[data-testid="stApp"] [data-testid="stMarkdownContainer"] {
    color: var(--rd-text);
}

[data-testid="stHeader"] button,
[data-testid="stHeader"] svg {
    color: var(--rd-text);
    fill: var(--rd-text);
}
"""


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "nav_mode": "Inspeksi File",
        "inspection_history": [],
        "device_gps": None,
        "last_gps_ts": 0,
        "selected_map_coord": None,
        "camera_running": False,
        "opencv_facing": "Belakang",
        "front_cam_index": 0,
        "back_cam_index": 1,
        "last_live_summary": None,
        "last_live_frame_rgb": None,
        "last_browser_cam_ts": 0,
        "last_browser_cam_bytes": None,
        "last_browser_cam_facing": "Kamera Belakang",
        "video_cache_key": None,
        "video_cache_result": None,
        "shape_mode": "Bentuk Organik",
        "theme_mode": "Terang",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_styles(theme_mode: str) -> None:
    css_text = CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""
    extra = DARK_THEME_OVERRIDES if theme_mode == "Gelap" else ""
    st.html(f"<style>{css_text}\n{extra}</style>")


def handle_gps_trigger(payload: dict[str, Any] | None, sync_keys: tuple[str, str] | None = None) -> None:
    """Store device GPS payload once per click timestamp and optionally sync form fields."""
    if not payload or payload.get("error"):
        return
    ts = int(payload.get("ts", 0))
    if ts <= int(st.session_state.get("last_gps_ts", 0)):
        return
    lat = round(float(payload["lat"]), 6)
    lon = round(float(payload["lon"]), 6)
    acc = int(payload.get("accuracy", 0))
    st.session_state["last_gps_ts"] = ts
    st.session_state["device_gps"] = (lat, lon, acc)
    st.session_state["selected_map_coord"] = None
    if sync_keys is not None:
        st.session_state[sync_keys[0]] = lat
        st.session_state[sync_keys[1]] = lon
    st.toast(f"Lokasi GPS perangkat diperbarui ({lat:.5f}, {lon:.5f})", icon=":material/my_location:")


def add_inspection_record(
    lokasi: str,
    sumber: str,
    latitude: float,
    longitude: float,
    summary: dict[str, Any],
) -> None:
    st.session_state["inspection_history"].append(
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "lokasi": lokasi.strip() or "Ruas inspeksi",
            "sumber": sumber,
            "latitude": round(float(latitude), 6),
            "longitude": round(float(longitude), 6),
            "total_damage": int(summary["total_damage"]),
            "pothole_count": int(summary["pothole_count"]),
            "crack_count": int(summary["crack_count"]),
            "manhole_count": int(summary["manhole_count"]),
            "damage_area_pct": float(summary["damage_area_pct"]),
            "severity_score": float(summary["severity_score"]),
            "status": str(summary["status"]),
        }
    )


def render_inline_class_legend() -> None:
    st.html(
        """
        <div class="rd-inline-legend" aria-label="Legenda warna kelas">
            <span class="rd-legend-item"><span class="rd-dot" style="background: var(--rd-pothole-dot);"></span>Pothole (lubang, bobot 3)</span>
            <span class="rd-legend-item"><span class="rd-dot" style="background: var(--rd-crack-dot);"></span>Crack (retakan, bobot 1)</span>
            <span class="rd-legend-item"><span class="rd-dot" style="background: var(--rd-manhole-dot);"></span>Manhole (infrastruktur, bukan kerusakan)</span>
        </div>
        """
    )


def render_result_strip(summary: dict[str, Any]) -> None:
    variant = summary["variant"]
    score = float(summary["severity_score"])
    st.html(
        f"""
        <section class="rd-strip rd-sev-{variant}" aria-label="Ringkasan hasil deteksi">
            <div class="rd-strip-grid">
                <div class="rd-strip-cell">
                    <div class="rd-strip-label">Tingkat keparahan</div>
                    <div class="rd-strip-value-row">
                        <span class="rd-strip-value">{score:.1f}</span>
                        <span class="rd-strip-unit">/ 100</span>
                        <span class="rd-tag rd-tag-{variant}">{html.escape(summary['status'])}</span>
                    </div>
                </div>
                <div class="rd-strip-cell">
                    <div class="rd-strip-label">Total kerusakan</div>
                    <div class="rd-strip-value">{summary['total_damage']}</div>
                    <div class="rd-strip-sub">Luas {summary['damage_area_pct']:.2f}% frame</div>
                </div>
                <div class="rd-strip-cell">
                    <div class="rd-strip-label"><span class="rd-dot" style="background: var(--rd-pothole-dot);"></span>Pothole</div>
                    <div class="rd-strip-value rd-val-pothole">{summary['pothole_count']}</div>
                    <div class="rd-strip-sub">Bobot 3</div>
                </div>
                <div class="rd-strip-cell">
                    <div class="rd-strip-label"><span class="rd-dot" style="background: var(--rd-crack-dot);"></span>Crack</div>
                    <div class="rd-strip-value rd-val-crack">{summary['crack_count']}</div>
                    <div class="rd-strip-sub">Bobot 1</div>
                </div>
                <div class="rd-strip-cell">
                    <div class="rd-strip-label"><span class="rd-dot" style="background: var(--rd-manhole-dot);"></span>Manhole</div>
                    <div class="rd-strip-value rd-val-manhole">{summary['manhole_count']}</div>
                    <div class="rd-strip-sub">Non-kerusakan</div>
                </div>
            </div>
            <div class="rd-strip-foot">{html.escape(summary['recommendation'])}</div>
        </section>
        """
    )


def render_detection_table(detections: list[dict[str, Any]], is_video: bool = False) -> None:
    if not detections:
        st.caption("Tidak ada objek terdeteksi pada pengaturan confidence dan filter kelas saat ini.")
        return

    rows = []
    for idx, det in enumerate(detections, start=1):
        row: dict[str, Any] = {
            "No": idx,
            "Kelas": det["class_name"],
            "Kategori": "Infrastruktur" if det["class_name"] == "Manhole" else "Kerusakan",
            "Bobot": int(CLASS_WEIGHTS.get(det["class_name"], 0)),
            "Confidence": round(float(det["confidence"]), 3),
            "Luas (%)": round(float(det["area_ratio"]) * 100.0, 2),
            "Bentuk": det.get("shape_source", "BBox"),
        }
        if is_video:
            row["Track ID"] = det["track_id"] if det.get("track_id") is not None else "-"
            row["Frame Awal"] = det.get("first_frame", "-")
            row["Total Frame"] = det.get("frames_seen", 1)
        rows.append(row)

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_save_section(
    section_id: str,
    summary: dict[str, Any],
    source_label: str,
    theme_mode: str,
    default_location: str = "",
    detected_gps: tuple[float, float] | None = None,
) -> None:
    lat_key = f"lat_{section_id}"
    lon_key = f"lon_{section_id}"

    st.html('<hr class="rd-section-rule" />')
    head_l, head_r = st.columns([1.4, 1.6], vertical_alignment="center")
    with head_l:
        st.html('<h2 class="rd-section-title">Simpan titik ke peta</h2>')
    with head_r:
        gps_payload = render_device_gps_button(
            key=f"gps_btn_{section_id}",
            theme_mode=theme_mode,
            label="Gunakan GPS perangkat",
        )
        handle_gps_trigger(gps_payload, sync_keys=(lat_key, lon_key))

    device_gps = st.session_state.get("device_gps")
    selected_map = st.session_state.get("selected_map_coord")

    if detected_gps is not None and device_gps is None:
        init_lat, init_lon = detected_gps
        source_note = f"Koordinat diambil otomatis dari EXIF GPS foto ({init_lat:.6f}, {init_lon:.6f})."
    elif device_gps is not None:
        init_lat, init_lon = device_gps[0], device_gps[1]
        acc_note = f" (akurasi ~{device_gps[2]} m)" if device_gps[2] > 0 else ""
        source_note = f"Menggunakan GPS perangkat ({init_lat:.6f}, {init_lon:.6f}){acc_note}."
    elif selected_map is not None:
        init_lat, init_lon = selected_map
        source_note = f"Menggunakan titik yang diklik di peta ({init_lat:.6f}, {init_lon:.6f})."
    else:
        init_lat, init_lon = DEFAULT_CENTER
        source_note = "Klik 'Gunakan GPS perangkat' di atas, klik titik di Peta & Laporan, atau isi koordinat manual."

    if lat_key not in st.session_state:
        st.session_state[lat_key] = float(init_lat)
    if lon_key not in st.session_state:
        st.session_state[lon_key] = float(init_lon)

    st.caption(source_note)

    with st.form(key=f"form_{section_id}", border=False):
        c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1.1], vertical_alignment="bottom")
        with c1:
            lokasi = st.text_input(
                "Nama ruas atau lokasi",
                value=default_location,
                placeholder="Contoh: Jl. Ahmad Yani Km 3",
            )
        with c2:
            latitude = st.number_input("Latitude", min_value=-90.0, max_value=90.0, format="%.6f", key=lat_key)
        with c3:
            longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, format="%.6f", key=lon_key)
        with c4:
            submitted = st.form_submit_button("Simpan ke peta", type="primary", width="stretch")

    if submitted:
        add_inspection_record(
            lokasi=lokasi or default_location or "Ruas inspeksi",
            sumber=source_label,
            latitude=latitude,
            longitude=longitude,
            summary=summary,
        )
        st.success(
            f"Titik '{lokasi or default_location or 'Ruas inspeksi'}' tersimpan ke Peta & Laporan "
            f"({summary['status']}, skor {summary['severity_score']}/100).",
            icon=":material/check_circle:",
        )


def render_upload_mode(
    model: Any,
    conf_threshold: float,
    allowed_classes: list[str],
    shape_mode: str,
    theme_mode: str,
) -> None:
    st.html(
        """
        <header class="rd-header">
            <h1 class="rd-title">Inspeksi file jalan</h1>
            <p class="rd-subtitle">Unggah foto atau video permukaan jalan untuk mendeteksi bentuk kerusakan dan menghitung tingkat keparahan ruas.</p>
        </header>
        """
    )

    uploaded = st.file_uploader(
        "Pilih foto (.jpg, .jpeg, .png) atau video (.mp4, .avi, .mov)",
        type=["jpg", "jpeg", "png", "mp4", "avi", "mov"],
        key="inspection_uploader",
    )
    render_inline_class_legend()

    if uploaded is None:
        st.caption(
            "Foto dengan mode Bentuk Organik memakai MobileSAM untuk memotong kontur asli kerusakan dan menghitung luas piksel presisi. "
            "Video memakai pelacakan ByteTrack + kontur OpenCV agar cepat dan tidak menghitung objek ganda."
        )
        return

    if not allowed_classes:
        st.warning("Aktifkan minimal satu kelas deteksi di sidebar untuk menampilkan hasil.", icon=":material/warning:")

    suffix = Path(uploaded.name).suffix.lower()
    raw_bytes = uploaded.getvalue()

    if suffix in (".jpg", ".jpeg", ".png"):
        try:
            image_bgr = decode_uploaded_image(raw_bytes)
        except Exception as exc:
            st.error(f"Gagal membaca gambar '{uploaded.name}': {exc}", icon=":material/error:")
            return

        spinner_msg = (
            "Mendeteksi kerusakan (YOLOv11n + MobileSAM bentuk organik)..."
            if shape_mode == "Bentuk Organik"
            else "Mendeteksi kerusakan (YOLOv11n)..."
        )
        with st.spinner(spinner_msg):
            annotated_bgr, detections, summary = detect_image(
                model,
                image_bgr,
                conf_threshold=conf_threshold,
                allowed_classes=allowed_classes,
                shape_mode=shape_mode,
                use_sam=True,
            )
            detected_gps = extract_gps_from_image(raw_bytes)

        render_result_strip(summary)

        col_before, col_after = st.columns(2, gap="medium")
        with col_before:
            st.markdown("**Sebelum deteksi**")
            st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), width="stretch")
            h, w = image_bgr.shape[:2]
            gps_info = f"EXIF GPS: {detected_gps[0]:.5f}, {detected_gps[1]:.5f}" if detected_gps else "Tanpa EXIF GPS"
            st.caption(f"{uploaded.name} | {w} x {h} px | {gps_info}")

        with col_after:
            st.markdown(f"**Sesudah deteksi ({shape_mode})**")
            st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), width="stretch")
            sources = sorted({d.get("shape_source", "BBox") for d in detections}) if detections else [shape_mode]
            st.caption(
                f"Confidence >= {conf_threshold:.2f} | Objek: {len(detections)} | Penanda: {', '.join(sources)}"
            )

        with st.expander(f"Detail objek terdeteksi ({len(detections)})", expanded=False):
            render_detection_table(detections, is_video=False)

        render_save_section(
            section_id=f"img_{uploaded.name}_{uploaded.size}",
            summary=summary,
            source_label="Upload Foto",
            theme_mode=theme_mode,
            default_location=Path(uploaded.name).stem.replace("_", " "),
            detected_gps=detected_gps,
        )
        return

    # Video upload flow: runs ByteTrack + OpenCV organic contour or BBox automatically
    cache_key = (uploaded.name, uploaded.size, round(conf_threshold, 2), tuple(sorted(allowed_classes)), shape_mode)
    cached_result = (
        st.session_state["video_cache_result"]
        if st.session_state.get("video_cache_key") == cache_key
        else None
    )

    if cached_result is None:
        progress_bar = st.progress(0, text="Memulai analisis dan pelacakan objek video...")

        def on_progress(current_frame: int, total_frames: int) -> None:
            ratio = min(current_frame / max(total_frames, 1), 1.0)
            progress_bar.progress(ratio, text=f"Memproses frame {current_frame} / {total_frames} ({ratio * 100:.0f}%)")

        try:
            cached_result = process_video(
                model=model,
                video_bytes=raw_bytes,
                suffix=suffix,
                conf_threshold=conf_threshold,
                allowed_classes=allowed_classes,
                shape_mode=shape_mode,
                progress_callback=on_progress,
            )
            st.session_state["video_cache_key"] = cache_key
            st.session_state["video_cache_result"] = cached_result
            progress_bar.empty()
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Gagal memproses video: {exc}", icon=":material/error:")
            return

    summary = cached_result["summary"]
    render_result_strip(summary)

    col_orig, col_ann = st.columns(2, gap="medium")
    with col_orig:
        st.markdown("**Video asli**")
        st.video(raw_bytes)
        st.caption(f"{uploaded.name} | {cached_result['duration_sec']} detik ({cached_result['fps']} FPS)")

    with col_ann:
        st.markdown(f"**Video hasil deteksi ({shape_mode})**")
        st.video(cached_result["video_bytes"], format=cached_result["video_mime"])
        ext_out = ".webm" if "webm" in cached_result["video_mime"] else ".mp4"
        st.download_button(
            "Unduh video hasil deteksi",
            data=cached_result["video_bytes"],
            file_name=f"deteksi_{Path(uploaded.name).stem}{ext_out}",
            mime=cached_result["video_mime"],
            icon=":material/download:",
        )

    with st.expander(f"Objek unik terlacak ({len(cached_result['unique_detections'])})", expanded=False):
        render_detection_table(cached_result["unique_detections"], is_video=True)

    render_save_section(
        section_id=f"vid_{uploaded.name}_{uploaded.size}",
        summary=summary,
        source_label="Upload Video (Tracked)",
        theme_mode=theme_mode,
        default_location=Path(uploaded.name).stem.replace("_", " "),
        detected_gps=None,
    )


def _open_opencv_camera(index: int) -> cv2.VideoCapture:
    cap = (
        cv2.VideoCapture(int(index), cv2.CAP_DSHOW)
        if sys.platform.startswith("win")
        else cv2.VideoCapture(int(index))
    )
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(int(index))
    return cap


def render_live_mode(
    model: Any,
    conf_threshold: float,
    allowed_classes: list[str],
    shape_mode: str,
    theme_mode: str,
) -> None:
    st.html(
        """
        <header class="rd-header">
            <h1 class="rd-title">Kamera langsung</h1>
            <p class="rd-subtitle">Pantau jalan secara real-time atau ambil foto instan dengan opsi tukar Kamera Depan dan Belakang tanpa efek mirror.</p>
        </header>
        """
    )

    # On Linux cloud containers without /dev/video0, default to Browser Camera so visitors can capture immediately.
    has_local_cam = sys.platform.startswith("win") or Path("/dev/video0").exists()
    default_cam_mode = "Live Webcam (OpenCV)" if has_local_cam else "Foto Instan (Browser)"

    live_source = st.segmented_control(
        "Sumber kamera",
        options=["Live Webcam (OpenCV)", "Foto Instan (Browser)"],
        default=default_cam_mode,
        label_visibility="collapsed",
        key="live_camera_mode",
    )
    render_inline_class_legend()

    if live_source == "Foto Instan (Browser)":
        st.session_state["camera_running"] = False
        captured = render_browser_camera(key="browser_cam_capture", theme_mode=theme_mode)
        if captured is not None:
            jpg_bytes, facing_lbl, cap_ts = captured
            if cap_ts > int(st.session_state.get("last_browser_cam_ts", 0)):
                st.session_state["last_browser_cam_ts"] = cap_ts
                st.session_state["last_browser_cam_bytes"] = jpg_bytes
                st.session_state["last_browser_cam_facing"] = facing_lbl

        saved_bytes = st.session_state.get("last_browser_cam_bytes")
        if saved_bytes is None:
            st.caption(
                "Klik Buka Kamera Browser, gunakan tombol Tukar Kamera untuk memilih Depan/Belakang (tanpa mirror), "
                "lalu klik Ambil Foto & Deteksi."
            )
            return

        image_bgr = decode_uploaded_image(saved_bytes)
        with st.spinner("Menjalankan deteksi kerusakan pada foto kamera..."):
            annotated_bgr, detections, summary = detect_image(
                model,
                image_bgr,
                conf_threshold=conf_threshold,
                allowed_classes=allowed_classes,
                shape_mode=shape_mode,
                use_sam=True,
            )

        render_result_strip(summary)

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.markdown(f"**Foto asli ({st.session_state['last_browser_cam_facing']}, tanpa mirror)**")
            st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), width="stretch")
        with c2:
            st.markdown(f"**Hasil deteksi ({shape_mode})**")
            st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), width="stretch")

        with st.expander(f"Detail objek terdeteksi ({len(detections)})", expanded=False):
            render_detection_table(detections, is_video=False)

        render_save_section(
            section_id="instant_cam",
            summary=summary,
            source_label=f"Foto Instan ({st.session_state['last_browser_cam_facing']})",
            theme_mode=theme_mode,
            default_location="Tangkapan kamera instan",
            detected_gps=None,
        )
        return

    # Live Webcam (OpenCV) with explicit Front/Back swap and guaranteed non-mirrored frames
    facing = st.session_state["opencv_facing"]
    next_facing = "Depan" if facing == "Belakang" else "Belakang"

    if not has_local_cam:
        st.info(
            "Mode Live Webcam (OpenCV) hanya berjalan saat aplikasi dijalankan lokal di PC yang memiliki webcam. "
            "Saat diakses melalui hosting web atau HP, gunakan tab Foto Instan (Browser) di atas.",
            icon=":material/info:",
        )

    with st.container(horizontal=True, vertical_alignment="center"):
        if st.button(
            "Start Camera",
            type="primary",
            icon=":material/videocam:",
            disabled=st.session_state["camera_running"] or not has_local_cam,
            key="btn_start_camera",
        ):
            st.session_state["camera_running"] = True
            st.rerun()
        if st.button(
            "Stop Camera",
            icon=":material/videocam_off:",
            disabled=not st.session_state["camera_running"],
            key="btn_stop_camera",
        ):
            st.session_state["camera_running"] = False
            st.rerun()
        if st.button(
            f"Tukar ke Kamera {next_facing}",
            icon=":material/cameraswitch:",
            key="btn_swap_opencv_camera",
        ):
            st.session_state["opencv_facing"] = next_facing
            st.rerun()
        with st.popover(f"Indeks ({facing})", icon=":material/tune:"):
            st.caption("Sesuaikan nomor perangkat OpenCV jika posisi kamera belakang/depan berbeda di laptop atau tablet Anda.")
            st.selectbox(
                "Indeks Kamera Depan",
                options=[0, 1, 2],
                key="front_cam_index",
            )
            st.selectbox(
                "Indeks Kamera Belakang",
                options=[0, 1, 2],
                key="back_cam_index",
            )

    active_index = (
        int(st.session_state["back_cam_index"])
        if st.session_state["opencv_facing"] == "Belakang"
        else int(st.session_state["front_cam_index"])
    )

    feed_col, stats_col = st.columns([1.9, 1.0], gap="large")
    with feed_col:
        feed_meta_slot = st.empty()
        feed_image_slot = st.empty()
    with stats_col:
        live_stats_slot = st.empty()

    def _render_live_stats(
        summary: dict[str, Any] | None,
        fps_val: float,
        active: bool,
        cam_note: str,
    ) -> None:
        dot_color = "var(--rd-pothole-dot)" if active else "var(--rd-border-strong)"
        state_text = f"AKTIF | {cam_note}" if active else f"SIAGA | {cam_note}"
        feed_meta_slot.html(
            f"""
            <div class="rd-live-bar">
                <span><span class="rd-dot rd-dot-round" style="background: {dot_color}; margin-right: 6px;"></span>{html.escape(state_text)}</span>
                <span>FPS: <strong>{fps_val:.1f}</strong></span>
                <span>Mode: <strong>{html.escape(shape_mode)}</strong></span>
            </div>
            """
        )

        if summary is None:
            live_stats_slot.caption(
                "Klik Start Camera untuk memulai deteksi langsung tanpa mirror. "
                "Gunakan tombol Tukar Kamera untuk berganti antara Kamera Depan dan Belakang."
            )
            return

        variant = summary["variant"]
        live_stats_slot.html(
            f"""
            <div style="margin-bottom: 10px;">
                <span class="rd-tag rd-tag-{variant}">{html.escape(summary['status'])} ({summary['severity_score']:.1f}/100)</span>
            </div>
            <div class="rd-live-list">
                <div class="rd-live-row">
                    <span class="rd-live-row-label">Total kerusakan</span>
                    <span class="rd-live-row-val">{summary['total_damage']}</span>
                </div>
                <div class="rd-live-row">
                    <span class="rd-live-row-label"><span class="rd-dot" style="background: var(--rd-pothole-dot);"></span>Pothole</span>
                    <span class="rd-live-row-val rd-val-pothole">{summary['pothole_count']}</span>
                </div>
                <div class="rd-live-row">
                    <span class="rd-live-row-label"><span class="rd-dot" style="background: var(--rd-crack-dot);"></span>Crack</span>
                    <span class="rd-live-row-val rd-val-crack">{summary['crack_count']}</span>
                </div>
                <div class="rd-live-row">
                    <span class="rd-live-row-label"><span class="rd-dot" style="background: var(--rd-manhole-dot);"></span>Manhole (non-kerusakan)</span>
                    <span class="rd-live-row-val rd-val-manhole">{summary['manhole_count']}</span>
                </div>
            </div>
            """
        )

    cam_desc = f"Kamera {st.session_state['opencv_facing']} (#{active_index}, tanpa mirror)"

    if st.session_state["camera_running"]:
        cap = _open_opencv_camera(active_index)
        used_index = active_index

        # Fallback cleanly to camera 0 if a single-camera laptop has no secondary rear webcam on index 1.
        if not cap.isOpened() and active_index != 0:
            cap.release()
            cap = _open_opencv_camera(0)
            if cap.isOpened():
                used_index = 0
                cam_desc = "Kamera utama (#0, tanpa mirror)"
                st.toast(
                    f"Kamera indeks {active_index} tidak terdeteksi; otomatis beralih ke kamera #0.",
                    icon=":material/info:",
                )

        if not cap.isOpened():
            st.session_state["camera_running"] = False
            _render_live_stats(None, 0.0, active=False, cam_note=cam_desc)
            feed_image_slot.error(
                f"Kamera indeks {used_index} tidak ditemukan atau sedang dipakai aplikasi lain. "
                "Gunakan tab Foto Instan (Browser) yang mendukung tukar kamera Depan/Belakang langsung dari browser.",
                icon=":material/error:",
            )
            return

        fps_ema = 0.0
        prev_time = time.perf_counter()
        try:
            while st.session_state.get("camera_running", False):
                ok, frame = cap.read()
                if not ok:
                    st.session_state["camera_running"] = False
                    feed_image_slot.warning("Koneksi kamera terputus. Klik Start Camera untuk mencoba lagi.")
                    break

                # Raw OpenCV frames are kept un-mirrored (no cv2.flip).
                annotated_bgr, _, summary = detect_live_frame(
                    model,
                    frame,
                    conf_threshold=conf_threshold,
                    allowed_classes=allowed_classes,
                    shape_mode=shape_mode,
                )
                now = time.perf_counter()
                inst_fps = 1.0 / max(now - prev_time, 1e-4)
                prev_time = now
                fps_ema = inst_fps if fps_ema == 0.0 else (0.8 * fps_ema + 0.2 * inst_fps)

                rgb_frame = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                st.session_state["last_live_summary"] = summary
                st.session_state["last_live_frame_rgb"] = rgb_frame

                feed_image_slot.image(rgb_frame, width="stretch")
                _render_live_stats(summary, fps_ema, active=True, cam_note=cam_desc)
        finally:
            cap.release()
    else:
        last_summary = st.session_state.get("last_live_summary")
        last_frame = st.session_state.get("last_live_frame_rgb")
        _render_live_stats(last_summary, 0.0, active=False, cam_note=cam_desc)

        if last_frame is not None:
            feed_image_slot.image(last_frame, caption="Snapshot terakhir saat kamera dihentikan (tanpa mirror)", width="stretch")
            if last_summary is not None:
                render_save_section(
                    section_id="live_snapshot",
                    summary=last_summary,
                    source_label=f"Live Camera ({st.session_state['opencv_facing']})",
                    theme_mode=theme_mode,
                    default_location="Snapshot kamera langsung",
                    detected_gps=None,
                )
        else:
            feed_image_slot.caption(
                "Pratinjau webcam OpenCV (tanpa mirror) akan tampil di sini setelah Anda menekan Start Camera. "
                "Jika aplikasi diakses melalui hosting web atau HP, gunakan tab Foto Instan (Browser)."
            )


def render_map_mode(theme_mode: str) -> None:
    records: list[dict[str, Any]] = st.session_state["inspection_history"]

    st.html(
        """
        <header class="rd-header">
            <h1 class="rd-title">Peta &amp; laporan kerusakan</h1>
            <p class="rd-subtitle">Pusatkan peta ke GPS perangkat Anda, klik peta untuk memilih koordinat, lalu unduh laporan CSV.</p>
        </header>
        """
    )

    bar_left, bar_right = st.columns([1.6, 1.4], vertical_alignment="center")
    with bar_left:
        gps_payload = render_device_gps_button(
            key="gps_btn_map_page",
            theme_mode=theme_mode,
            label="Gunakan GPS perangkat",
        )
        handle_gps_trigger(gps_payload)
    with bar_right:
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.download_button(
                "Unduh laporan CSV",
                data=records_to_csv_bytes(records),
                file_name=f"laporan_kerusakan_jalan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                type="primary",
                icon=":material/download:",
                disabled=len(records) == 0,
                key="btn_download_csv",
            )
            if records:
                with st.popover("Hapus", icon=":material/delete:"):
                    st.write("Hapus seluruh riwayat inspeksi sesi ini?")
                    if st.button("Konfirmasi hapus", type="primary", key="btn_confirm_clear_history"):
                        st.session_state["inspection_history"] = []
                        st.rerun()

    st.html(
        """
        <div class="rd-inline-legend" aria-label="Legenda pin peta">
            <span class="rd-legend-item"><span class="rd-dot rd-dot-round" style="background: var(--rd-pothole-dot);"></span>Parah</span>
            <span class="rd-legend-item"><span class="rd-dot rd-dot-round" style="background: var(--rd-crack-dot);"></span>Sedang</span>
            <span class="rd-legend-item"><span class="rd-dot rd-dot-round" style="background: var(--rd-good-dot);"></span>Ringan / Baik</span>
            <span class="rd-legend-item"><span class="rd-dot rd-dot-round" style="background: var(--rd-manhole-dot);"></span>Lokasi GPS perangkat</span>
        </div>
        """
    )

    device_gps = st.session_state.get("device_gps")
    selected_coord = st.session_state.get("selected_map_coord")

    fmap = build_inspection_map(
        records=records,
        device_gps=device_gps,
        selected_coord=selected_coord,
    )
    map_state = st_folium(
        fmap,
        width="stretch",
        height=470,
        returned_objects=["last_clicked"],
        key="folium_inspection_map",
    )

    if map_state and map_state.get("last_clicked"):
        clicked = map_state["last_clicked"]
        new_coord = (round(float(clicked["lat"]), 6), round(float(clicked["lng"]), 6))
        if selected_coord != new_coord:
            st.session_state["selected_map_coord"] = new_coord
            st.rerun()

    if selected_coord is not None:
        c_txt, c_btn = st.columns([3.5, 1], vertical_alignment="center")
        with c_txt:
            st.caption(
                f"Titik klik peta aktif: {selected_coord[0]:.6f}, {selected_coord[1]:.6f} "
                "(otomatis dipakai saat menyimpan hasil di Inspeksi File / Kamera Langsung)."
            )
        with c_btn:
            if st.button("Reset titik", key="btn_reset_coord"):
                st.session_state["selected_map_coord"] = None
                st.rerun()
    elif device_gps is not None:
        acc_str = f", akurasi ~{device_gps[2]} m" if device_gps[2] > 0 else ""
        st.caption(f"Peta dipusatkan ke GPS perangkat: {device_gps[0]:.6f}, {device_gps[1]:.6f}{acc_str}.")
    else:
        st.caption("Tip: klik tombol 'Gunakan GPS perangkat' di atas atau ikon bidik di pojok kiri peta untuk menyesuaikan peta dengan lokasi Anda.")

    st.html('<hr class="rd-section-rule" />')

    if not records:
        st.markdown("**Riwayat inspeksi**")
        st.caption(
            "Belum ada titik tersimpan. Jalankan deteksi di menu Inspeksi File atau Kamera Langsung, lalu klik 'Simpan ke peta'."
        )
        return

    total_points = len(records)
    severe_points = sum(1 for r in records if r["status"] == "Parah")
    total_damages = sum(int(r["total_damage"]) for r in records)
    total_manholes = sum(int(r["manhole_count"]) for r in records)

    st.html(
        f"""
        <section class="rd-strip" aria-label="Ringkasan riwayat inspeksi">
            <div class="rd-strip-grid-4">
                <div class="rd-strip-cell">
                    <div class="rd-strip-label">Titik tercatat</div>
                    <div class="rd-strip-value">{total_points}</div>
                </div>
                <div class="rd-strip-cell">
                    <div class="rd-strip-label">Status Parah</div>
                    <div class="rd-strip-value rd-val-pothole">{severe_points}</div>
                </div>
                <div class="rd-strip-cell">
                    <div class="rd-strip-label">Total kerusakan</div>
                    <div class="rd-strip-value rd-val-crack">{total_damages}</div>
                </div>
                <div class="rd-strip-cell">
                    <div class="rd-strip-label">Manhole (non-kerusakan)</div>
                    <div class="rd-strip-value rd-val-manhole">{total_manholes}</div>
                </div>
            </div>
        </section>
        """
    )

    st.markdown("**Riwayat inspeksi**")
    df = records_to_dataframe(records).rename(
        columns={
            "timestamp": "Waktu",
            "lokasi": "Lokasi",
            "sumber": "Sumber",
            "latitude": "Latitude",
            "longitude": "Longitude",
            "total_damage": "Kerusakan",
            "pothole_count": "Pothole",
            "crack_count": "Crack",
            "manhole_count": "Manhole",
            "damage_area_pct": "Luas (%)",
            "severity_score": "Skor",
            "status": "Status",
        }
    )
    st.dataframe(df, width="stretch", hide_index=True)


# App entry point
init_session_state()

with st.sidebar:
    st.html(
        """
        <div class="rd-brand">
            <div class="rd-brand-mark" aria-hidden="true">RD</div>
            <div>
                <div class="rd-brand-title">Road Inspection</div>
                <div class="rd-brand-sub">Smart City Monitor</div>
            </div>
        </div>
        """
    )

    st.html('<div class="rd-sidebar-label">Menu navigasi</div>')
    nav_items = [
        ("Inspeksi File", ":material/upload_file:", "nav_btn_file"),
        ("Kamera Langsung", ":material/videocam:", "nav_btn_live"),
        ("Peta & Laporan", ":material/map:", "nav_btn_map"),
    ]
    for label, icon, btn_key in nav_items:
        is_active = st.session_state["nav_mode"] == label
        if st.button(
            label,
            icon=icon,
            type="primary" if is_active else "secondary",
            width="stretch",
            key=btn_key,
        ):
            st.session_state["nav_mode"] = label
            if label != "Kamera Langsung":
                st.session_state["camera_running"] = False
            st.rerun()

    nav_mode = st.session_state["nav_mode"]

    conf_threshold = st.slider(
        "Confidence",
        min_value=0.10,
        max_value=0.95,
        value=0.35,
        step=0.05,
        key="conf_threshold",
        help="Ambang batas keyakinan minimum deteksi YOLOv11n.",
    )

    allowed_classes = st.pills(
        "Kelas deteksi",
        options=["Pothole", "Crack", "Manhole"],
        default=["Pothole", "Crack", "Manhole"],
        selection_mode="multi",
        key="allowed_classes",
    )
    allowed_classes = list(allowed_classes) if allowed_classes else []

    shape_choice = st.segmented_control(
        "Penanda kerusakan",
        options=["Bentuk Organik", "Kotak (BBox)"],
        default=st.session_state["shape_mode"],
        key="shape_selector",
        help="Bentuk Organik mengikuti kontur lubang/retakan (MobileSAM untuk foto, OpenCV untuk video/live).",
    )
    if shape_choice in ("Bentuk Organik", "Kotak (BBox)"):
        st.session_state["shape_mode"] = shape_choice

    theme_choice = st.segmented_control(
        "Tema",
        options=["Terang", "Gelap"],
        default=st.session_state["theme_mode"],
        key="theme_selector",
    )
    if theme_choice in ("Terang", "Gelap"):
        st.session_state["theme_mode"] = theme_choice

    sam_status = "+ MobileSAM" if DEFAULT_SAM_PATH.exists() else "+ Kontur OpenCV"
    model_label = f"YOLOv11n {sam_status}" if DEFAULT_MODEL_PATH.exists() else "models/best.pt belum ditemukan"
    st.caption(f"Model: {model_label}")

load_styles(st.session_state["theme_mode"])

model_instance = None
model_error: str | None = None
if nav_mode in ("Inspeksi File", "Kamera Langsung"):
    try:
        with st.spinner("Memuat model YOLOv11n..."):
            model_instance = load_yolo_model(DEFAULT_MODEL_PATH)
    except Exception as exc:
        model_error = str(exc)

if nav_mode == "Inspeksi File":
    if model_error:
        st.error(model_error, icon=":material/error:")
    else:
        render_upload_mode(
            model_instance,
            conf_threshold,
            allowed_classes,
            st.session_state["shape_mode"],
            st.session_state["theme_mode"],
        )
elif nav_mode == "Kamera Langsung":
    if model_error:
        st.error(model_error, icon=":material/error:")
    else:
        render_live_mode(
            model_instance,
            conf_threshold,
            allowed_classes,
            st.session_state["shape_mode"],
            st.session_state["theme_mode"],
        )
else:
    render_map_mode(st.session_state["theme_mode"])
