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

from utils.camera_helper import build_overlay_payload, render_live_browser_camera
from utils.detector import (
    DEFAULT_MODEL_PATH,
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
    page_title="Road Damage Inspection",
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
        "browser_live_ack_ts": 0,
        "browser_live_overlay": [],
        "browser_live_summary": None,
        "browser_live_facing": "Kamera Belakang",
        "browser_snap_ts": 0,
        "browser_snap_bytes": None,
        "browser_snap_facing": "Kamera Belakang",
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
    st.toast(f"GPS: {lat:.5f}, {lon:.5f}", icon=":material/my_location:")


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
        <div class="rd-inline-legend" aria-label="Legenda kelas">
            <span class="rd-legend-item"><span class="rd-dot" style="background: var(--rd-pothole-dot);"></span>Pothole</span>
            <span class="rd-legend-item"><span class="rd-dot" style="background: var(--rd-crack-dot);"></span>Crack</span>
            <span class="rd-legend-item"><span class="rd-dot" style="background: var(--rd-manhole-dot);"></span>Manhole (Non-kerusakan)</span>
        </div>
        """
    )


def render_result_strip(summary: dict[str, Any]) -> None:
    variant = summary["variant"]
    score = float(summary["severity_score"])
    st.html(
        f"""
        <section class="rd-strip rd-sev-{variant}" aria-label="Ringkasan hasil">
            <div class="rd-strip-grid">
                <div class="rd-strip-cell">
                    <div class="rd-strip-label">Keparahan</div>
                    <div class="rd-strip-value-row">
                        <span class="rd-strip-value">{score:.1f}</span>
                        <span class="rd-strip-unit">/ 100</span>
                        <span class="rd-tag rd-tag-{variant}">{html.escape(summary['status'])}</span>
                    </div>
                    <div class="rd-strip-sub">{html.escape(summary['recommendation'])}</div>
                </div>
                <div class="rd-strip-cell">
                    <div class="rd-strip-label">Kerusakan</div>
                    <div class="rd-strip-value">{summary['total_damage']}</div>
                    <div class="rd-strip-sub">{summary['damage_area_pct']:.2f}% area</div>
                </div>
                <div class="rd-strip-cell">
                    <div class="rd-strip-label"><span class="rd-dot" style="background: var(--rd-pothole-dot);"></span>Pothole</div>
                    <div class="rd-strip-value rd-val-pothole">{summary['pothole_count']}</div>
                </div>
                <div class="rd-strip-cell">
                    <div class="rd-strip-label"><span class="rd-dot" style="background: var(--rd-crack-dot);"></span>Crack</div>
                    <div class="rd-strip-value rd-val-crack">{summary['crack_count']}</div>
                </div>
                <div class="rd-strip-cell">
                    <div class="rd-strip-label"><span class="rd-dot" style="background: var(--rd-manhole-dot);"></span>Manhole</div>
                    <div class="rd-strip-value rd-val-manhole">{summary['manhole_count']}</div>
                    <div class="rd-strip-sub">Non-kerusakan</div>
                </div>
            </div>
        </section>
        """
    )


def render_live_counter_html(summary: dict[str, Any] | None) -> str:
    if summary is None:
        return ""
    variant = summary["variant"]
    return f"""
    <div style="margin-bottom: 10px;">
        <span class="rd-tag rd-tag-{variant}">{html.escape(summary['status'])} ({summary['severity_score']:.1f}/100)</span>
    </div>
    <div class="rd-live-list">
        <div class="rd-live-row">
            <span class="rd-live-row-label">Kerusakan</span>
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
            <span class="rd-live-row-label"><span class="rd-dot" style="background: var(--rd-manhole-dot);"></span>Manhole</span>
            <span class="rd-live-row-val rd-val-manhole">{summary['manhole_count']}</span>
        </div>
    </div>
    """


def render_detection_table(detections: list[dict[str, Any]], is_video: bool = False) -> None:
    if not detections:
        st.caption("Tidak ada objek terdeteksi.")
        return

    rows = []
    for idx, det in enumerate(detections, start=1):
        row: dict[str, Any] = {
            "No": idx,
            "Kelas": det["class_name"],
            "Bobot": int(CLASS_WEIGHTS.get(det["class_name"], 0)),
            "Conf": round(float(det["confidence"]), 2),
            "Luas (%)": round(float(det["area_ratio"]) * 100.0, 2),
            "Bentuk": det.get("shape_source", "BBox"),
        }
        if is_video:
            row["ID"] = det["track_id"] if det.get("track_id") is not None else "-"
            row["Frame"] = det.get("frames_seen", 1)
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
    head_l, head_r = st.columns([1.2, 1.8], vertical_alignment="center")
    with head_l:
        st.html('<h2 class="rd-section-title">Simpan ke peta</h2>')
    with head_r:
        gps_payload = render_device_gps_button(
            key=f"gps_btn_{section_id}",
            theme_mode=theme_mode,
            label="GPS Perangkat",
        )
        handle_gps_trigger(gps_payload, sync_keys=(lat_key, lon_key))

    device_gps = st.session_state.get("device_gps")
    selected_map = st.session_state.get("selected_map_coord")

    if detected_gps is not None and device_gps is None:
        init_lat, init_lon = detected_gps
    elif device_gps is not None:
        init_lat, init_lon = device_gps[0], device_gps[1]
    elif selected_map is not None:
        init_lat, init_lon = selected_map
    else:
        init_lat, init_lon = DEFAULT_CENTER

    if lat_key not in st.session_state:
        st.session_state[lat_key] = float(init_lat)
    if lon_key not in st.session_state:
        st.session_state[lon_key] = float(init_lon)

    with st.form(key=f"form_{section_id}", border=False):
        c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1.1], vertical_alignment="bottom")
        with c1:
            lokasi = st.text_input("Lokasi", value=default_location, placeholder="Nama ruas jalan")
        with c2:
            latitude = st.number_input("Latitude", min_value=-90.0, max_value=90.0, format="%.6f", key=lat_key)
        with c3:
            longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, format="%.6f", key=lon_key)
        with c4:
            submitted = st.form_submit_button("Simpan", type="primary", width="stretch")

    if submitted:
        add_inspection_record(
            lokasi=lokasi or default_location or "Ruas inspeksi",
            sumber=source_label,
            latitude=latitude,
            longitude=longitude,
            summary=summary,
        )
        st.toast("Tersimpan ke Peta & Laporan", icon=":material/check_circle:")


def render_upload_mode(
    model: Any,
    conf_threshold: float,
    allowed_classes: list[str],
    shape_mode: str,
    theme_mode: str,
) -> None:
    st.html('<header class="rd-header"><h1 class="rd-title">Inspeksi File</h1></header>')

    uploaded = st.file_uploader(
        "Pilih foto atau video",
        type=["jpg", "jpeg", "png", "mp4", "avi", "mov"],
        key="inspection_uploader",
    )
    render_inline_class_legend()

    if uploaded is None:
        return

    if not allowed_classes:
        st.warning("Aktifkan minimal satu kelas di sidebar.", icon=":material/warning:")

    suffix = Path(uploaded.name).suffix.lower()
    raw_bytes = uploaded.getvalue()

    if suffix in (".jpg", ".jpeg", ".png"):
        try:
            image_bgr = decode_uploaded_image(raw_bytes)
        except Exception as exc:
            st.error(f"Gagal membaca gambar: {exc}", icon=":material/error:")
            return

        with st.spinner("Mendeteksi..."):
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
            st.markdown("**Asli**")
            st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), width="stretch")
            if detected_gps:
                st.caption(f"EXIF GPS: {detected_gps[0]:.5f}, {detected_gps[1]:.5f}")

        with col_after:
            st.markdown("**Hasil Deteksi**")
            st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), width="stretch")

        with st.expander(f"Detail ({len(detections)})", expanded=False):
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

    cache_key = (uploaded.name, uploaded.size, round(conf_threshold, 2), tuple(sorted(allowed_classes)), shape_mode)
    cached_result = (
        st.session_state["video_cache_result"]
        if st.session_state.get("video_cache_key") == cache_key
        else None
    )

    if cached_result is None:
        progress_bar = st.progress(0, text="Memproses video...")

        def on_progress(current_frame: int, total_frames: int) -> None:
            ratio = min(current_frame / max(total_frames, 1), 1.0)
            progress_bar.progress(ratio, text=f"Frame {current_frame} / {total_frames}")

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
        st.markdown("**Asli**")
        st.video(raw_bytes)

    with col_ann:
        st.markdown("**Hasil Deteksi**")
        st.video(cached_result["video_bytes"], format=cached_result["video_mime"])
        ext_out = ".webm" if "webm" in cached_result["video_mime"] else ".mp4"
        st.download_button(
            "Unduh Video",
            data=cached_result["video_bytes"],
            file_name=f"deteksi_{Path(uploaded.name).stem}{ext_out}",
            mime=cached_result["video_mime"],
            icon=":material/download:",
        )

    with st.expander(f"Detail ({len(cached_result['unique_detections'])})", expanded=False):
        render_detection_table(cached_result["unique_detections"], is_video=True)

    render_save_section(
        section_id=f"vid_{uploaded.name}_{uploaded.size}",
        summary=summary,
        source_label="Upload Video",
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


@st.fragment
def _render_browser_live_fragment(
    model: Any,
    conf_threshold: float,
    allowed_classes: list[str],
    shape_mode: str,
    theme_mode: str,
) -> None:
    """Isolated fragment keeps the mobile browser video stream alive during live inference."""
    cam_col, stat_col = st.columns([1.85, 1.0], gap="large")
    with cam_col:
        frame_data = render_live_browser_camera(
            key="live_browser_cam",
            theme_mode=theme_mode,
            overlay=st.session_state["browser_live_overlay"],
            ack_ts=st.session_state["browser_live_ack_ts"],
        )

    if frame_data is not None:
        ts = frame_data["ts"]
        kind = frame_data["kind"]
        if kind == "live" and ts > int(st.session_state["browser_live_ack_ts"]):
            img_bgr = decode_uploaded_image(frame_data["bytes"])
            h, w = img_bgr.shape[:2]
            _, detections, summary = detect_live_frame(
                model,
                img_bgr,
                conf_threshold=conf_threshold,
                allowed_classes=allowed_classes,
                shape_mode=shape_mode,
            )
            st.session_state["browser_live_overlay"] = build_overlay_payload(detections, w, h, shape_mode)
            st.session_state["browser_live_ack_ts"] = ts
            st.session_state["browser_live_summary"] = summary
            st.session_state["browser_live_facing"] = frame_data["facing"]
            st.rerun(scope="fragment")
        elif kind == "snapshot" and ts > int(st.session_state["browser_snap_ts"]):
            st.session_state["browser_snap_ts"] = ts
            st.session_state["browser_snap_bytes"] = frame_data["bytes"]
            st.session_state["browser_snap_facing"] = frame_data["facing"]
            st.rerun(scope="app")

    with stat_col:
        live_summary = st.session_state.get("browser_live_summary")
        if live_summary is not None:
            st.html(render_live_counter_html(live_summary))


def render_live_mode(
    model: Any,
    conf_threshold: float,
    allowed_classes: list[str],
    shape_mode: str,
    theme_mode: str,
) -> None:
    st.html('<header class="rd-header"><h1 class="rd-title">Kamera</h1></header>')

    has_local_cam = sys.platform.startswith("win") or Path("/dev/video0").exists()
    if has_local_cam:
        cam_mode = st.segmented_control(
            "Mode kamera",
            options=["Kamera Browser (Live & Mobile)", "OpenCV (Lokal PC)"],
            default="Kamera Browser (Live & Mobile)",
            label_visibility="collapsed",
            key="live_camera_mode",
        )
    else:
        cam_mode = "Kamera Browser (Live & Mobile)"

    render_inline_class_legend()

    if cam_mode != "OpenCV (Lokal PC)":
        st.session_state["camera_running"] = False
        _render_browser_live_fragment(model, conf_threshold, allowed_classes, shape_mode, theme_mode)

        snap_bytes = st.session_state.get("browser_snap_bytes")
        if snap_bytes is not None:
            image_bgr = decode_uploaded_image(snap_bytes)
            with st.spinner("Mendeteksi..."):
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
                st.markdown("**Asli**")
                st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), width="stretch")
            with c2:
                st.markdown("**Hasil Deteksi**")
                st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), width="stretch")

            with st.expander(f"Detail ({len(detections)})", expanded=False):
                render_detection_table(detections, is_video=False)

            render_save_section(
                section_id=f"snap_{st.session_state['browser_snap_ts']}",
                summary=summary,
                source_label=st.session_state["browser_snap_facing"],
                theme_mode=theme_mode,
                default_location="Tangkapan kamera",
                detected_gps=None,
            )
        elif st.session_state.get("browser_live_summary") is not None:
            render_save_section(
                section_id="browser_live_save",
                summary=st.session_state["browser_live_summary"],
                source_label=f"Live ({st.session_state['browser_live_facing']})",
                theme_mode=theme_mode,
                default_location="Deteksi live",
                detected_gps=None,
            )
        return

    # Optional local PC OpenCV webcam mode
    facing = st.session_state["opencv_facing"]
    next_facing = "Depan" if facing == "Belakang" else "Belakang"

    with st.container(horizontal=True, vertical_alignment="center"):
        if st.button(
            "Start Camera",
            type="primary",
            icon=":material/videocam:",
            disabled=st.session_state["camera_running"],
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
            f"Tukar: {facing}",
            icon=":material/cameraswitch:",
            key="btn_swap_opencv_camera",
        ):
            st.session_state["opencv_facing"] = next_facing
            st.rerun()
        with st.popover("Indeks", icon=":material/tune:"):
            st.selectbox("Depan", options=[0, 1, 2], key="front_cam_index")
            st.selectbox("Belakang", options=[0, 1, 2], key="back_cam_index")

    active_index = (
        int(st.session_state["back_cam_index"])
        if st.session_state["opencv_facing"] == "Belakang"
        else int(st.session_state["front_cam_index"])
    )

    feed_col, stats_col = st.columns([1.85, 1.0], gap="large")
    with feed_col:
        feed_meta_slot = st.empty()
        feed_image_slot = st.empty()
    with stats_col:
        live_stats_slot = st.empty()

    def _render_opencv_stats(summary: dict[str, Any] | None, fps_val: float, active: bool, note: str) -> None:
        dot_color = "var(--rd-pothole-dot)" if active else "var(--rd-border-strong)"
        state_text = f"LIVE | {note}" if active else f"SIAGA | {note}"
        feed_meta_slot.html(
            f"""
            <div class="rd-live-bar">
                <span><span class="rd-dot rd-dot-round" style="background: {dot_color}; margin-right: 6px;"></span>{html.escape(state_text)}</span>
                <span>{fps_val:.1f} FPS</span>
            </div>
            """
        )
        if summary is not None:
            live_stats_slot.html(render_live_counter_html(summary))

    cam_desc = f"{st.session_state['opencv_facing']} (#{active_index})"

    if st.session_state["camera_running"]:
        cap = _open_opencv_camera(active_index)
        if not cap.isOpened() and active_index != 0:
            cap.release()
            cap = _open_opencv_camera(0)
            if cap.isOpened():
                cam_desc = "Kamera #0"

        if not cap.isOpened():
            st.session_state["camera_running"] = False
            _render_opencv_stats(None, 0.0, active=False, note=cam_desc)
            feed_image_slot.error("Kamera OpenCV tidak ditemukan.", icon=":material/error:")
            return

        fps_ema = 0.0
        prev_time = time.perf_counter()
        try:
            while st.session_state.get("camera_running", False):
                ok, frame = cap.read()
                if not ok:
                    st.session_state["camera_running"] = False
                    break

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
                _render_opencv_stats(summary, fps_ema, active=True, note=cam_desc)
        finally:
            cap.release()
    else:
        last_summary = st.session_state.get("last_live_summary")
        last_frame = st.session_state.get("last_live_frame_rgb")
        _render_opencv_stats(last_summary, 0.0, active=False, note=cam_desc)

        if last_frame is not None:
            feed_image_slot.image(last_frame, width="stretch")
            if last_summary is not None:
                render_save_section(
                    section_id="live_snapshot",
                    summary=last_summary,
                    source_label=f"OpenCV ({st.session_state['opencv_facing']})",
                    theme_mode=theme_mode,
                    default_location="Snapshot kamera",
                    detected_gps=None,
                )


def render_map_mode(theme_mode: str) -> None:
    records: list[dict[str, Any]] = st.session_state["inspection_history"]

    st.html('<header class="rd-header"><h1 class="rd-title">Peta &amp; Laporan</h1></header>')

    bar_left, bar_right = st.columns([1.4, 1.6], vertical_alignment="center")
    with bar_left:
        gps_payload = render_device_gps_button(
            key="gps_btn_map_page",
            theme_mode=theme_mode,
            label="GPS Perangkat",
        )
        handle_gps_trigger(gps_payload)
    with bar_right:
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.download_button(
                "Unduh CSV",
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
                    if st.button("Hapus semua", type="primary", key="btn_confirm_clear_history"):
                        st.session_state["inspection_history"] = []
                        st.rerun()

    st.html(
        """
        <div class="rd-inline-legend" aria-label="Legenda peta">
            <span class="rd-legend-item"><span class="rd-dot rd-dot-round" style="background: var(--rd-pothole-dot);"></span>Parah</span>
            <span class="rd-legend-item"><span class="rd-dot rd-dot-round" style="background: var(--rd-crack-dot);"></span>Sedang</span>
            <span class="rd-legend-item"><span class="rd-dot rd-dot-round" style="background: var(--rd-good-dot);"></span>Ringan / Baik</span>
            <span class="rd-legend-item"><span class="rd-dot rd-dot-round" style="background: var(--rd-manhole-dot);"></span>GPS</span>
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
        height=440,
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
            st.caption(f"Titik: {selected_coord[0]:.6f}, {selected_coord[1]:.6f}")
        with c_btn:
            if st.button("Reset", key="btn_reset_coord"):
                st.session_state["selected_map_coord"] = None
                st.rerun()
    elif device_gps is not None:
        st.caption(f"GPS: {device_gps[0]:.6f}, {device_gps[1]:.6f}")

    st.html('<hr class="rd-section-rule" />')

    if not records:
        st.caption("Belum ada data tersimpan.")
        return

    total_points = len(records)
    severe_points = sum(1 for r in records if r["status"] == "Parah")
    total_damages = sum(int(r["total_damage"]) for r in records)
    total_manholes = sum(int(r["manhole_count"]) for r in records)

    st.html(
        f"""
        <section class="rd-strip" aria-label="Ringkasan riwayat">
            <div class="rd-strip-grid-4">
                <div class="rd-strip-cell">
                    <div class="rd-strip-label">Titik</div>
                    <div class="rd-strip-value">{total_points}</div>
                </div>
                <div class="rd-strip-cell">
                    <div class="rd-strip-label">Parah</div>
                    <div class="rd-strip-value rd-val-pothole">{severe_points}</div>
                </div>
                <div class="rd-strip-cell">
                    <div class="rd-strip-label">Kerusakan</div>
                    <div class="rd-strip-value rd-val-crack">{total_damages}</div>
                </div>
                <div class="rd-strip-cell">
                    <div class="rd-strip-label">Manhole</div>
                    <div class="rd-strip-value rd-val-manhole">{total_manholes}</div>
                </div>
            </div>
        </section>
        """
    )

    df = records_to_dataframe(records).rename(
        columns={
            "timestamp": "Waktu",
            "lokasi": "Lokasi",
            "sumber": "Sumber",
            "latitude": "Lat",
            "longitude": "Lon",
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
            <div class="rd-brand-title">Road Inspection</div>
        </div>
        """
    )

    nav_items = [
        ("Inspeksi File", ":material/upload_file:", "nav_btn_file"),
        ("Kamera", ":material/videocam:", "nav_btn_live"),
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
            if label != "Kamera":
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
    )

    allowed_classes = st.pills(
        "Kelas",
        options=["Pothole", "Crack", "Manhole"],
        default=["Pothole", "Crack", "Manhole"],
        selection_mode="multi",
        key="allowed_classes",
    )
    allowed_classes = list(allowed_classes) if allowed_classes else []

    shape_choice = st.segmented_control(
        "Penanda",
        options=["Bentuk Organik", "Kotak"],
        default=st.session_state["shape_mode"] if st.session_state["shape_mode"] in ("Bentuk Organik", "Kotak") else "Bentuk Organik",
        key="shape_selector",
    )
    if shape_choice in ("Bentuk Organik", "Kotak"):
        st.session_state["shape_mode"] = shape_choice

    theme_choice = st.segmented_control(
        "Tema",
        options=["Terang", "Gelap"],
        default=st.session_state["theme_mode"],
        key="theme_selector",
    )
    if theme_choice in ("Terang", "Gelap"):
        st.session_state["theme_mode"] = theme_choice

load_styles(st.session_state["theme_mode"])

model_instance = None
model_error: str | None = None
if nav_mode in ("Inspeksi File", "Kamera"):
    try:
        with st.spinner("Memuat model..."):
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
elif nav_mode == "Kamera":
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
