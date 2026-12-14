from __future__ import annotations

import html
from typing import Any

import folium
from folium.plugins import LocateControl
import pandas as pd
import streamlit as st

DEFAULT_CENTER: tuple[float, float] = (-6.200000, 106.816666)

STATUS_PIN_COLORS: dict[str, str] = {
    "Parah": "red",
    "Sedang": "orange",
    "Ringan": "green",
    "Baik": "darkgreen",
}

_GPS_HTML = """
<div class="gps-wrap">
  <button id="gps-btn" type="button" class="gps-btn">
    <svg class="gps-ico" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <circle cx="12" cy="12" r="3"></circle>
      <path d="M12 2v3M12 19v3M2 12h3M19 12h3"></path>
      <circle cx="12" cy="12" r="7"></circle>
    </svg>
    <span id="gps-label">Gunakan GPS perangkat</span>
  </button>
  <span id="gps-msg" class="gps-msg" aria-live="polite"></span>
</div>
"""

_GPS_CSS = """
.gps-wrap {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  font-family: var(--st-font, 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif);
  touch-action: pan-y pinch-zoom;
}

.gps-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  min-height: 46px;
  padding: 0 18px;
  border-radius: 8px;
  font-size: 14px;
  font-weight: 600;
  font-family: inherit;
  cursor: pointer;
  border: 1.5px solid var(--gps-accent, #0F5C5E);
  background: var(--gps-bg, #FFFFFF);
  color: var(--gps-fg, #0B4648);
  transition: background-color 140ms ease, border-color 140ms ease;
}

.gps-btn:hover:not(:disabled) {
  background: var(--gps-hover, #E6F2F2);
}

.gps-btn:focus-visible {
  outline: 2px solid var(--gps-accent, #0F5C5E);
  outline-offset: 2px;
}

.gps-btn:disabled {
  cursor: not-allowed;
  opacity: 0.65;
}

.gps-msg {
  font-size: 12px;
  color: var(--gps-muted, #4B5563);
}

@media (max-width: 640px) {
  .gps-btn {
    min-height: 44px;
    width: 100%;
  }
}
"""

_GPS_JS = """
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const wrap = parentElement.querySelector(".gps-wrap");
  const btn = parentElement.querySelector("#gps-btn");
  const labelEl = parentElement.querySelector("#gps-label");
  const msgEl = parentElement.querySelector("#gps-msg");
  if (!wrap || !btn || !labelEl || !msgEl) return;

  const isDark = data && data.theme === "Gelap";
  wrap.style.setProperty("--gps-bg", isDark ? "#24303B" : "#FFFFFF");
  wrap.style.setProperty("--gps-fg", isDark ? "#5EEAD4" : "#0B4648");
  wrap.style.setProperty("--gps-accent", isDark ? "#5EEAD4" : "#0F5C5E");
  wrap.style.setProperty("--gps-hover", isDark ? "#163A3D" : "#E0F2F1");
  wrap.style.setProperty("--gps-muted", isDark ? "#A7B2BA" : "#4B5563");

  const baseLabel = (data && data.label) || "Gunakan GPS perangkat";
  if (!btn.disabled) {
    labelEl.textContent = baseLabel;
  }

  btn.onclick = () => {
    if (!navigator.geolocation) {
      const err = "Browser tidak mendukung GPS perangkat.";
      msgEl.textContent = err;
      setTriggerValue("location", { error: err, ts: Date.now() });
      return;
    }

    btn.disabled = true;
    labelEl.textContent = "Mengambil GPS...";
    msgEl.textContent = "";

    navigator.geolocation.getCurrentPosition(
      (pos) => {
        btn.disabled = false;
        labelEl.textContent = baseLabel;
        const lat = Number(pos.coords.latitude.toFixed(6));
        const lon = Number(pos.coords.longitude.toFixed(6));
        const acc = Math.round(pos.coords.accuracy || 0);
        msgEl.textContent = `GPS aktif (${lat}, ${lon})`;
        setTriggerValue("location", { lat, lon, accuracy: acc, ts: Date.now() });
      },
      (err) => {
        btn.disabled = false;
        labelEl.textContent = baseLabel;
        let reason = "Gagal membaca lokasi GPS.";
        if (err && err.code === 1) {
          reason = "Izin lokasi ditolak. Aktifkan izin lokasi browser lalu coba lagi.";
        } else if (err && err.code === 2) {
          reason = "Sinyal lokasi perangkat tidak tersedia.";
        } else if (err && err.code === 3) {
          reason = "Waktu permintaan GPS habis. Coba lagi.";
        }
        msgEl.textContent = reason;
        setTriggerValue("location", { error: reason, ts: Date.now() });
      },
      { enableHighAccuracy: true, timeout: 10000, maximumAge: 30000 }
    );
  };
}
"""

@st.cache_resource
def _get_device_gps_component():
    # Register inside the active Streamlit runtime so bare-mode imports do not skip registration.
    return st.components.v2.component(
        "road_device_gps_button",
        html=_GPS_HTML,
        css=_GPS_CSS,
        js=_GPS_JS,
        isolate_styles=True,
    )


def render_device_gps_button(
    *,
    key: str,
    theme_mode: str = "Terang",
    label: str = "Gunakan GPS perangkat",
) -> dict[str, Any] | None:
    """Render browser geolocation button and return latest trigger payload."""
    component = _get_device_gps_component()
    result = component(
        data={"theme": theme_mode, "label": label},
        key=key,
        on_location_change=lambda: None,
    )
    payload = getattr(result, "location", None)
    return payload if isinstance(payload, dict) else None


def _popup_html(record: dict[str, Any]) -> str:
    location = html.escape(str(record.get("lokasi", "Lokasi inspeksi")))
    timestamp = html.escape(str(record.get("timestamp", "-")))
    status = html.escape(str(record.get("status", "-")))
    source = html.escape(str(record.get("sumber", "-")))
    score = record.get("severity_score", 0.0)
    total_damage = record.get("total_damage", 0)
    pothole = record.get("pothole_count", 0)
    crack = record.get("crack_count", 0)
    manhole = record.get("manhole_count", 0)
    lat = record.get("latitude", 0.0)
    lon = record.get("longitude", 0.0)

    return f"""
    <div style="font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif; min-width: 220px; color: #161B22; font-size: 13px; line-height: 1.45;">
        <div style="font-weight: 700; font-size: 14px; margin-bottom: 4px;">{location}</div>
        <div style="color: #4B5563; font-size: 11px; margin-bottom: 8px;">{timestamp} | {source}</div>
        <div style="padding: 6px 8px; border-radius: 6px; background: #F4F5F3; margin-bottom: 8px;">
            <strong>Status:</strong> {status} (Skor {score}/100)<br/>
            <strong>Total kerusakan:</strong> {total_damage} (Pothole {pothole}, Crack {crack})<br/>
            <strong>Infrastruktur (Manhole):</strong> {manhole}
        </div>
        <div style="font-family: monospace; font-size: 11px; color: #4B5563;">
            {lat:.6f}, {lon:.6f}
        </div>
    </div>
    """


def build_inspection_map(
    records: list[dict[str, Any]],
    device_gps: tuple[float, float, int] | None = None,
    selected_coord: tuple[float, float] | None = None,
) -> folium.Map:
    if selected_coord is not None:
        center = [selected_coord[0], selected_coord[1]]
        zoom = 16
    elif device_gps is not None:
        center = [device_gps[0], device_gps[1]]
        zoom = 16
    elif records:
        last = records[-1]
        center = [float(last["latitude"]), float(last["longitude"])]
        zoom = 14
    else:
        center = [DEFAULT_CENTER[0], DEFAULT_CENTER[1]]
        zoom = 12

    # Disable scroll-wheel hijack so page scrolling stays smooth around the map container.
    fmap = folium.Map(
        location=center,
        zoom_start=zoom,
        tiles="OpenStreetMap",
        control_scale=True,
        scrollWheelZoom=False,
    )
    LocateControl(
        auto_start=False,
        keepCurrentZoomLevel=False,
        strings={"title": "Pusatkan ke lokasi GPS perangkat"},
    ).add_to(fmap)

    if device_gps is not None:
        d_lat, d_lon, d_acc = device_gps
        if d_acc > 0:
            folium.Circle(
                location=[d_lat, d_lon],
                radius=min(d_acc, 500),
                color="#1D72D8",
                weight=1,
                fill=True,
                fill_color="#1D72D8",
                fill_opacity=0.12,
            ).add_to(fmap)
        folium.CircleMarker(
            location=[d_lat, d_lon],
            radius=7,
            color="#FFFFFF",
            weight=2,
            fill=True,
            fill_color="#1D72D8",
            fill_opacity=1.0,
            tooltip=f"Lokasi GPS perangkat ({d_lat:.6f}, {d_lon:.6f})",
        ).add_to(fmap)

    for rec in records:
        status = str(rec.get("status", "Ringan"))
        pin_color = STATUS_PIN_COLORS.get(status, "green")
        icon_name = "exclamation-sign" if status in ("Parah", "Sedang") else "ok-sign"
        folium.Marker(
            location=[float(rec["latitude"]), float(rec["longitude"])],
            popup=folium.Popup(_popup_html(rec), max_width=290),
            tooltip=f"{rec.get('lokasi', 'Titik')} ({status}, skor {rec.get('severity_score', 0)})",
            icon=folium.Icon(color=pin_color, icon=icon_name, prefix="glyphicon"),
        ).add_to(fmap)

    if selected_coord is not None:
        folium.CircleMarker(
            location=[selected_coord[0], selected_coord[1]],
            radius=8,
            color="#0F5C5E",
            weight=2,
            fill=True,
            fill_color="#0F5C5E",
            fill_opacity=0.55,
            tooltip=f"Titik klik peta: {selected_coord[0]:.6f}, {selected_coord[1]:.6f}",
        ).add_to(fmap)

    return fmap


def records_to_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    columns = [
        "timestamp",
        "lokasi",
        "sumber",
        "latitude",
        "longitude",
        "total_damage",
        "pothole_count",
        "crack_count",
        "manhole_count",
        "damage_area_pct",
        "severity_score",
        "status",
    ]
    if not records:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(records)
    for col in columns:
        if col not in df.columns:
            df[col] = None
    return df[columns]


def records_to_csv_bytes(records: list[dict[str, Any]]) -> bytes:
    """Export history with UTF-8 BOM so Excel on Windows preserves characters."""
    df = records_to_dataframe(records).rename(
        columns={
            "timestamp": "Waktu",
            "lokasi": "Lokasi",
            "sumber": "Sumber Deteksi",
            "latitude": "Latitude",
            "longitude": "Longitude",
            "total_damage": "Total Kerusakan (Pothole+Crack)",
            "pothole_count": "Jumlah Pothole",
            "crack_count": "Jumlah Crack",
            "manhole_count": "Infrastruktur (Manhole)",
            "damage_area_pct": "Rasio Luas Kerusakan (%)",
            "severity_score": "Skor Keparahan",
            "status": "Status Keparahan",
        }
    )
    return df.to_csv(index=False).encode("utf-8-sig")
