from __future__ import annotations

import base64
from typing import Any

import streamlit as st

_CAMERA_HTML = """
<div class="cam-wrap">
  <div class="cam-controls">
    <button id="btn-toggle" type="button" class="cam-btn cam-btn-primary">Buka Kamera Browser</button>
    <button id="btn-swap" type="button" class="cam-btn cam-btn-sec">Tukar Kamera (Belakang / Depan)</button>
    <button id="btn-capture" type="button" class="cam-btn cam-btn-primary" disabled>Ambil Foto &amp; Deteksi</button>
  </div>
  <div class="cam-status-row">
    <span id="cam-status" class="cam-status">Kamera siaga. Mode aktif: Kamera Belakang (tanpa mirror).</span>
  </div>
  <div id="cam-stage" class="cam-stage" hidden>
    <video id="cam-video" class="cam-video" autoplay playsinline muted></video>
  </div>
</div>
"""

_CAMERA_CSS = """
.cam-wrap {
  font-family: var(--st-font, 'Plus Jakarta Sans', 'Segoe UI', system-ui, sans-serif);
  color: var(--cam-fg, #161B22);
  touch-action: pan-y pinch-zoom;
}

.cam-controls {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  margin-bottom: 10px;
}

.cam-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-height: 46px;
  padding: 0 18px;
  border-radius: 8px;
  font-size: 14px;
  font-weight: 600;
  font-family: inherit;
  cursor: pointer;
  border: 1.5px solid var(--cam-border, #8A96A3);
  transition: background-color 140ms ease, border-color 140ms ease;
}

.cam-btn-primary {
  background: var(--cam-accent, #0F5C5E);
  border-color: var(--cam-accent, #0F5C5E);
  color: #FFFFFF;
}

.cam-btn-primary:hover:not(:disabled) {
  background: var(--cam-accent-hover, #0B4648);
  border-color: var(--cam-accent-hover, #0B4648);
}

.cam-btn-sec {
  background: var(--cam-sec-bg, #FFFFFF);
  border-color: var(--cam-border, #8A96A3);
  color: var(--cam-sec-fg, #161B22);
}

.cam-btn-sec:hover:not(:disabled) {
  background: var(--cam-sec-hover, #E0F2F1);
  border-color: var(--cam-accent, #0F5C5E);
}

.cam-btn:disabled {
  background: var(--cam-dis-bg, #E5E7EB);
  border-color: var(--cam-dis-border, #CFD5CD);
  color: var(--cam-dis-fg, #4B5563);
  cursor: not-allowed;
}

.cam-btn:focus-visible {
  outline: 2px solid var(--cam-accent, #0F5C5E);
  outline-offset: 2px;
}

.cam-status-row {
  margin-bottom: 10px;
}

.cam-status {
  font-size: 13px;
  color: var(--cam-muted, #4B5563);
}

.cam-stage {
  max-width: 760px;
  border-radius: 8px;
  overflow: hidden;
  border: 1px solid var(--cam-dis-border, #CFD5CD);
  background: #20262D;
}

/* Force un-mirrored orientation on both front and rear cameras and keep touch scroll working. */
.cam-video {
  display: block;
  width: 100%;
  height: auto;
  max-height: 62vh;
  object-fit: contain;
  transform: none !important;
  -webkit-transform: none !important;
  touch-action: pan-y pinch-zoom;
}

@media (max-width: 640px) {
  .cam-btn {
    width: 100%;
  }

  .cam-video {
    max-height: 48vh;
  }
}
"""

_CAMERA_JS = """
const stateMap = new WeakMap();

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const wrap = parentElement.querySelector(".cam-wrap");
  const btnToggle = parentElement.querySelector("#btn-toggle");
  const btnSwap = parentElement.querySelector("#btn-swap");
  const btnCapture = parentElement.querySelector("#btn-capture");
  const statusEl = parentElement.querySelector("#cam-status");
  const stageEl = parentElement.querySelector("#cam-stage");
  const videoEl = parentElement.querySelector("#cam-video");
  if (!wrap || !btnToggle || !btnSwap || !btnCapture || !videoEl) return;

  const isDark = data && data.theme === "Gelap";
  wrap.style.setProperty("--cam-fg", isDark ? "#F1F4F2" : "#161B22");
  wrap.style.setProperty("--cam-muted", isDark ? "#A7B2BA" : "#4B5563");
  wrap.style.setProperty("--cam-accent", isDark ? "#0F6B6E" : "#0F5C5E");
  wrap.style.setProperty("--cam-accent-hover", isDark ? "#0B5558" : "#0B4648");
  wrap.style.setProperty("--cam-sec-bg", isDark ? "#24303B" : "#FFFFFF");
  wrap.style.setProperty("--cam-sec-fg", isDark ? "#F1F4F2" : "#161B22");
  wrap.style.setProperty("--cam-sec-hover", isDark ? "#163A3D" : "#E0F2F1");
  wrap.style.setProperty("--cam-border", isDark ? "#586A7A" : "#8A96A3");
  wrap.style.setProperty("--cam-dis-bg", isDark ? "#1E262E" : "#E5E7EB");
  wrap.style.setProperty("--cam-dis-fg", isDark ? "#A7B2BA" : "#4B5563");
  wrap.style.setProperty("--cam-dis-border", isDark ? "#2E3740" : "#CFD5CD");

  let st = stateMap.get(parentElement);
  if (!st) {
    st = { stream: null, facing: "environment", deviceIndex: 0, devices: [] };
    stateMap.set(parentElement, st);
  }

  function facingLabel(mode) {
    return mode === "environment" ? "Kamera Belakang" : "Kamera Depan";
  }

  function stopStream() {
    if (st.stream) {
      st.stream.getTracks().forEach((t) => t.stop());
      st.stream = null;
    }
    videoEl.srcObject = null;
    stageEl.hidden = true;
    btnCapture.disabled = true;
    btnToggle.textContent = "Buka Kamera Browser";
  }

  async function refreshDevices() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
      const all = await navigator.mediaDevices.enumerateDevices();
      st.devices = all.filter((d) => d.kind === "videoinput");
    } catch (_) {
      st.devices = [];
    }
  }

  async function startStream(useDeviceCycle = false) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      statusEl.textContent = "Browser tidak mendukung akses kamera. Gunakan Chrome/Edge terbaru di localhost atau HTTPS.";
      return;
    }

    stopStream();
    statusEl.textContent = `Membuka ${facingLabel(st.facing)} (tanpa mirror)...`;

    let constraints;
    if (useDeviceCycle && st.devices.length > 1) {
      const chosen = st.devices[st.deviceIndex % st.devices.length];
      constraints = {
        video: { deviceId: { exact: chosen.deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      };
    } else {
      constraints = {
        video: { facingMode: { ideal: st.facing }, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      };
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      st.stream = stream;
      videoEl.srcObject = stream;
      stageEl.hidden = false;
      btnCapture.disabled = false;
      btnToggle.textContent = "Tutup Kamera";
      await refreshDevices();

      const track = stream.getVideoTracks()[0];
      const trackLabel = track && track.label ? ` | ${track.label}` : "";
      statusEl.textContent = `Aktif: ${facingLabel(st.facing)} (tanpa mirror)${trackLabel}`;
    } catch (err) {
      stopStream();
      const name = (err && err.name) || "";
      if (name === "NotAllowedError") {
        statusEl.textContent = "Izin kamera ditolak browser. Aktifkan izin kamera pada ikon gembok address bar lalu coba lagi.";
      } else if (name === "NotFoundError") {
        statusEl.textContent = "Perangkat kamera tidak ditemukan.";
      } else if (name === "NotReadableError") {
        statusEl.textContent = "Kamera sedang dipakai aplikasi lain (atau mode OpenCV masih aktif).";
      } else {
        statusEl.textContent = `Gagal membuka kamera: ${err && err.message ? err.message : name}`;
      }
    }
  }

  btnToggle.onclick = () => {
    if (st.stream) {
      stopStream();
      statusEl.textContent = `Kamera ditutup. Mode terpilih: ${facingLabel(st.facing)} (tanpa mirror).`;
    } else {
      startStream(false);
    }
  };

  btnSwap.onclick = async () => {
    st.facing = st.facing === "environment" ? "user" : "environment";
    await refreshDevices();
    let cycleByDevice = false;
    if (st.devices.length > 1) {
      st.deviceIndex = (st.deviceIndex + 1) % st.devices.length;
      cycleByDevice = true;
    }
    if (st.stream) {
      await startStream(cycleByDevice);
    } else {
      statusEl.textContent = `Mode terpilih: ${facingLabel(st.facing)} (tanpa mirror). Klik Buka Kamera Browser untuk memulai.`;
    }
  };

  btnCapture.onclick = () => {
    if (!st.stream || !videoEl.videoWidth || !videoEl.videoHeight) return;
    const canvas = document.createElement("canvas");
    canvas.width = videoEl.videoWidth;
    canvas.height = videoEl.videoHeight;
    const ctx = canvas.getContext("2d");
    // Identity transform guarantees zero horizontal flip on captured frames.
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL("image/jpeg", 0.92);
    const b64 = dataUrl.split(",")[1] || "";
    statusEl.textContent = `Foto diambil dari ${facingLabel(st.facing)} (${canvas.width}x${canvas.height}, tanpa mirror). Menjalankan deteksi...`;
    setTriggerValue("capture", {
      image_b64: b64,
      facing: facingLabel(st.facing),
      width: canvas.width,
      height: canvas.height,
      ts: Date.now(),
    });
  };

  return () => {
    stopStream();
  };
}
"""


@st.cache_resource
def _get_browser_camera_component():
    return st.components.v2.component(
        "road_unmirrored_browser_camera",
        html=_CAMERA_HTML,
        css=_CAMERA_CSS,
        js=_CAMERA_JS,
        isolate_styles=True,
    )


def render_browser_camera(
    *,
    key: str,
    theme_mode: str = "Terang",
) -> tuple[bytes, str, int] | None:
    """Render un-mirrored front/back browser camera and return (jpeg_bytes, facing_label, ts)."""
    component = _get_browser_camera_component()
    result = component(
        data={"theme": theme_mode},
        key=key,
        on_capture_change=lambda: None,
    )
    payload: Any = getattr(result, "capture", None)
    if not isinstance(payload, dict) or not payload.get("image_b64"):
        return None
    try:
        jpeg_bytes = base64.b64decode(payload["image_b64"])
    except Exception:
        return None
    return (jpeg_bytes, str(payload.get("facing", "Kamera Browser")), int(payload.get("ts", 0)))
