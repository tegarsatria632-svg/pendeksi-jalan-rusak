from __future__ import annotations

import base64
from typing import Any

import numpy as np
import streamlit as st

CLASS_HEX_COLORS: dict[str, str] = {
    "Pothole": "#DC2828",
    "Crack": "#EB8216",
    "Manhole": "#1D72D8",
}

_CAMERA_HTML = """
<div class="cam-wrap">
  <div class="cam-controls">
    <button id="btn-live" type="button" class="cam-btn cam-btn-primary">Mulai Live</button>
    <button id="btn-swap" type="button" class="cam-btn cam-btn-sec">Tukar: Belakang</button>
    <button id="btn-snap" type="button" class="cam-btn cam-btn-sec" disabled>Ambil Foto</button>
  </div>
  <div id="cam-meta" class="cam-meta">Siaga</div>
  <div id="cam-stage" class="cam-stage" hidden>
    <video id="cam-video" class="cam-video" autoplay playsinline muted></video>
    <canvas id="cam-overlay" class="cam-overlay"></canvas>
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
  gap: 8px;
  align-items: center;
  margin-bottom: 8px;
}

.cam-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-height: 46px;
  padding: 0 16px;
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

.cam-btn-stop {
  background: #B42318;
  border-color: #B42318;
  color: #FFFFFF;
}

.cam-btn-stop:hover:not(:disabled) {
  background: #912018;
  border-color: #912018;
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

.cam-meta {
  font-family: 'IBM Plex Mono', 'Consolas', monospace;
  font-size: 12px;
  color: var(--cam-muted, #4B5563);
  margin-bottom: 8px;
  min-height: 18px;
}

.cam-stage {
  position: relative;
  width: 100%;
  max-width: 760px;
  border-radius: 8px;
  overflow: hidden;
  border: 1px solid var(--cam-dis-border, #CFD5CD);
  background: #20262D;
  touch-action: pan-y pinch-zoom;
}

/* Force un-mirrored orientation on both front and rear cameras. */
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

.cam-overlay {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
  transform: none !important;
}

@media (max-width: 640px) {
  .cam-controls {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }

  #btn-live {
    grid-column: 1 / -1;
  }

  .cam-btn {
    width: 100%;
    padding: 0 10px;
    font-size: 13.5px;
  }

  .cam-video {
    max-height: 52vh;
  }
}
"""

_CAMERA_JS = """
const stateMap = new WeakMap();

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const wrap = parentElement.querySelector(".cam-wrap");
  const btnLive = parentElement.querySelector("#btn-live");
  const btnSwap = parentElement.querySelector("#btn-swap");
  const btnSnap = parentElement.querySelector("#btn-snap");
  const metaEl = parentElement.querySelector("#cam-meta");
  const stageEl = parentElement.querySelector("#cam-stage");
  const videoEl = parentElement.querySelector("#cam-video");
  const overlayEl = parentElement.querySelector("#cam-overlay");
  if (!wrap || !btnLive || !btnSwap || !btnSnap || !videoEl || !overlayEl) return;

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
    st = {
      stream: null,
      live: false,
      facing: "environment",
      deviceIndex: 0,
      devices: [],
      inFlight: false,
      lastAck: 0,
      lastSentAt: 0,
      fps: 0,
      timerId: null,
    };
    stateMap.set(parentElement, st);
  }

  function facingShort(mode) {
    return mode === "environment" ? "Belakang" : "Depan";
  }

  function updateButtons() {
    btnSwap.textContent = `Tukar: ${facingShort(st.facing)}`;
    if (st.live) {
      btnLive.textContent = "Hentikan Live";
      btnLive.classList.remove("cam-btn-primary");
      btnLive.classList.add("cam-btn-stop");
      btnSnap.disabled = false;
    } else {
      btnLive.textContent = "Mulai Live";
      btnLive.classList.remove("cam-btn-stop");
      btnLive.classList.add("cam-btn-primary");
      btnSnap.disabled = !st.stream;
    }
  }

  function drawOverlay(items) {
    const rect = videoEl.getBoundingClientRect();
    const cw = Math.max(1, Math.round(rect.width));
    const ch = Math.max(1, Math.round(rect.height));
    if (overlayEl.width !== cw || overlayEl.height !== ch) {
      overlayEl.width = cw;
      overlayEl.height = ch;
    }
    const ctx = overlayEl.getContext("2d");
    ctx.clearRect(0, 0, cw, ch);
    if (!Array.isArray(items) || items.length === 0) return;

    ctx.lineJoin = "round";
    ctx.font = "600 12px 'Plus Jakarta Sans', sans-serif";

    for (const item of items) {
      const color = item.color || "#0F5C5E";
      let anchorX = 0;
      let anchorY = 0;

      if (item.mode === "poly" && Array.isArray(item.polys) && item.polys.length > 0) {
        let minY = ch;
        let minX = 0;
        ctx.fillStyle = color + "4D";
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.5;
        for (const poly of item.polys) {
          if (!poly || poly.length < 3) continue;
          ctx.beginPath();
          poly.forEach(([nx, ny], i) => {
            const px = nx * cw;
            const py = ny * ch;
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
            if (py < minY) {
              minY = py;
              minX = px;
            }
          });
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        }
        anchorX = minX;
        anchorY = minY;
      } else if (Array.isArray(item.bbox) && item.bbox.length === 4) {
        const [x1, y1, x2, y2] = item.bbox;
        const px = x1 * cw;
        const py = y1 * ch;
        const pw = (x2 - x1) * cw;
        const ph = (y2 - y1) * ch;
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.5;
        ctx.strokeRect(px, py, pw, ph);
        anchorX = px;
        anchorY = py;
      }

      const label = item.label || "";
      if (label) {
        const tw = ctx.measureText(label).width;
        const padX = 6;
        const bh = 20;
        const bx = Math.max(0, Math.min(anchorX, cw - tw - padX * 2));
        const by = anchorY - bh - 2 < 0 ? Math.min(ch - bh, anchorY + 4) : anchorY - bh - 2;
        ctx.fillStyle = color;
        ctx.fillRect(bx, by, tw + padX * 2, bh);
        ctx.fillStyle = "#FFFFFF";
        ctx.fillText(label, bx + padX, by + 14);
      }
    }
  }

  function clearLoop() {
    if (st.timerId) {
      clearTimeout(st.timerId);
      st.timerId = null;
    }
  }

  function stopStream() {
    st.live = false;
    st.inFlight = false;
    clearLoop();
    if (st.stream) {
      st.stream.getTracks().forEach((t) => t.stop());
      st.stream = null;
    }
    videoEl.srcObject = null;
    stageEl.hidden = true;
    const ctx = overlayEl.getContext("2d");
    ctx.clearRect(0, 0, overlayEl.width, overlayEl.height);
    updateButtons();
  }

  function captureBase64(maxSide, quality) {
    if (!st.stream || !videoEl.videoWidth || !videoEl.videoHeight) return null;
    const vw = videoEl.videoWidth;
    const vh = videoEl.videoHeight;
    const scale = maxSide && Math.max(vw, vh) > maxSide ? maxSide / Math.max(vw, vh) : 1;
    const w = Math.max(2, Math.round(vw * scale));
    const h = Math.max(2, Math.round(vh * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    // Identity transform ensures zero horizontal mirroring on front and rear cameras.
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.drawImage(videoEl, 0, 0, w, h);
    const dataUrl = canvas.toDataURL("image/jpeg", quality);
    return { b64: dataUrl.split(",")[1] || "", w, h };
  }

  function sendLiveFrame() {
    if (!st.live || !st.stream) return;
    const now = Date.now();
    // Guard against dropped responses so mobile never stalls permanently.
    if (st.inFlight && now - st.lastSentAt < 4000) return;

    const snap = captureBase64(512, 0.72);
    if (!snap || !snap.b64) {
      clearLoop();
      st.timerId = setTimeout(sendLiveFrame, 300);
      return;
    }

    st.inFlight = true;
    st.lastSentAt = now;
    setTriggerValue("frame", {
      kind: "live",
      image_b64: snap.b64,
      facing: `Kamera ${facingShort(st.facing)}`,
      width: snap.w,
      height: snap.h,
      ts: now,
    });
  }

  function scheduleNextFrame(delayMs = 120) {
    clearLoop();
    if (!st.live) return;
    st.timerId = setTimeout(sendLiveFrame, delayMs);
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

  async function startLive(useDeviceCycle = false) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      metaEl.textContent = "Browser tidak mendukung kamera.";
      return;
    }

    stopStream();
    metaEl.textContent = `Membuka Kamera ${facingShort(st.facing)}...`;

    const constraints =
      useDeviceCycle && st.devices.length > 1
        ? {
            video: {
              deviceId: { exact: st.devices[st.deviceIndex % st.devices.length].deviceId },
              width: { ideal: 960 },
              height: { ideal: 540 },
            },
            audio: false,
          }
        : {
            video: {
              facingMode: { ideal: st.facing },
              width: { ideal: 960 },
              height: { ideal: 540 },
            },
            audio: false,
          };

    try {
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      st.stream = stream;
      st.live = true;
      st.inFlight = false;
      videoEl.srcObject = stream;
      stageEl.hidden = false;
      updateButtons();
      await refreshDevices();
      metaEl.textContent = `LIVE | ${facingShort(st.facing)} | 0.0 FPS`;
      scheduleNextFrame(350);
    } catch (err) {
      stopStream();
      const name = (err && err.name) || "";
      if (name === "NotAllowedError") {
        metaEl.textContent = "Izin kamera ditolak browser.";
      } else if (name === "NotFoundError") {
        metaEl.textContent = "Kamera tidak ditemukan.";
      } else if (name === "NotReadableError") {
        metaEl.textContent = "Kamera sedang dipakai aplikasi lain.";
      } else {
        metaEl.textContent = `Gagal membuka kamera (${name || "error"}).`;
      }
    }
  }

  // Receive latest detection overlay from Python rerun without restarting video stream.
  if (data && data.ack_ts && data.ack_ts > st.lastAck) {
    st.lastAck = data.ack_ts;
    st.inFlight = false;
    const elapsed = Math.max(1, Date.now() - st.lastSentAt);
    const instFps = 1000 / elapsed;
    st.fps = st.fps === 0 ? instFps : st.fps * 0.7 + instFps * 0.3;
    if (st.live) {
      drawOverlay(data.overlay || []);
      metaEl.textContent = `LIVE | ${facingShort(st.facing)} | ${st.fps.toFixed(1)} FPS`;
      scheduleNextFrame(120);
    }
  }

  updateButtons();

  btnLive.onclick = () => {
    if (st.live) {
      stopStream();
      metaEl.textContent = `Siaga | ${facingShort(st.facing)}`;
    } else {
      startLive(false);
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
    updateButtons();
    if (st.live) {
      await startLive(cycleByDevice);
    } else {
      metaEl.textContent = `Siaga | ${facingShort(st.facing)}`;
    }
  };

  btnSnap.onclick = () => {
    const snap = captureBase64(1280, 0.92);
    if (!snap || !snap.b64) return;
    stopStream();
    metaEl.textContent = `Foto diambil (${facingShort(st.facing)})`;
    setTriggerValue("frame", {
      kind: "snapshot",
      image_b64: snap.b64,
      facing: `Kamera ${facingShort(st.facing)}`,
      width: snap.w,
      height: snap.h,
      ts: Date.now(),
    });
  };

  return () => {
    stopStream();
  };
}
"""


@st.cache_resource
def _get_live_browser_camera_component():
    return st.components.v2.component(
        "road_live_browser_camera",
        html=_CAMERA_HTML,
        css=_CAMERA_CSS,
        js=_CAMERA_JS,
        isolate_styles=True,
    )


def build_overlay_payload(
    detections: list[dict[str, Any]],
    frame_w: int,
    frame_h: int,
    shape_mode: str,
) -> list[dict[str, Any]]:
    """Serialize normalized [0..1] polygons or boxes so the canvas aligns on any phone aspect ratio."""
    safe_w = max(int(frame_w), 1)
    safe_h = max(int(frame_h), 1)
    use_poly = shape_mode == "Bentuk Organik"
    payload: list[dict[str, Any]] = []

    for det in detections:
        cls_name = det["class_name"]
        color = CLASS_HEX_COLORS.get(cls_name, "#0F5C5E")
        label = f"{cls_name} {det['confidence']:.2f}"
        polys_raw = det.get("mask_polygons") if use_poly else None

        if polys_raw:
            norm_polys = []
            for poly in polys_raw:
                pts = np.asarray(poly, dtype=np.float32)
                if len(pts) < 3:
                    continue
                norm_polys.append(
                    [[round(float(x / safe_w), 4), round(float(y / safe_h), 4)] for x, y in pts]
                )
            if norm_polys:
                payload.append({"mode": "poly", "polys": norm_polys, "color": color, "label": label})
                continue

        x1, y1, x2, y2 = det["bbox"]
        payload.append(
            {
                "mode": "bbox",
                "bbox": [
                    round(x1 / safe_w, 4),
                    round(y1 / safe_h, 4),
                    round(x2 / safe_w, 4),
                    round(y2 / safe_h, 4),
                ],
                "color": color,
                "label": label,
            }
        )
    return payload


def render_live_browser_camera(
    *,
    key: str,
    theme_mode: str = "Terang",
    overlay: list[dict[str, Any]] | None = None,
    ack_ts: int = 0,
) -> dict[str, Any] | None:
    """Render real-time un-mirrored front/back mobile camera and return decoded frame payload."""
    component = _get_live_browser_camera_component()
    result = component(
        data={
            "theme": theme_mode,
            "overlay": overlay or [],
            "ack_ts": int(ack_ts),
        },
        key=key,
        on_frame_change=lambda: None,
    )
    payload: Any = getattr(result, "frame", None)
    if not isinstance(payload, dict) or not payload.get("image_b64"):
        return None
    try:
        jpeg_bytes = base64.b64decode(payload["image_b64"])
    except Exception:
        return None
    return {
        "kind": str(payload.get("kind", "live")),
        "bytes": jpeg_bytes,
        "facing": str(payload.get("facing", "Kamera Belakang")),
        "width": int(payload.get("width", 0)),
        "height": int(payload.get("height", 0)),
        "ts": int(payload.get("ts", 0)),
    }
