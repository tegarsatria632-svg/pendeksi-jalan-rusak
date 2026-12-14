from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import streamlit as st
from PIL import ExifTags, Image
from ultralytics import SAM, YOLO

from utils.severity import calculate_severity, normalize_class_name

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best.pt"
DEFAULT_SAM_PATH = Path(__file__).resolve().parent.parent / "models" / "mobile_sam.pt"

# Distinct OpenCV BGR colors per class: red Pothole, orange Crack, blue Manhole.
CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "Pothole": (40, 40, 220),
    "Crack": (22, 130, 235),
    "Manhole": (216, 114, 29),
}


@st.cache_resource(show_spinner=False)
def load_yolo_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> YOLO:
    resolved = Path(model_path)
    if not resolved.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan di '{resolved}'. Pastikan file best.pt berada di folder models/."
        )
    return YOLO(str(resolved))


@st.cache_resource(show_spinner=False)
def load_sam_model(sam_path: str | Path = DEFAULT_SAM_PATH) -> SAM | None:
    """Load cached MobileSAM for photo-level organic mask refinement without retraining YOLO."""
    try:
        resolved = Path(sam_path)
        return SAM(str(resolved))
    except Exception:
        return None


def _ratio_to_float(value: Any) -> float:
    if isinstance(value, tuple) and len(value) == 2 and value[1]:
        return float(value[0]) / float(value[1])
    return float(value)


def _dms_to_decimal(dms: Any, ref: str) -> float:
    degrees = _ratio_to_float(dms[0])
    minutes = _ratio_to_float(dms[1])
    seconds = _ratio_to_float(dms[2])
    decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
    if ref in ("S", "W"):
        decimal = -decimal
    return round(decimal, 6)


def extract_gps_from_image(image_bytes: bytes) -> tuple[float, float] | None:
    """Return (lat, lon) from image EXIF GPS tags when present."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return None

            gps_raw = None
            if hasattr(exif, "get_ifd"):
                gps_raw = exif.get_ifd(0x8825)
            if not gps_raw:
                gps_tag = next((k for k, v in ExifTags.TAGS.items() if v == "GPSInfo"), None)
                if gps_tag is not None:
                    gps_raw = exif.get(gps_tag)
            if not isinstance(gps_raw, dict) or not gps_raw:
                return None

            gps_data = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_raw.items()}
            lat_dms = gps_data.get("GPSLatitude")
            lat_ref = gps_data.get("GPSLatitudeRef")
            lon_dms = gps_data.get("GPSLongitude")
            lon_ref = gps_data.get("GPSLongitudeRef")
            if not (lat_dms and lat_ref and lon_dms and lon_ref):
                return None

            lat = _dms_to_decimal(lat_dms, str(lat_ref))
            lon = _dms_to_decimal(lon_dms, str(lon_ref))
            if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
                return (lat, lon)
    except Exception:
        return None
    return None


def decode_uploaded_image(image_bytes: bytes) -> np.ndarray:
    """Decode raw uploaded image bytes to an OpenCV BGR array."""
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if decoded is None:
        with Image.open(io.BytesIO(image_bytes)) as pil_img:
            rgb = np.array(pil_img.convert("RGB"))
            decoded = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return decoded


def _mask_to_polygons(mask_u8: np.ndarray, offset_x: int = 0, offset_y: int = 0) -> tuple[list[np.ndarray], int]:
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[np.ndarray] = []
    pixel_area = int(cv2.countNonZero(mask_u8))
    for cnt in contours:
        if len(cnt) < 3 or cv2.contourArea(cnt) < 12.0:
            continue
        eps = 0.004 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True) if eps > 0 else cnt
        pts = approx.reshape(-1, 2).astype(np.int32)
        if offset_x or offset_y:
            pts[:, 0] += offset_x
            pts[:, 1] += offset_y
        if len(pts) >= 3:
            polygons.append(pts)
    return polygons, pixel_area


def _extract_opencv_contour(
    image_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    class_name: str,
) -> tuple[list[np.ndarray], int]:
    """Fast class-aware ROI contour refinement for video and live webcam frames."""
    h_img, w_img = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, w_img - 1))
    y1 = max(0, min(y1, h_img - 1))
    x2 = max(x1 + 1, min(x2, w_img))
    y2 = max(y1 + 1, min(y2, h_img))

    roi = image_bgr[y1:y2, x1:x2]
    roi_h, roi_w = roi.shape[:2]
    roi_area = max(roi_h * roi_w, 1)
    if roi_h < 8 or roi_w < 8:
        rect_poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
        return [rect_poly], roi_area

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

    if class_name == "Crack":
        # Black-hat emphasizes thin dark linear fissures on uneven asphalt lighting.
        k_size = max(7, min(19, (min(roi_w, roi_h) // 6) | 1))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        blackhat = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, kernel)
        thresh_val = max(14, int(np.percentile(blackhat, 84)))
        _, mask = cv2.threshold(blackhat, thresh_val, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
        mask = cv2.dilate(mask, np.ones((2, 2), np.uint8), iterations=1)
    elif class_name == "Manhole":
        # Utility covers are predominantly circular/elliptical; fit smooth ellipse if edge contour is noisy.
        _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
        polys, area = _mask_to_polygons(mask, x1, y1)
        if polys and 0.18 * roi_area <= area <= 0.92 * roi_area:
            return polys, area
        center = (x1 + roi_w // 2, y1 + roi_h // 2)
        axes = (max(roi_w // 2 - 2, 3), max(roi_h // 2 - 2, 3))
        ell_pts = cv2.ellipse2Poly(center, axes, 0, 0, 360, 10).astype(np.int32)
        return [ell_pts], int(round(np.pi * axes[0] * axes[1]))
    else:
        # Pothole cavities tend to sit darker/rougher near the center of the YOLO ROI.
        _, otsu_inv = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        block = max(11, (min(roi_w, roi_h) // 3) | 1)
        adapt = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 5
        )
        mask = cv2.bitwise_or(otsu_inv, adapt)
        # Attenuate extreme border noise with an elliptical prior inside the YOLO box.
        prior = np.zeros((roi_h, roi_w), dtype=np.uint8)
        cv2.ellipse(
            prior,
            (roi_w // 2, roi_h // 2),
            (max(int(roi_w * 0.48), 2), max(int(roi_h * 0.48), 2)),
            0,
            0,
            360,
            255,
            -1,
        )
        mask = cv2.bitwise_and(mask, prior)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    polys, area = _mask_to_polygons(mask, x1, y1)
    min_ratio = 0.015 if class_name == "Crack" else 0.05
    if polys and area >= min_ratio * roi_area:
        return polys, area

    # Safe fallback to inscribed ellipse so organic mode never draws a bare box on low-contrast frames.
    center = (x1 + roi_w // 2, y1 + roi_h // 2)
    axes = (max(int(roi_w * 0.45), 3), max(int(roi_h * 0.45), 3))
    ell_pts = cv2.ellipse2Poly(center, axes, 0, 0, 360, 12).astype(np.int32)
    return [ell_pts], int(round(np.pi * axes[0] * axes[1]))


def _refine_with_mobilesam(
    sam_model: SAM,
    image_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    frame_area: int,
) -> None:
    """Batch all YOLO bounding boxes into one MobileSAM pass to extract organic polygons."""
    if not detections:
        return

    bboxes = [list(det["bbox"]) for det in detections]
    results = sam_model.predict(image_bgr, bboxes=bboxes, verbose=False)
    if not results or results[0].masks is None:
        return

    masks_tensor = results[0].masks.data
    h_img, w_img = image_bgr.shape[:2]

    for idx, det in enumerate(detections):
        if idx >= len(masks_tensor):
            break
        raw_mask = masks_tensor[idx].cpu().numpy()
        if raw_mask.shape[0] != h_img or raw_mask.shape[1] != w_img:
            raw_mask = cv2.resize(raw_mask.astype(np.float32), (w_img, h_img), interpolation=cv2.INTER_NEAREST)
        mask_u8 = (raw_mask > 0.5).astype(np.uint8) * 255
        polys, mask_area = _mask_to_polygons(mask_u8)

        # Keep SAM mask only when it represents a plausible object inside the frame.
        if polys and mask_area >= max(24, int(det["box_area"] * 0.02)):
            det["mask_polygons"] = polys
            det["mask_area"] = mask_area
            det["area_ratio"] = round(float(mask_area / max(frame_area, 1)), 6)
            det["shape_source"] = "MobileSAM"


def _parse_boxes(result: Any, frame_area: int, allowed_set: set[str]) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return detections

    names_map = result.names or {}
    xyxy_list = boxes.xyxy.cpu().numpy()
    conf_list = boxes.conf.cpu().numpy()
    cls_list = boxes.cls.cpu().numpy().astype(int)
    track_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
    native_masks = result.masks if getattr(result, "masks", None) is not None else None

    for idx, (coords, conf, cls_id) in enumerate(zip(xyxy_list, conf_list, cls_list)):
        raw_name = names_map.get(int(cls_id), "")
        cls_name = normalize_class_name(int(cls_id), raw_name)
        if cls_name not in allowed_set:
            continue

        x1, y1, x2, y2 = [int(round(v)) for v in coords]
        box_w = max(x2 - x1, 0)
        box_h = max(y2 - y1, 0)
        box_area = box_w * box_h
        area_ratio = box_area / max(frame_area, 1)

        mask_polygons: list[np.ndarray] | None = None
        mask_area: int | None = None
        shape_source = "BBox"

        # Automatically use native segmentation masks when best.pt is a yolo11-seg model.
        if native_masks is not None and idx < len(native_masks.xy):
            poly = native_masks.xy[idx]
            if len(poly) >= 3:
                mask_polygons = [np.round(poly).astype(np.int32)]
                if native_masks.data is not None and idx < len(native_masks.data):
                    mask_area = int(native_masks.data[idx].sum().item())
                else:
                    mask_area = int(round(cv2.contourArea(mask_polygons[0])))
                if mask_area > 0:
                    area_ratio = mask_area / max(frame_area, 1)
                shape_source = "YOLO-Seg"

        detections.append(
            {
                "class_id": int(cls_id),
                "class_name": cls_name,
                "confidence": round(float(conf), 4),
                "bbox": (x1, y1, x2, y2),
                "box_area": box_area,
                "mask_area": mask_area,
                "area_ratio": round(float(area_ratio), 6),
                "mask_polygons": mask_polygons,
                "shape_source": shape_source,
                "track_id": int(track_ids[idx]) if track_ids is not None else None,
            }
        )
    return detections


def _attach_organic_shapes(
    image_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    frame_area: int,
    *,
    use_sam: bool = False,
) -> None:
    if not detections:
        return

    needs_refinement = [d for d in detections if not d.get("mask_polygons")]
    if not needs_refinement:
        return

    if use_sam:
        sam_model = load_sam_model(DEFAULT_SAM_PATH)
        if sam_model is not None:
            try:
                _refine_with_mobilesam(sam_model, image_bgr, needs_refinement, frame_area)
            except Exception:
                pass

    # Fill any remaining unmasked detections using fast OpenCV class-aware contour extraction.
    for det in needs_refinement:
        if det.get("mask_polygons"):
            continue
        polys, area_px = _extract_opencv_contour(image_bgr, det["bbox"], det["class_name"])
        det["mask_polygons"] = polys
        det["mask_area"] = area_px
        det["area_ratio"] = round(float(area_px / max(frame_area, 1)), 6)
        det["shape_source"] = "Kontur OpenCV"


def draw_detections(
    image_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    shape_mode: str = "Bentuk Organik",
) -> np.ndarray:
    annotated = image_bgr.copy()
    if not detections:
        return annotated

    height, width = annotated.shape[:2]
    scale_base = max(min(width, height) / 720.0, 0.75)
    thickness = max(2, int(round(2.2 * scale_base)))
    font_scale = max(0.5, min(0.85, 0.55 * scale_base))
    text_thickness = max(1, int(round(1.5 * scale_base)))

    use_organic = shape_mode == "Bentuk Organik"
    if use_organic:
        overlay = annotated.copy()
        has_fill = False
        for det in detections:
            polys = det.get("mask_polygons")
            if not polys:
                continue
            color = CLASS_COLORS_BGR.get(det["class_name"], (94, 107, 15))
            cv2.fillPoly(overlay, polys, color)
            has_fill = True
        if has_fill:
            cv2.addWeighted(overlay, 0.30, annotated, 0.70, 0, annotated)

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        cls_name = det["class_name"]
        conf = det["confidence"]
        track_id = det.get("track_id")
        color = CLASS_COLORS_BGR.get(cls_name, (94, 107, 15))
        polys = det.get("mask_polygons") if use_organic else None

        anchor_x, anchor_y = x1, y1
        if polys:
            cv2.polylines(annotated, polys, isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)
            all_pts = np.vstack(polys)
            top_idx = int(np.argmin(all_pts[:, 1]))
            anchor_x = int(all_pts[top_idx, 0])
            anchor_y = int(all_pts[top_idx, 1])
        else:
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)

        label = f"{cls_name} {conf:.2f}"
        if track_id is not None:
            label = f"#{track_id} {label}"

        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness
        )
        pad_x = 6
        pad_y = 4
        box_left = max(0, min(anchor_x, width - text_w - pad_x * 2 - 1))
        box_top = anchor_y - text_h - baseline - pad_y * 2 - 2
        if box_top < 0:
            box_top = min(height - text_h - baseline - pad_y * 2 - 1, anchor_y + 4)
        box_bottom = box_top + text_h + baseline + pad_y * 2
        box_right = min(width - 1, box_left + text_w + pad_x * 2)

        cv2.rectangle(annotated, (box_left, box_top), (box_right, box_bottom), color, -1)
        cv2.putText(
            annotated,
            label,
            (box_left + pad_x, box_bottom - baseline - pad_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            text_thickness,
            lineType=cv2.LINE_AA,
        )

    return annotated


def detect_image(
    model: YOLO,
    image_bgr: np.ndarray,
    conf_threshold: float = 0.35,
    allowed_classes: list[str] | None = None,
    shape_mode: str = "Bentuk Organik",
    use_sam: bool = True,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    allowed_set = set(allowed_classes) if allowed_classes is not None else {"Pothole", "Crack", "Manhole"}
    height, width = image_bgr.shape[:2]
    frame_area = max(height * width, 1)

    results = model.predict(image_bgr, conf=conf_threshold, verbose=False)
    detections = _parse_boxes(results[0], frame_area, allowed_set) if results else []
    if shape_mode == "Bentuk Organik":
        _attach_organic_shapes(image_bgr, detections, frame_area, use_sam=use_sam)

    annotated = draw_detections(image_bgr, detections, shape_mode=shape_mode)
    summary = calculate_severity(detections, frame_area=frame_area)
    return annotated, detections, summary


def detect_live_frame(
    model: YOLO,
    frame_bgr: np.ndarray,
    conf_threshold: float = 0.35,
    allowed_classes: list[str] | None = None,
    shape_mode: str = "Bentuk Organik",
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    # Live webcam stays fast using OpenCV contour refinement (never invokes heavy SAM per frame).
    return detect_image(
        model,
        frame_bgr,
        conf_threshold=conf_threshold,
        allowed_classes=allowed_classes,
        shape_mode=shape_mode,
        use_sam=False,
    )


def _create_browser_video_writer(
    width: int, height: int, fps: float
) -> tuple[cv2.VideoWriter, str, str]:
    """Prefer VP8/WebM because OpenCV's mp4v does not play in Chrome or Edge."""
    candidates = [
        (".webm", "VP80", "video/webm"),
        (".mp4", "avc1", "video/mp4"),
        (".mp4", "mp4v", "video/mp4"),
    ]
    safe_fps = fps if fps and 1.0 <= fps <= 120.0 else 25.0
    for ext, fourcc, mime in candidates:
        fd, out_path = tempfile.mkstemp(suffix=ext)
        os.close(fd)
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*fourcc), safe_fps, (width, height))
        if writer.isOpened():
            return writer, out_path, mime
        writer.release()
        if os.path.exists(out_path):
            os.remove(out_path)
    raise RuntimeError("Gagal membuat VideoWriter OpenCV untuk menyimpan video hasil deteksi.")


def process_video(
    model: YOLO,
    video_bytes: bytes,
    suffix: str = ".mp4",
    conf_threshold: float = 0.35,
    allowed_classes: list[str] | None = None,
    shape_mode: str = "Bentuk Organik",
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run ByteTrack inference on an uploaded video so each object counts once."""
    allowed_set = set(allowed_classes) if allowed_classes is not None else {"Pothole", "Crack", "Manhole"}

    fd_in, input_path = tempfile.mkstemp(suffix=suffix or ".mp4")
    os.close(fd_in)
    output_path = ""
    cap = None
    writer = None

    try:
        with open(input_path, "wb") as f:
            f.write(video_bytes)

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise RuntimeError("Video tidak dapat dibuka. Pastikan format file .mp4, .avi, atau .mov valid.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_area = max(width * height, 1)

        writer, output_path, mime = _create_browser_video_writer(width, height, fps)
        model.predictor = None

        unique_objects: dict[str, dict[str, Any]] = {}
        processed_frames = 0
        fallback_counter = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            processed_frames += 1
            results = model.track(
                frame,
                persist=True,
                conf=conf_threshold,
                tracker="bytetrack.yaml",
                verbose=False,
            )
            detections = _parse_boxes(results[0], frame_area, allowed_set) if results else []
            if shape_mode == "Bentuk Organik":
                _attach_organic_shapes(frame, detections, frame_area, use_sam=False)

            annotated = draw_detections(frame, detections, shape_mode=shape_mode)
            writer.write(annotated)

            for det in detections:
                if det["track_id"] is not None:
                    obj_key = f"{det['class_name']}_{det['track_id']}"
                else:
                    fallback_counter += 1
                    obj_key = f"{det['class_name']}_f{processed_frames}_{fallback_counter}"

                existing = unique_objects.get(obj_key)
                if existing is None:
                    unique_objects[obj_key] = {
                        "track_id": det["track_id"],
                        "class_name": det["class_name"],
                        "confidence": det["confidence"],
                        "area_ratio": det["area_ratio"],
                        "box_area": det["box_area"],
                        "shape_source": det.get("shape_source", "BBox"),
                        "first_frame": processed_frames,
                        "frames_seen": 1,
                    }
                else:
                    existing["confidence"] = max(existing["confidence"], det["confidence"])
                    existing["area_ratio"] = max(existing["area_ratio"], det["area_ratio"])
                    existing["box_area"] = max(existing["box_area"], det["box_area"])
                    existing["frames_seen"] += 1

            if progress_callback is not None:
                progress_callback(processed_frames, max(total_frames, processed_frames))

        cap.release()
        cap = None
        writer.release()
        writer = None

        with open(output_path, "rb") as out_f:
            output_bytes = out_f.read()

        unique_list = list(unique_objects.values())
        summary = calculate_severity(unique_list, frame_area=frame_area)
        duration_sec = round(processed_frames / fps, 1) if fps > 0 else 0.0

        return {
            "video_bytes": output_bytes,
            "video_mime": mime,
            "processed_frames": processed_frames,
            "fps": round(fps, 1),
            "duration_sec": duration_sec,
            "unique_detections": unique_list,
            "summary": summary,
        }
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if os.path.exists(input_path):
            try:
                os.remove(input_path)
            except OSError:
                pass
        if output_path and os.path.exists(output_path):
            try:
                os.remove(output_path)
            except OSError:
                pass
