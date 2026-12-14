from __future__ import annotations

from typing import Any, Iterable

CLASS_NAMES: dict[int, str] = {
    0: "Pothole",
    1: "Crack",
    2: "Manhole",
}

CLASS_WEIGHTS: dict[str, float] = {
    "Pothole": 3.0,
    "Crack": 1.0,
    "Manhole": 0.0,
}

DAMAGE_CLASSES: tuple[str, ...] = ("Pothole", "Crack")
INFRA_CLASSES: tuple[str, ...] = ("Manhole",)

SEVERITY_RULES: list[dict[str, Any]] = [
    {
        "status": "Baik",
        "min_score": 0.0,
        "max_score": 0.0,
        "variant": "good",
        "pin_color": "green",
        "recommendation": "Tidak ditemukan kerusakan permukaan. Lanjutkan pemantauan berkala.",
    },
    {
        "status": "Ringan",
        "min_score": 0.1,
        "max_score": 30.0,
        "variant": "minor",
        "pin_color": "green",
        "recommendation": "Jadwalkan penambalan ringan atau sealing retakan pada pemeliharaan rutin.",
    },
    {
        "status": "Sedang",
        "min_score": 30.1,
        "max_score": 65.0,
        "variant": "moderate",
        "pin_color": "orange",
        "recommendation": "Masukkan ruas ke prioritas perbaikan menengah sebelum kerusakan meluas.",
    },
    {
        "status": "Parah",
        "min_score": 65.1,
        "max_score": 100.0,
        "variant": "severe",
        "pin_color": "red",
        "recommendation": "Perlu penanganan segera karena berisiko mengganggu keselamatan lalu lintas.",
    },
]


def normalize_class_name(class_id: int | None, raw_name: str | None = None) -> str:
    if class_id in CLASS_NAMES:
        return CLASS_NAMES[class_id]
    cleaned = (raw_name or "").strip().lower()
    if cleaned == "pothole":
        return "Pothole"
    if cleaned == "crack":
        return "Crack"
    if cleaned == "manhole":
        return "Manhole"
    return raw_name.title() if raw_name else f"Class {class_id}"


def classify_severity(score: float) -> dict[str, Any]:
    if score <= 0.0:
        return SEVERITY_RULES[0]
    if score <= 30.0:
        return SEVERITY_RULES[1]
    if score <= 65.0:
        return SEVERITY_RULES[2]
    return SEVERITY_RULES[3]


def calculate_severity(detections: Iterable[dict[str, Any]], frame_area: int = 1) -> dict[str, Any]:
    """Calculate road damage KPIs and 0-100 severity score.

    Manhole detections carry weight 0 and are excluded from total damage.
    """
    safe_frame_area = max(int(frame_area), 1)
    pothole_count = 0
    crack_count = 0
    manhole_count = 0
    weighted_count = 0.0
    weighted_area_ratio = 0.0
    damage_area_ratio = 0.0

    for det in detections:
        cls_name = det.get("class_name", "")
        if "area_ratio" in det and det["area_ratio"] is not None:
            area_ratio = max(0.0, float(det["area_ratio"]))
        else:
            box_area = max(0.0, float(det.get("box_area", 0.0)))
            area_ratio = box_area / safe_frame_area

        if cls_name == "Pothole":
            pothole_count += 1
        elif cls_name == "Crack":
            crack_count += 1
        elif cls_name == "Manhole":
            manhole_count += 1

        weight = CLASS_WEIGHTS.get(cls_name, 0.0)
        if weight > 0.0:
            weighted_count += weight
            weighted_area_ratio += weight * min(area_ratio, 1.0)
            damage_area_ratio += min(area_ratio, 1.0)

    total_damage = pothole_count + crack_count
    capped_damage_area = min(damage_area_ratio, 1.0)

    if total_damage == 0:
        score = 0.0
    else:
        count_component = min(55.0, weighted_count * 7.5)
        area_component = min(45.0, (min(weighted_area_ratio, 3.0) ** 0.65) * 145.0)
        score = round(min(100.0, max(1.0, count_component + area_component)), 1)

    rule = classify_severity(score)
    return {
        "total_damage": total_damage,
        "pothole_count": pothole_count,
        "crack_count": crack_count,
        "manhole_count": manhole_count,
        "weighted_count": round(weighted_count, 2),
        "damage_area_pct": round(capped_damage_area * 100.0, 2),
        "severity_score": score,
        "status": rule["status"],
        "variant": rule["variant"],
        "pin_color": rule["pin_color"],
        "recommendation": rule["recommendation"],
    }
