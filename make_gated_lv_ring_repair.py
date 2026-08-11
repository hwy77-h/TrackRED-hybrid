from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from medsam2_external_eval import _case_slug
from zerotune.external_datasets import read_manifest


MANIFEST = Path("manifests/camus_pilot10_hard3_all_classes.csv")
PRED_ROOT = Path(r"G:\MedSAM2-research\predictions_hard3_all_classes")
EVENTS = PRED_ROOT / "hybrid_selective_memory075" / "gate_events.csv"
BASE_METHOD = "medsam2"
RING_METHOD = "medsam2_repair_myo_lv_ring050"


VARIANTS = {
    "medsam2_repair_myo_gated_ring050_a060_area106": {"anchor_iou_max": 0.60, "seed_area_ratio_min": 1.06},
    "medsam2_repair_myo_gated_ring050_a058_area106": {"anchor_iou_max": 0.58, "seed_area_ratio_min": 1.06},
    "medsam2_repair_myo_gated_ring050_a056_area108": {"anchor_iou_max": 0.56, "seed_area_ratio_min": 1.08},
    "medsam2_repair_myo_gated_ring050_a055_area109": {"anchor_iou_max": 0.55, "seed_area_ratio_min": 1.09},
}


def event_key(row: dict) -> tuple[str, str, str, str, int]:
    return (row["dataset"], row["patient_id"], row["video_id"], row["object_class"], int(row["frame_idx"]))


def read_events() -> dict[tuple[str, str, str, str, int], dict]:
    with EVENTS.open("r", encoding="utf-8-sig", newline="") as handle:
        return {event_key(row): row for row in csv.DictReader(handle)}


def load_masks(method: str, case) -> np.ndarray:
    with np.load(PRED_ROOT / method / _case_slug(case)) as data:
        return (data["masks"] > 0).astype(np.uint8)


def save_masks(method: str, case, masks: np.ndarray) -> None:
    path = PRED_ROOT / method / _case_slug(case)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, masks=(masks > 0).astype(np.uint8))


def to_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def should_replace(event: dict, cfg: dict) -> bool:
    return (
        event.get("gate_state") == "yellow"
        and "assistant_disagreement" in event.get("reason_codes", "")
        and to_float(event.get("anchor_iou", "1")) <= cfg["anchor_iou_max"]
        and to_float(event.get("seed_area_ratio", "0")) >= cfg["seed_area_ratio_min"]
    )


def main() -> None:
    cases = read_manifest(MANIFEST, require_files=True)
    events = read_events()
    rows = []
    for variant, cfg in VARIANTS.items():
        selected = 0
        for case in cases:
            base = load_masks(BASE_METHOD, case)
            if case.object_class != "myocardium":
                save_masks(variant, case, base)
                continue
            ring = load_masks(RING_METHOD, case)
            out = base.copy()
            for position, frame in enumerate(case.frames):
                event = events.get((case.dataset, case.patient_id, case.video_id, case.object_class, frame.frame_idx), {})
                if should_replace(event, cfg):
                    out[position] = ring[position]
                    selected += 1
                    rows.append({
                        "variant": variant,
                        "patient_id": case.patient_id,
                        "video_id": case.video_id,
                        "object_class": case.object_class,
                        "frame_idx": frame.frame_idx,
                        "anchor_iou": event.get("anchor_iou", ""),
                        "seed_area_ratio": event.get("seed_area_ratio", ""),
                    })
            save_masks(variant, case, out)
        print(f"SUMMARY generated {variant} selected_frames={selected}")

    report = Path("reports/camus_gated_lv_ring_selected_frames.csv")
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("w", encoding="utf-8", newline="") as handle:
        fields = list(rows[0].keys()) if rows else ["empty"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
