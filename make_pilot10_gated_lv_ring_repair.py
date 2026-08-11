from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from medsam2_external_eval import _case_slug
from zerotune.external_datasets import read_manifest


MANIFEST = Path("manifests/camus_pilot10_all_classes.csv")
PRED_ROOT = Path(r"G:\MedSAM2-research\predictions_pilot10")
EVENTS = PRED_ROOT / "medsam2_hybrid_full" / "gate_events.csv"
BASE_METHOD = "medsam2"
RING_METHOD = "medsam2_repair_myo_lv_ring050"


VARIANTS = {
    "medsam2_repair_myo_gated_ring050_anchor_only_a060": {"anchor_iou_max": 0.60, "seed_area_ratio_min": None},
    "medsam2_repair_myo_gated_ring050_area_only_106": {"anchor_iou_max": None, "seed_area_ratio_min": 1.06},
    "medsam2_repair_myo_gated_ring050_a060_area106": {"anchor_iou_max": 0.60, "seed_area_ratio_min": 1.06},
    "medsam2_repair_myo_gated_ring050_a058_area106": {"anchor_iou_max": 0.58, "seed_area_ratio_min": 1.06},
    "medsam2_repair_myo_gated_ring050_a056_area108": {"anchor_iou_max": 0.56, "seed_area_ratio_min": 1.08},
    "medsam2_repair_myo_gated_ring050_a055_area109": {"anchor_iou_max": 0.55, "seed_area_ratio_min": 1.09},
}


def load_masks(method: str, case) -> np.ndarray:
    with np.load(PRED_ROOT / method / _case_slug(case)) as data:
        return (data["masks"] > 0).astype(np.uint8)


def save_masks(method: str, case, masks: np.ndarray) -> None:
    path = PRED_ROOT / method / _case_slug(case)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, masks=(masks > 0).astype(np.uint8))


def signed_distance(mask: np.ndarray) -> np.ndarray:
    mask = mask > 0
    return ndi.distance_transform_edt(mask) - ndi.distance_transform_edt(~mask)


def lv_ring_with_area(lv_mask: np.ndarray, target_area: int, max_radius: int = 32) -> np.ndarray:
    lv_mask = lv_mask > 0
    if int(lv_mask.sum()) == 0 or target_area <= 0:
        return np.zeros_like(lv_mask, dtype=np.uint8)
    best_ring = np.zeros_like(lv_mask, dtype=bool)
    best_error = float("inf")
    structure = ndi.generate_binary_structure(2, 1)
    for radius in range(1, max_radius + 1):
        ring = np.logical_and(ndi.binary_dilation(lv_mask, structure=structure, iterations=radius), ~lv_mask)
        error = abs(int(ring.sum()) - target_area)
        if error < best_error:
            best_error = error
            best_ring = ring
    return best_ring.astype(np.uint8)


def make_ring050(myo: np.ndarray, lv: np.ndarray) -> np.ndarray:
    out = np.zeros_like(myo, dtype=np.uint8)
    for idx in range(myo.shape[0]):
        base = myo[idx] > 0
        ring = lv_ring_with_area(lv[idx], int(base.sum()))
        out[idx] = (0.5 * signed_distance(base) + 0.5 * signed_distance(ring) > 0).astype(np.uint8)
    return out


def read_events() -> dict[tuple[str, str, str, str, int], dict]:
    with EVENTS.open("r", encoding="utf-8-sig", newline="") as handle:
        return {
            (row["dataset"], row["patient_id"], row["video_id"], row["object_class"], int(row["frame_idx"])): row
            for row in csv.DictReader(handle)
        }


def to_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def should_replace(event: dict, cfg: dict) -> bool:
    anchor_iou_max = cfg["anchor_iou_max"]
    seed_area_ratio_min = cfg["seed_area_ratio_min"]
    return (
        event.get("gate_state") == "yellow"
        and "assistant_disagreement" in event.get("reason_codes", "")
        and (anchor_iou_max is None or to_float(event.get("anchor_iou", "1")) <= anchor_iou_max)
        and (seed_area_ratio_min is None or to_float(event.get("seed_area_ratio", "0")) >= seed_area_ratio_min)
    )


def main() -> None:
    cases = [case for case in read_manifest(MANIFEST, require_files=True) if case.split == "test" and case.object_class in ("lv", "myocardium")]
    by_video: dict[tuple[str, str, str], dict[str, object]] = {}
    for case in cases:
        by_video.setdefault((case.dataset, case.patient_id, case.video_id), {})[case.object_class] = case

    # Generate the reusable ring050 candidate first.
    ring_rows = []
    for case in cases:
        base = load_masks(BASE_METHOD, case)
        if case.object_class != "myocardium":
            save_masks(RING_METHOD, case, base)
            continue
        lv_case = by_video[(case.dataset, case.patient_id, case.video_id)].get("lv")
        if lv_case is None:
            save_masks(RING_METHOD, case, base)
            continue
        ring = make_ring050(base, load_masks(BASE_METHOD, lv_case))
        save_masks(RING_METHOD, case, ring)
        ring_rows.append({
            "patient_id": case.patient_id,
            "video_id": case.video_id,
            "changed_voxel_rate": float(np.mean(ring != base)),
        })

    events = read_events()
    selected_rows = []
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
                    selected_rows.append({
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

    report = Path("reports/camus_pilot10_gated_lv_ring_selected_frames.csv")
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("w", encoding="utf-8", newline="") as handle:
        fields = list(selected_rows[0].keys()) if selected_rows else ["empty"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected_rows)
    print(f"SUMMARY generated_ring_cases={len(ring_rows)} report={report}")


if __name__ == "__main__":
    main()

