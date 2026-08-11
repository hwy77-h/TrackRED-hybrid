from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from medsam2_external_eval import _case_slug
from zerotune.external_datasets import read_manifest


MANIFEST = Path("manifests/camus_pilot10_hard3_all_classes.csv")
PRED_ROOT = Path(r"G:\MedSAM2-research\predictions_hard3_all_classes")
BASE_METHOD = "medsam2"


VARIANTS = {
    "medsam2_repair_myo_no_lv_overlap": {"remove_lv": True, "sdf_alpha": 0.0, "largest": False},
    "medsam2_repair_myo_sdf010": {"remove_lv": False, "sdf_alpha": 0.10, "largest": False},
    "medsam2_repair_myo_sdf015": {"remove_lv": False, "sdf_alpha": 0.15, "largest": False},
    "medsam2_repair_myo_sdf020": {"remove_lv": False, "sdf_alpha": 0.20, "largest": False},
    "medsam2_repair_myo_sdf025": {"remove_lv": False, "sdf_alpha": 0.25, "largest": False},
    "medsam2_repair_myo_sdf030": {"remove_lv": False, "sdf_alpha": 0.30, "largest": False},
    "medsam2_repair_myo_sdf050": {"remove_lv": False, "sdf_alpha": 0.50, "largest": False},
    "medsam2_repair_myo_close3": {"remove_lv": False, "sdf_alpha": 0.0, "largest": False, "close": True},
    "medsam2_repair_myo_close3_sdf010": {"remove_lv": False, "sdf_alpha": 0.10, "largest": False, "close": True},
    "medsam2_repair_myo_close3_sdf025": {"remove_lv": False, "sdf_alpha": 0.25, "largest": False, "close": True},
    "medsam2_repair_myo_lv_ring": {"remove_lv": False, "sdf_alpha": 0.0, "largest": False, "ring_weight": 1.0},
    "medsam2_repair_myo_lv_ring025": {"remove_lv": False, "sdf_alpha": 0.0, "largest": False, "ring_weight": 0.25},
    "medsam2_repair_myo_lv_ring050": {"remove_lv": False, "sdf_alpha": 0.0, "largest": False, "ring_weight": 0.50},
    "medsam2_repair_myo_lv_ring075": {"remove_lv": False, "sdf_alpha": 0.0, "largest": False, "ring_weight": 0.75},
    "medsam2_repair_myo_close3_lv_ring025": {"remove_lv": False, "sdf_alpha": 0.0, "largest": False, "close": True, "ring_weight": 0.25},
    "medsam2_repair_myo_sdf025_no_lv": {"remove_lv": True, "sdf_alpha": 0.25, "largest": False},
    "medsam2_repair_myo_sdf025_no_lv_lcc": {"remove_lv": True, "sdf_alpha": 0.25, "largest": True},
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
    inside = ndi.distance_transform_edt(mask)
    outside = ndi.distance_transform_edt(~mask)
    return inside - outside


def largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ndi.label(mask > 0)
    if count <= 1:
        return (mask > 0).astype(np.uint8)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return (labels == int(np.argmax(sizes))).astype(np.uint8)


def lv_ring_with_area(lv_mask: np.ndarray, target_area: int, max_radius: int = 32) -> np.ndarray:
    lv_mask = lv_mask > 0
    if int(lv_mask.sum()) == 0 or target_area <= 0:
        return np.zeros_like(lv_mask, dtype=np.uint8)
    best_ring = np.zeros_like(lv_mask, dtype=bool)
    best_error = float("inf")
    structure = ndi.generate_binary_structure(2, 1)
    for radius in range(1, max_radius + 1):
        dilated = ndi.binary_dilation(lv_mask, structure=structure, iterations=radius)
        ring = np.logical_and(dilated, ~lv_mask)
        error = abs(int(ring.sum()) - target_area)
        if error < best_error:
            best_error = error
            best_ring = ring
    return best_ring.astype(np.uint8)


def repair_myocardium(myo: np.ndarray, lv: np.ndarray, *, remove_lv: bool, sdf_alpha: float, largest: bool, close: bool = False, ring_weight: float = 0.0) -> np.ndarray:
    out = np.zeros_like(myo, dtype=np.uint8)
    prev_sdf: np.ndarray | None = None
    for frame_idx in range(myo.shape[0]):
        mask = (myo[frame_idx] > 0).astype(np.uint8)
        if close:
            mask = ndi.binary_closing(mask > 0, structure=np.ones((3, 3), dtype=bool)).astype(np.uint8)
        if ring_weight > 0:
            ring = lv_ring_with_area(lv[frame_idx], int(mask.sum()))
            if ring_weight >= 1.0:
                mask = ring
            else:
                mask = ((1.0 - ring_weight) * signed_distance(mask) + ring_weight * signed_distance(ring) > 0).astype(np.uint8)
        if remove_lv:
            mask = np.logical_and(mask, lv[frame_idx] == 0).astype(np.uint8)
        if sdf_alpha > 0 and prev_sdf is not None:
            current = signed_distance(mask)
            mask = ((1.0 - sdf_alpha) * current + sdf_alpha * prev_sdf > 0).astype(np.uint8)
            if remove_lv:
                mask = np.logical_and(mask, lv[frame_idx] == 0).astype(np.uint8)
        if largest:
            mask = largest_component(mask)
        out[frame_idx] = mask
        prev_sdf = signed_distance(mask)
    return out


def main() -> None:
    cases = read_manifest(MANIFEST, require_files=True)
    by_video: dict[tuple[str, str, str], dict[str, object]] = {}
    for case in cases:
        by_video.setdefault((case.dataset, case.patient_id, case.video_id), {})[case.object_class] = case

    rows = []
    for variant, cfg in VARIANTS.items():
        for case in cases:
            if case.object_class != "myocardium":
                save_masks(variant, case, load_masks(BASE_METHOD, case))
                continue
            siblings = by_video[(case.dataset, case.patient_id, case.video_id)]
            lv_case = siblings.get("lv")
            if lv_case is None:
                save_masks(variant, case, load_masks(BASE_METHOD, case))
                continue
            myo = load_masks(BASE_METHOD, case)
            lv = load_masks(BASE_METHOD, lv_case)
            repaired = repair_myocardium(myo, lv, **cfg)
            save_masks(variant, case, repaired)
            changed = np.mean(repaired != myo)
            overlap_before = np.mean(np.logical_and(myo > 0, lv > 0))
            overlap_after = np.mean(np.logical_and(repaired > 0, lv > 0))
            rows.append({
                "variant": variant,
                "patient_id": case.patient_id,
                "video_id": case.video_id,
                "object_class": case.object_class,
                "changed_voxel_rate": float(changed),
                "overlap_before_rate": float(overlap_before),
                "overlap_after_rate": float(overlap_after),
            })

    report = Path("reports/camus_myocardium_repair_generation.csv")
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"SUMMARY generated_variants={len(VARIANTS)} report={report}")


if __name__ == "__main__":
    main()

