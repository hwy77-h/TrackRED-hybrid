from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from zerotune.drift import GateConfig, TrackingState, classify_mask
from zerotune.io_utils import SPLITS, first_match, read_mha, write_prediction
from zerotune.mask_ops import clean_mask, iou, largest_component_ratio, mask_center
from zerotune.metrics import summarize_metrics
from zerotune.motion import local_tvl1_warp
from zerotune.pipeline import PipelineConfig


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = Path(r"G:\dataset")
DEFAULT_CACHED_DIR = PROJECT_ROOT / "outputs_labeled_eval_full_cuda"


def _write_debug_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "frame_idx",
        "decision",
        "gate_reason",
        "initial_gate_reason",
        "accepted_source",
        "area",
        "area_ratio",
        "prev_iou",
        "center_jump",
        "largest_component_ratio",
        "trusted_stable_override",
        "continuous_red_count",
        "consecutive_yellow_count",
        "consecutive_sam2_empty_red",
        "consecutive_absence_output",
        "raw_temporal_iou",
        "raw_prev_iou",
        "raw_prev_area_ratio",
        "raw_seed_area_ratio",
        "raw_prev_center_jump",
        "raw_relocation_eligible",
        "stable_update_admitted",
        "stable_update_reason",
        "stable_history_size",
        "lost_mode",
        "update_stable_stats",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _run_regate(
    frames: np.ndarray,
    sam2_masks: np.ndarray,
    first_mask: np.ndarray,
    scanned_region: str,
    args,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    cfg = PipelineConfig(
        sam2_root=PROJECT_ROOT,
        checkpoint=PROJECT_ROOT / "dummy.pt",
        min_component_area=args.min_component_area,
        roi_padding=args.roi_padding,
        motion_method=args.motion_method,
        coldstart_frames=args.coldstart_frames,
        hybrid_frames=args.hybrid_frames,
        rolling_window=args.rolling_window,
        max_continuous_red=args.max_continuous_red,
        trusted_iou_min=args.trusted_iou_min,
        trusted_area_min=args.trusted_area_min,
        trusted_area_max=args.trusted_area_max,
        trusted_component_ratio_min=args.trusted_component_ratio_min,
        collapse_area_min=args.collapse_area_min,
        collapse_iou_max=args.collapse_iou_max,
    )
    gate_config = GateConfig(
        coldstart_frames=cfg.coldstart_frames,
        hybrid_frames=cfg.hybrid_frames,
        rolling_window=cfg.rolling_window,
        max_continuous_red=cfg.max_continuous_red,
        trusted_iou_min=cfg.trusted_iou_min,
        trusted_area_min=cfg.trusted_area_min,
        trusted_area_max=cfg.trusted_area_max,
        trusted_component_ratio_min=cfg.trusted_component_ratio_min,
        collapse_area_min=cfg.collapse_area_min,
        collapse_iou_max=cfg.collapse_iou_max,
    )

    total_frames = sam2_masks.shape[2]
    output = np.zeros_like(sam2_masks, dtype=np.uint8)
    motion = np.zeros_like(sam2_masks, dtype=np.uint8)
    first_clean = clean_mask(first_mask, min_component_area=args.min_component_area)
    if first_clean.sum() == 0:
        first_clean = (first_mask > 0).astype(np.uint8)
    output[:, :, 0] = first_clean
    state = TrackingState.from_first_mask(first_clean)
    rows = [
        {
            "frame_idx": 0,
            "decision": "green",
            "gate_reason": "seed",
            "initial_gate_reason": "seed",
            "accepted_source": "first_mask",
            "area": int(first_clean.sum()),
            "area_ratio": 1.0,
            "prev_iou": 1.0,
            "center_jump": 0.0,
            "largest_component_ratio": 1.0,
            "trusted_stable_override": False,
            "continuous_red_count": 0,
            "consecutive_yellow_count": 0,
            "stable_history_size": 1,
            "lost_mode": False,
            "update_stable_stats": True,
        }
    ]
    consecutive_yellow = 0
    consecutive_sam2_empty_red = 0
    consecutive_absence_output = 0
    seed_center = mask_center(first_clean)

    for frame_idx in range(1, total_frames):
        sam2_mask = clean_mask(sam2_masks[:, :, frame_idx], min_component_area=args.min_component_area)
        stats = classify_mask(sam2_mask, state, gate_config, frame_idx=frame_idx)
        decision = stats["decision"]
        initial_reason = stats.get("gate_reason", "")
        raw_prev_iou_debug = ""
        raw_prev_area_ratio_debug = ""
        raw_seed_area_ratio_debug = ""
        raw_prev_center_jump_debug = ""
        raw_relocation_eligible = False
        stable_update_admitted = False
        stable_update_reason = ""
        accepted = sam2_mask
        accepted_source = "sam2"
        update_stable = decision == "green"

        if decision == "green":
            consecutive_yellow = 0
            consecutive_sam2_empty_red = 0
        elif decision == "yellow":
            consecutive_yellow += 1
            consecutive_sam2_empty_red = 0
            accepted_source = "sam2_yellow"
            update_stable = consecutive_yellow >= args.yellow_stable_after
        else:
            consecutive_yellow = 0
            accepted_source = "motion_fallback"
            sam2_is_empty = int(sam2_mask.sum()) == 0
            if sam2_is_empty:
                consecutive_sam2_empty_red += 1
            else:
                consecutive_sam2_empty_red = 0
            sam2_empty_or_tiny = int(sam2_mask.sum()) < max(args.min_component_area, int(args.empty_seed_fraction * state.seed_area))
            entering_lost = state.continuous_red_count + 1 > args.max_continuous_red
            previous_area = int((state.previous_mask > 0).sum())
            previous_center = mask_center(state.previous_mask)
            raw_center = mask_center(sam2_mask)
            raw_prev_iou = iou(sam2_mask, state.previous_mask)
            raw_prev_iou_debug = raw_prev_iou
            prev_sam2_mask = clean_mask(sam2_masks[:, :, frame_idx - 1], min_component_area=args.min_component_area)
            raw_temporal_iou = iou(sam2_mask, prev_sam2_mask)
            raw_prev_area_ratio = int(sam2_mask.sum()) / max(1, previous_area)
            raw_prev_area_ratio_debug = raw_prev_area_ratio
            raw_seed_area_ratio = int(sam2_mask.sum()) / max(1, state.seed_area)
            raw_seed_area_ratio_debug = raw_seed_area_ratio
            raw_prev_center_jump = (
                float("inf")
                if previous_center is None or raw_center is None
                else float(np.linalg.norm(raw_center - previous_center))
            )
            raw_prev_center_jump_debug = raw_prev_center_jump
            raw_seed_center_jump = (
                float("inf")
                if seed_center is None or raw_center is None
                else float(np.linalg.norm(raw_center - seed_center))
            )
            raw_reacquire = (
                args.red_sam2_reacquire
                and not sam2_empty_or_tiny
                and raw_prev_iou >= args.red_reacquire_prev_iou_min
                and args.red_reacquire_prev_area_min <= raw_prev_area_ratio <= args.red_reacquire_prev_area_max
                and args.red_reacquire_seed_area_min <= raw_seed_area_ratio <= args.red_reacquire_seed_area_max
                and raw_prev_center_jump <= args.red_reacquire_center_max
                and largest_component_ratio(sam2_mask) >= args.red_reacquire_component_min
            )
            if raw_reacquire:
                accepted = sam2_mask
                accepted_source = "sam2_red_reacquire"
                update_stable = True
            elif (
                args.raw_relocation_rescue
                and state.continuous_red_count + 1 >= args.raw_relocation_min_red
                and not sam2_empty_or_tiny
                and args.raw_relocation_prev_iou_min <= raw_prev_iou <= args.raw_relocation_prev_iou_max
                and raw_temporal_iou >= args.raw_relocation_temporal_iou_min
                and args.raw_relocation_area_min <= raw_seed_area_ratio <= args.raw_relocation_area_max
                and raw_prev_center_jump >= args.raw_relocation_center_min
                and largest_component_ratio(sam2_mask) >= args.raw_relocation_component_min
                and not (
                    str(scanned_region).lower() == "thorax"
                    and (
                        consecutive_absence_output > 0
                        or raw_seed_area_ratio < args.raw_relocation_thorax_area_min
                        or state.continuous_red_count + 1 < args.raw_relocation_thorax_min_red
                    )
                )
            ):
                raw_relocation_eligible = True
                accepted = sam2_mask
                accepted_source = "raw_relocation_rescue"
                update_stable = True
            elif (
                args.raw_persistence_rescue
                and state.continuous_red_count + 1 >= args.raw_persistence_min_red
                and not sam2_empty_or_tiny
                and raw_temporal_iou >= args.raw_persistence_iou_min
                and args.raw_persistence_area_min <= raw_seed_area_ratio <= args.raw_persistence_area_max
                and largest_component_ratio(sam2_mask) >= args.raw_persistence_component_min
            ):
                accepted = sam2_mask
                accepted_source = "raw_persistence_rescue"
                update_stable = True
            elif (
                args.thorax_reentry_after_absence
                and str(scanned_region).lower() == "thorax"
                and consecutive_absence_output >= args.reentry_min_absence_frames
                and not sam2_empty_or_tiny
                and args.reentry_seed_area_min <= raw_seed_area_ratio <= args.reentry_seed_area_max
                and raw_seed_center_jump <= args.reentry_seed_center_max
                and largest_component_ratio(sam2_mask) >= args.reentry_component_min
            ):
                accepted = sam2_mask
                accepted_source = "thorax_reentry_sam2"
                update_stable = True
            elif (
                args.thorax_empty_on_sam2_empty
                and str(scanned_region).lower() == "thorax"
                and consecutive_sam2_empty_red >= args.empty_consecutive_frames
            ):
                accepted = np.zeros_like(state.last_stable_mask, dtype=np.uint8)
                accepted_source = "thorax_sam2_empty"
            elif (
                args.thorax_empty_on_long_red_tiny
                and str(scanned_region).lower() == "thorax"
                and state.continuous_red_count + 1 >= args.long_red_empty_frames
                and raw_seed_area_ratio <= args.long_red_empty_seed_ratio
            ):
                accepted = np.zeros_like(state.last_stable_mask, dtype=np.uint8)
                accepted_source = "thorax_long_red_tiny"
            elif sam2_empty_or_tiny and args.empty_on_tiny_red:
                accepted = np.zeros_like(state.last_stable_mask, dtype=np.uint8)
                accepted_source = "empty_sam2_red"
            elif entering_lost and args.lost_mode == "empty":
                accepted = np.zeros_like(state.last_stable_mask, dtype=np.uint8)
                accepted_source = "lost_mode_empty"
            elif args.motion_method == "tvl1":
                roi_padding = args.roi_padding
                if state.continuous_red_count >= 2:
                    roi_padding = int(round(args.roi_padding * 1.75))
                accepted = local_tvl1_warp(
                    frames[:, :, frame_idx - 1],
                    frames[:, :, frame_idx],
                    state.last_stable_mask,
                    roi_padding=roi_padding,
                    min_component_area=args.min_component_area,
                )
                motion[:, :, frame_idx] = accepted
            else:
                accepted = state.last_stable_mask.copy()
                accepted_source = "last_stable"

            if accepted.sum() > 0 and accepted_source not in {
                "sam2_red_reacquire",
                "raw_persistence_rescue",
                "raw_relocation_rescue",
                "thorax_reentry_sam2",
                "empty_sam2_red",
                "lost_mode_empty",
            }:
                fallback_stats = classify_mask(accepted, state, gate_config, frame_idx=frame_idx)
                if fallback_stats["decision"] == "red" and args.red_fallback_reject_to_empty:
                    accepted = np.zeros_like(state.last_stable_mask, dtype=np.uint8)
                    accepted_source = "fallback_rejected_empty"
                elif fallback_stats["decision"] == "red":
                    accepted = state.last_stable_mask.copy()
                    accepted_source = "last_stable"

        accepted = clean_mask(accepted, min_component_area=args.min_component_area) if accepted.sum() > 0 else accepted
        output[:, :, frame_idx] = accepted.astype(np.uint8)
        final_stats = classify_mask(accepted, state, gate_config, frame_idx=frame_idx)

        if args.stable_update_admission and accepted_source == "sam2_red_reacquire":
            region_is_allowed = (
                not args.admission_nonthorax_only
                or str(scanned_region).lower() != "thorax"
            )
            seed_area_is_allowed = (
                raw_seed_area_ratio_debug != ""
                and args.admission_reacquire_seed_area_min
                <= raw_seed_area_ratio_debug
                <= args.admission_reacquire_seed_area_max
            )
            temporal_is_allowed = (
                raw_temporal_iou != ""
                and raw_temporal_iou >= args.admission_reacquire_temporal_iou_min
            )
            component_is_allowed = largest_component_ratio(accepted) >= args.admission_component_min
            stable_update_admitted = bool(
                update_stable
                and accepted.sum() > 0
                and region_is_allowed
                and seed_area_is_allowed
                and temporal_is_allowed
                and component_is_allowed
            )
            if stable_update_admitted:
                stable_update_reason = "admit_red_reacquire"
            else:
                failed = []
                if not region_is_allowed:
                    failed.append("region")
                if not seed_area_is_allowed:
                    failed.append("seed_area")
                if not temporal_is_allowed:
                    failed.append("temporal")
                if not component_is_allowed:
                    failed.append("component")
                stable_update_reason = "reject_red_reacquire:" + "|".join(failed)

        force_red_reacquire_update = (
            args.force_red_reacquire_stable
            and accepted_source == "sam2_red_reacquire"
            and (
                not args.force_red_reacquire_stable_nonthorax_only
                or str(scanned_region).lower() != "thorax"
            )
        )
        force_stable_update = (
            accepted_source == "raw_relocation_rescue"
            or force_red_reacquire_update
            or stable_update_admitted
        )
        if update_stable and accepted.sum() > 0 and (final_stats["decision"] != "red" or force_stable_update):
            state.update_stable(accepted, final_stats["center_jump"], rolling_window=gate_config.rolling_window)
            update_stable = True
            if not stable_update_reason:
                stable_update_reason = "standard_green_or_forced"
            stable_update_admitted = True
        else:
            if decision == "red":
                state.update_failure(accepted, gate_config)
            else:
                state.previous_mask = (accepted > 0).astype(np.uint8)
            update_stable = False

        if accepted_source in {"thorax_sam2_empty", "thorax_long_red_tiny", "lost_mode_empty", "empty_sam2_red"}:
            consecutive_absence_output += 1
        elif accepted.sum() > 0:
            consecutive_absence_output = 0

        final_stats.update(
            {
                "frame_idx": frame_idx,
                "decision": decision,
                "gate_reason": initial_reason,
                "initial_gate_reason": initial_reason,
                "accepted_source": accepted_source,
                "continuous_red_count": state.continuous_red_count,
                "consecutive_yellow_count": consecutive_yellow,
                "consecutive_sam2_empty_red": consecutive_sam2_empty_red,
                "consecutive_absence_output": consecutive_absence_output,
                "raw_temporal_iou": raw_temporal_iou if decision == "red" else "",
                "raw_prev_iou": raw_prev_iou_debug,
                "raw_prev_area_ratio": raw_prev_area_ratio_debug,
                "raw_seed_area_ratio": raw_seed_area_ratio_debug,
                "raw_prev_center_jump": raw_prev_center_jump_debug,
                "raw_relocation_eligible": raw_relocation_eligible,
                "stable_update_admitted": stable_update_admitted,
                "stable_update_reason": stable_update_reason,
                "stable_history_size": state.stable_history_size(),
                "lost_mode": state.lost_mode,
                "update_stable_stats": update_stable,
            }
        )
        rows.append(final_stats)

    return output.astype(np.uint8), motion.astype(np.uint8), rows


def _run_case(args, row: pd.Series) -> dict:
    split = str(row["split"])
    case = str(row["case"])
    case_dir = args.dataset_root / SPLITS[split] / case
    frames, frame_image = read_mha(first_match(case_dir / "images", ["*_frames.mha", "*.mha"]))
    first_mask, _ = read_mha(first_match(case_dir / "targets", ["*first_label*.mha"]))
    gt, _ = read_mha(first_match(case_dir / "targets", ["*labels.mha"]))
    sam2, _ = read_mha(args.cached_dir / split / case / "sam2_branch.mha")
    if first_mask.ndim == 3:
        first_mask = first_mask[:, :, 0]
    pred, motion, debug_rows = _run_regate(frames, sam2, first_mask, str(row.get("scanned_region", "")), args)

    out_dir = args.output_dir / split / case
    out_dir.mkdir(parents=True, exist_ok=True)
    write_prediction(out_dir / "prediction.mha", pred, frame_image)
    if args.save_intermediates:
        write_prediction(out_dir / "motion_fallback.mha", motion, frame_image)
    _write_debug_csv(out_dir / "fusion_debug.csv", debug_rows)
    metrics = summarize_metrics(pred, gt)
    decisions = [item.get("decision") for item in debug_rows]
    metrics.update(
        {
            "split": split,
            "case": case,
            "frame_rate": row.get("frame_rate", ""),
            "magnetic_field_strength": row.get("magnetic_field_strength", ""),
            "scanned_region": row.get("scanned_region", ""),
            "red_ratio": decisions.count("red") / max(1, len(decisions)),
            "yellow_ratio": decisions.count("yellow") / max(1, len(decisions)),
            "green_ratio": decisions.count("green") / max(1, len(decisions)),
        }
    )
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-gate cached SAM2 outputs with recovery policies.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--cached-dir", type=Path, default=DEFAULT_CACHED_DIR)
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_CACHED_DIR / "summary_by_case.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs_regate_recovery")
    parser.add_argument("--cases", nargs="+", default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-component-area", type=int, default=25)
    parser.add_argument("--roi-padding", type=int, default=32)
    parser.add_argument("--motion-method", choices=["tvl1", "none"], default="tvl1")
    parser.add_argument("--coldstart-frames", type=int, default=5)
    parser.add_argument("--hybrid-frames", type=int, default=10)
    parser.add_argument("--rolling-window", type=int, default=8)
    parser.add_argument("--max-continuous-red", type=int, default=5)
    parser.add_argument("--lost-mode", choices=["hold", "empty"], default="empty")
    parser.add_argument("--yellow-stable-after", type=int, default=3)
    parser.add_argument("--red-sam2-reacquire", action="store_true")
    parser.add_argument("--red-reacquire-prev-iou-min", type=float, default=0.55)
    parser.add_argument("--red-reacquire-prev-area-min", type=float, default=0.50)
    parser.add_argument("--red-reacquire-prev-area-max", type=float, default=1.80)
    parser.add_argument("--red-reacquire-seed-area-min", type=float, default=0.30)
    parser.add_argument("--red-reacquire-seed-area-max", type=float, default=3.00)
    parser.add_argument("--red-reacquire-center-max", type=float, default=18.0)
    parser.add_argument("--red-reacquire-component-min", type=float, default=0.95)
    parser.add_argument("--force-red-reacquire-stable", action="store_true")
    parser.add_argument("--force-red-reacquire-stable-nonthorax-only", action="store_true")
    parser.add_argument("--stable-update-admission", action="store_true")
    parser.add_argument("--admission-nonthorax-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--admission-reacquire-seed-area-min", type=float, default=1.00)
    parser.add_argument("--admission-reacquire-seed-area-max", type=float, default=1.50)
    parser.add_argument("--admission-reacquire-temporal-iou-min", type=float, default=0.65)
    parser.add_argument("--admission-component-min", type=float, default=0.95)
    parser.add_argument("--empty-on-tiny-red", action="store_true")
    parser.add_argument("--empty-seed-fraction", type=float, default=0.10)
    parser.add_argument("--thorax-empty-on-sam2-empty", action="store_true")
    parser.add_argument("--empty-consecutive-frames", type=int, default=1)
    parser.add_argument("--thorax-empty-on-long-red-tiny", action="store_true")
    parser.add_argument("--long-red-empty-frames", type=int, default=10)
    parser.add_argument("--long-red-empty-seed-ratio", type=float, default=0.60)
    parser.add_argument("--thorax-reentry-after-absence", action="store_true")
    parser.add_argument("--reentry-min-absence-frames", type=int, default=1)
    parser.add_argument("--reentry-seed-area-min", type=float, default=0.70)
    parser.add_argument("--reentry-seed-area-max", type=float, default=1.30)
    parser.add_argument("--reentry-seed-center-max", type=float, default=12.0)
    parser.add_argument("--reentry-component-min", type=float, default=0.95)
    parser.add_argument("--raw-persistence-rescue", action="store_true")
    parser.add_argument("--raw-persistence-min-red", type=int, default=2)
    parser.add_argument("--raw-persistence-iou-min", type=float, default=0.60)
    parser.add_argument("--raw-persistence-area-min", type=float, default=0.70)
    parser.add_argument("--raw-persistence-area-max", type=float, default=1.80)
    parser.add_argument("--raw-persistence-component-min", type=float, default=0.95)
    parser.add_argument("--raw-relocation-rescue", action="store_true")
    parser.add_argument("--raw-relocation-min-red", type=int, default=2)
    parser.add_argument("--raw-relocation-prev-iou-min", type=float, default=0.05)
    parser.add_argument("--raw-relocation-prev-iou-max", type=float, default=0.20)
    parser.add_argument("--raw-relocation-temporal-iou-min", type=float, default=0.10)
    parser.add_argument("--raw-relocation-area-min", type=float, default=0.80)
    parser.add_argument("--raw-relocation-area-max", type=float, default=2.20)
    parser.add_argument("--raw-relocation-center-min", type=float, default=18.0)
    parser.add_argument("--raw-relocation-component-min", type=float, default=0.95)
    parser.add_argument("--raw-relocation-thorax-min-red", type=int, default=3)
    parser.add_argument("--raw-relocation-thorax-area-min", type=float, default=0.80)
    parser.add_argument("--red-fallback-reject-to-empty", action="store_true")
    parser.add_argument("--trusted-iou-min", type=float, default=0.90)
    parser.add_argument("--trusted-area-min", type=float, default=0.85)
    parser.add_argument("--trusted-area-max", type=float, default=1.15)
    parser.add_argument("--trusted-component-ratio-min", type=float, default=0.95)
    parser.add_argument("--collapse-area-min", type=float, default=0.80)
    parser.add_argument("--collapse-iou-max", type=float, default=0.94)
    parser.add_argument("--save-intermediates", action="store_true")
    args = parser.parse_args()

    summary = pd.read_csv(args.summary_csv)
    if args.cases:
        selected = summary[summary["case"].isin(set(args.cases))].copy()
    elif args.top_k:
        selected = summary.sort_values(["mean_dice", "mean_center_distance_px"], ascending=[True, False]).head(
            args.top_k
        )
    else:
        selected = summary.copy()

    rows = []
    for idx, item in selected.iterrows():
        print(f"Regate {item['split']}/{item['case']}")
        rows.append(_run_case(args, item))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with open(args.output_dir / "summary_by_case.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    grouped = pd.DataFrame(rows)
    group_rows = []
    for name, group in [("all", grouped)]:
        group_rows.append(
            {
                "group": name,
                "value": name,
                "cases": len(group),
                "mean_dice": group["mean_dice"].mean(),
                "mean_center_distance_px": group["mean_center_distance_px"].mean(),
                "red_ratio": group["red_ratio"].mean(),
            }
        )
    for key in ("split", "scanned_region", "magnetic_field_strength"):
        for value, group in grouped.groupby(key):
            group_rows.append(
                {
                    "group": key,
                    "value": value,
                    "cases": len(group),
                    "mean_dice": group["mean_dice"].mean(),
                    "mean_center_distance_px": group["mean_center_distance_px"].mean(),
                    "red_ratio": group["red_ratio"].mean(),
                }
            )
    pd.DataFrame(group_rows).to_csv(args.output_dir / "summary_by_group.csv", index=False)
    print(f"Saved re-gate results to: {args.output_dir}")


if __name__ == "__main__":
    main()
