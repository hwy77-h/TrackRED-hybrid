from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from zerotune.drift import GateConfig
from zerotune.io_utils import first_match, read_mha, write_prediction
from zerotune.metrics import summarize_metrics
from zerotune.pipeline import PipelineConfig, causal_quality_gate


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_ROOT.parent / "Reproduce" / "data" / "trackrad2025_labeled_training_data"
DEFAULT_CASES = ["A_001", "A_003", "A_004", "A_005", "A_006"]


def _parse_floats(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def _load_case(case: str, data_root: Path, sam2_dir: Path):
    case_dir = data_root / case
    frames, frame_image = read_mha(first_match(case_dir / "images", ["*_frames.mha", "*.mha"]))
    first_mask, _ = read_mha(first_match(case_dir / "targets", ["*first_label*.mha"]))
    if first_mask.ndim == 3:
        first_mask = first_mask[:, :, 0]
    gt, _ = read_mha(first_match(case_dir / "targets", ["*labels.mha"]))
    sam2_masks, _ = read_mha(sam2_dir / case / "sam2_branch.mha")
    return frames, frame_image, first_mask, gt, sam2_masks


def _run_gate(frames, first_mask, gt, sam2_masks, area_min: float, iou_max: float):
    cfg = PipelineConfig(sam2_root=PROJECT_ROOT, checkpoint=PROJECT_ROOT / "dummy.pt")
    gate = GateConfig(collapse_area_min=area_min, collapse_iou_max=iou_max)
    pred, motion, debug_rows = causal_quality_gate(frames, sam2_masks, first_mask, cfg, gate_config=gate)
    metrics = summarize_metrics(pred, gt)
    decisions = [row["decision"] for row in debug_rows]
    metrics.update(
        {
            "green_ratio": decisions.count("green") / len(decisions),
            "yellow_ratio": decisions.count("yellow") / len(decisions),
            "red_ratio": decisions.count("red") / len(decisions),
            "red_frames": decisions.count("red"),
            "stable_updates": sum(bool(row.get("update_stable_stats")) for row in debug_rows),
            "trusted_overrides": sum(bool(row.get("trusted_stable_override")) for row in debug_rows),
            "area_collapse_reds": sum("area_collapse" in str(row.get("initial_gate_reason", "")) for row in debug_rows),
        }
    )
    return pred, motion, debug_rows, metrics


def _write_debug(path: Path, rows: list[dict]) -> None:
    fields = [
        "frame_idx",
        "gate_mode",
        "decision",
        "gate_reason",
        "initial_gate_reason",
        "final_gate_reason",
        "accepted_source",
        "area",
        "area_ratio",
        "rolling_area_median",
        "rolling_area_mad",
        "rolling_center_jump_median",
        "rolling_center_jump_mad",
        "prev_iou",
        "center_jump",
        "largest_component_ratio",
        "trusted_stable_override",
        "continuous_red_count",
        "stable_history_size",
        "lost_mode",
        "update_stable_stats",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{field: row.get(field, "") for field in fields} for row in rows])


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep collapse gate thresholds using cached SAM2 masks.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--sam2-dir", type=Path, default=PROJECT_ROOT / "outputs_experiments")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs_gate_sweep")
    parser.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    parser.add_argument("--collapse-area-mins", default="0.70,0.75,0.80,0.85")
    parser.add_argument("--collapse-iou-maxs", default="0.90,0.92,0.94,0.96")
    parser.add_argument("--save-best", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = {case: _load_case(case, args.data_root, args.sam2_dir) for case in args.cases}
    summary_rows = []
    best = None

    for area_min in _parse_floats(args.collapse_area_mins):
        for iou_max in _parse_floats(args.collapse_iou_maxs):
            case_metrics = []
            per_case_payloads = {}
            print(f"area_min={area_min:.2f} iou_max={iou_max:.2f}")
            for case, payload in cases.items():
                frames, frame_image, first_mask, gt, sam2_masks = payload
                pred, motion, debug_rows, metrics = _run_gate(
                    frames, first_mask, gt, sam2_masks, area_min=area_min, iou_max=iou_max
                )
                metrics.update({"case": case, "collapse_area_min": area_min, "collapse_iou_max": iou_max})
                case_metrics.append(metrics)
                per_case_payloads[case] = (pred, motion, debug_rows, frame_image)
                print(
                    f"  {case}: dice={metrics['mean_dice']:.4f} "
                    f"cd={metrics['mean_center_distance_px']:.3f} red={metrics['red_frames']}"
                )

            row = {
                "collapse_area_min": area_min,
                "collapse_iou_max": iou_max,
                "mean_dice": float(np.mean([item["mean_dice"] for item in case_metrics])),
                "mean_center_distance_px": float(np.mean([item["mean_center_distance_px"] for item in case_metrics])),
                "mean_hd95_px": float(np.mean([item["mean_hd95_px"] for item in case_metrics])),
                "mean_masd_px": float(np.mean([item["mean_masd_px"] for item in case_metrics])),
                "total_red_frames": int(sum(item["red_frames"] for item in case_metrics)),
                "total_area_collapse_reds": int(sum(item["area_collapse_reds"] for item in case_metrics)),
            }
            for item in case_metrics:
                case = item["case"]
                row[f"{case}_dice"] = item["mean_dice"]
                row[f"{case}_center_distance_px"] = item["mean_center_distance_px"]
                row[f"{case}_red_frames"] = item["red_frames"]
            summary_rows.append(row)
            if best is None or (row["mean_dice"], -row["mean_center_distance_px"]) > (
                best["mean_dice"],
                -best["mean_center_distance_px"],
            ):
                best = dict(row)
                best["_payloads"] = per_case_payloads

    fields = sorted({key for row in summary_rows for key in row})
    with open(args.output_dir / "sweep_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    assert best is not None
    best_public = {key: value for key, value in best.items() if key != "_payloads"}
    with open(args.output_dir / "best_config.json", "w", encoding="utf-8") as f:
        json.dump(best_public, f, ensure_ascii=False, indent=2)

    if args.save_best:
        best_dir = args.output_dir / "best_predictions"
        for case, (pred, motion, debug_rows, frame_image) in best["_payloads"].items():
            case_dir = best_dir / case
            write_prediction(case_dir / "prediction.mha", pred, frame_image)
            write_prediction(case_dir / "motion_fallback.mha", motion, frame_image)
            _write_debug(case_dir / "fusion_debug.csv", debug_rows)

    print(f"Saved sweep to: {args.output_dir / 'sweep_summary.csv'}")
    print("Best:", best_public)


if __name__ == "__main__":
    main()
