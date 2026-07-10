from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from zerotune.io_utils import SPLITS, first_match, load_json, read_mha, resolve_case, write_prediction
from zerotune.metrics import summarize_metrics
from zerotune.pipeline import PipelineConfig, run_causal_zerotune


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = PROJECT_ROOT.parent / "Reproduce" / "data"
DEFAULT_SAM2_ROOT = PROJECT_ROOT.parent / "Reproduce" / "trackrad" / "TrackRAD2025-main"
DEFAULT_CHECKPOINT = DEFAULT_SAM2_ROOT / "checkpoints" / "sam2.1_hiera_small.pt"


def run_case(args, case_dir: Path) -> dict:
    frame_path = first_match(case_dir / "images", ["*_frames.mha", "*.mha", "*.tiff"])
    first_label_path = first_match(case_dir / "targets", ["*first_label*.mha", "*first_label*.tiff"])
    frames, frame_image = read_mha(frame_path)
    target, _ = read_mha(first_label_path)
    if args.max_frames and frames.shape[2] > args.max_frames:
        frames = frames[:, :, : args.max_frames]
        print(f"Truncated to first {args.max_frames} frames for smoke run.")

    frame_rate = load_json(case_dir / "frame-rate.json")
    b_field = load_json(case_dir / "b-field-strength.json")
    scanned_region = load_json(case_dir / "scanned-region.json")

    out_dir = args.output_dir / case_dir.name
    work_dir = args.work_dir / case_dir.name
    cfg = PipelineConfig(
        sam2_root=args.sam2_root,
        checkpoint=args.sam2_checkpoint,
        config=args.sam2_config,
        work_dir=work_dir,
        output_dir=out_dir,
        device=args.device,
        image_size=args.image_size,
        bbox_padding=args.bbox_padding,
        vos_optimized=args.vos_optimized,
        motion_method=args.motion_method,
        save_intermediates=args.save_intermediates,
        min_component_area=args.min_component_area,
        roi_padding=args.roi_padding,
        gate_mode=args.gate_mode,
        coldstart_frames=args.coldstart_frames,
        hybrid_frames=args.hybrid_frames,
        rolling_window=args.rolling_window,
        max_continuous_red=args.max_continuous_red,
        lost_mode=args.lost_mode,
        trusted_iou_min=args.trusted_iou_min,
        trusted_area_min=args.trusted_area_min,
        trusted_area_max=args.trusted_area_max,
        trusted_component_ratio_min=args.trusted_component_ratio_min,
        collapse_area_min=args.collapse_area_min,
        collapse_iou_max=args.collapse_iou_max,
        red_sam2_reacquire=args.red_sam2_reacquire,
        red_reacquire_prev_iou_min=args.red_reacquire_prev_iou_min,
        red_reacquire_prev_area_min=args.red_reacquire_prev_area_min,
        red_reacquire_prev_area_max=args.red_reacquire_prev_area_max,
        red_reacquire_seed_area_min=args.red_reacquire_seed_area_min,
        red_reacquire_seed_area_max=args.red_reacquire_seed_area_max,
        red_reacquire_center_max=args.red_reacquire_center_max,
        red_reacquire_component_min=args.red_reacquire_component_min,
        thorax_empty_on_sam2_empty=args.thorax_empty_on_sam2_empty,
        empty_consecutive_frames=args.empty_consecutive_frames,
        thorax_empty_on_long_red_tiny=args.thorax_empty_on_long_red_tiny,
        long_red_empty_frames=args.long_red_empty_frames,
        long_red_empty_seed_ratio=args.long_red_empty_seed_ratio,
        thorax_reentry_after_absence=args.thorax_reentry_after_absence,
        reentry_min_absence_frames=args.reentry_min_absence_frames,
        reentry_seed_area_min=args.reentry_seed_area_min,
        reentry_seed_area_max=args.reentry_seed_area_max,
        reentry_seed_center_max=args.reentry_seed_center_max,
        reentry_component_min=args.reentry_component_min,
        raw_relocation_rescue=args.raw_relocation_rescue,
        raw_relocation_min_red=args.raw_relocation_min_red,
        raw_relocation_prev_iou_min=args.raw_relocation_prev_iou_min,
        raw_relocation_prev_iou_max=args.raw_relocation_prev_iou_max,
        raw_relocation_temporal_iou_min=args.raw_relocation_temporal_iou_min,
        raw_relocation_area_min=args.raw_relocation_area_min,
        raw_relocation_area_max=args.raw_relocation_area_max,
        raw_relocation_center_min=args.raw_relocation_center_min,
        raw_relocation_component_min=args.raw_relocation_component_min,
        raw_relocation_thorax_min_red=args.raw_relocation_thorax_min_red,
        raw_relocation_thorax_area_min=args.raw_relocation_thorax_area_min,
        stable_update_admission=args.stable_update_admission,
        admission_nonthorax_only=args.admission_nonthorax_only,
        admission_reacquire_seed_area_min=args.admission_reacquire_seed_area_min,
        admission_reacquire_seed_area_max=args.admission_reacquire_seed_area_max,
        admission_reacquire_temporal_iou_min=args.admission_reacquire_temporal_iou_min,
        admission_component_min=args.admission_component_min,
    )

    print("=" * 72)
    print(f"Case: {case_dir.name}")
    print(f"Frames: {frame_path} {frames.shape} {frames.dtype}")
    print(f"Target: {first_label_path} {target.shape} {target.dtype}")
    print(f"Metadata: frame_rate={frame_rate}, b_field={b_field}, region={scanned_region}")
    print(f"SAM2 root: {args.sam2_root}")
    print(f"Checkpoint: {args.sam2_checkpoint}")
    print(f"Device: {args.device}")

    start = time.perf_counter()
    pred, info = run_causal_zerotune(
        frames=frames,
        target=target,
        frame_rate=frame_rate,
        magnetic_field_strength=b_field,
        scanned_region=scanned_region,
        config=cfg,
        frame_image=frame_image,
    )
    total_elapsed = time.perf_counter() - start
    print(f"Saved prediction to: {out_dir / 'prediction.mha'}")
    print(f"Runtime: {total_elapsed:.2f}s")

    metrics = {
        "case": case_dir.name,
        "frame_rate": frame_rate,
        "magnetic_field_strength": b_field,
        "scanned_region": scanned_region,
        "runtime_seconds": float(total_elapsed),
        "pipeline_runtime_seconds": info["runtime_seconds"],
        "runtime_per_frame_seconds": float(total_elapsed / max(1, pred.shape[2])),
        "prediction_shape": list(pred.shape),
    }
    decisions = [row.get("decision") for row in info["debug_rows"]]
    for decision in ("green", "yellow", "red"):
        metrics[f"{decision}_ratio"] = float(decisions.count(decision) / max(1, len(decisions)))
    gt_files = sorted((case_dir / "targets").glob("*labels.mha"))
    if gt_files:
        gt, _ = read_mha(gt_files[0])
        if args.max_frames and gt.shape[2] > args.max_frames:
            gt = gt[:, :, : args.max_frames]
        if gt.shape[:2] == pred.shape[:2]:
            metrics.update(summarize_metrics(pred, gt))
            print(f"Mean Dice: {metrics['mean_dice']:.4f}")
            print(f"Mean Center Distance: {metrics['mean_center_distance_px']:.4f} px")
        else:
            print(f"Skipping metrics: prediction {pred.shape} and GT {gt.shape} differ.")
    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Saved metrics to: {metrics_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Causal ZeroTune TrackRAD pipeline locally.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--split", choices=sorted(SPLITS), default="training")
    parser.add_argument("--case", default="A_001")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional smoke-test truncation.")
    parser.add_argument("--sam2-root", type=Path, default=DEFAULT_SAM2_ROOT)
    parser.add_argument("--sam2-checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--sam2-config", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--bbox-padding", type=int, default=0)
    parser.add_argument("--vos-optimized", action="store_true")
    parser.add_argument("--motion-method", choices=["tvl1", "none"], default="tvl1")
    parser.add_argument("--min-component-area", type=int, default=25)
    parser.add_argument("--roi-padding", type=int, default=32)
    parser.add_argument("--gate-mode", choices=["coldstart_adaptive", "fixed"], default="coldstart_adaptive")
    parser.add_argument("--coldstart-frames", type=int, default=5)
    parser.add_argument("--hybrid-frames", type=int, default=10)
    parser.add_argument("--rolling-window", type=int, default=8)
    parser.add_argument("--max-continuous-red", type=int, default=5)
    parser.add_argument("--lost-mode", choices=["hold", "motion"], default="hold")
    parser.add_argument("--trusted-iou-min", type=float, default=0.90)
    parser.add_argument("--trusted-area-min", type=float, default=0.85)
    parser.add_argument("--trusted-area-max", type=float, default=1.15)
    parser.add_argument("--trusted-component-ratio-min", type=float, default=0.95)
    parser.add_argument("--collapse-area-min", type=float, default=0.80)
    parser.add_argument("--collapse-iou-max", type=float, default=0.94)
    parser.add_argument("--red-sam2-reacquire", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--red-reacquire-prev-iou-min", type=float, default=0.65)
    parser.add_argument("--red-reacquire-prev-area-min", type=float, default=0.50)
    parser.add_argument("--red-reacquire-prev-area-max", type=float, default=1.80)
    parser.add_argument("--red-reacquire-seed-area-min", type=float, default=0.30)
    parser.add_argument("--red-reacquire-seed-area-max", type=float, default=3.00)
    parser.add_argument("--red-reacquire-center-max", type=float, default=12.0)
    parser.add_argument("--red-reacquire-component-min", type=float, default=0.95)
    parser.add_argument("--thorax-empty-on-sam2-empty", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--empty-consecutive-frames", type=int, default=1)
    parser.add_argument("--thorax-empty-on-long-red-tiny", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--long-red-empty-frames", type=int, default=10)
    parser.add_argument("--long-red-empty-seed-ratio", type=float, default=0.60)
    parser.add_argument("--thorax-reentry-after-absence", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reentry-min-absence-frames", type=int, default=1)
    parser.add_argument("--reentry-seed-area-min", type=float, default=0.80)
    parser.add_argument("--reentry-seed-area-max", type=float, default=1.30)
    parser.add_argument("--reentry-seed-center-max", type=float, default=12.0)
    parser.add_argument("--reentry-component-min", type=float, default=0.95)
    parser.add_argument("--raw-relocation-rescue", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--raw-relocation-min-red", type=int, default=2)
    parser.add_argument("--raw-relocation-prev-iou-min", type=float, default=0.05)
    parser.add_argument("--raw-relocation-prev-iou-max", type=float, default=0.20)
    parser.add_argument("--raw-relocation-temporal-iou-min", type=float, default=0.10)
    parser.add_argument("--raw-relocation-area-min", type=float, default=0.80)
    parser.add_argument("--raw-relocation-area-max", type=float, default=2.00)
    parser.add_argument("--raw-relocation-center-min", type=float, default=18.0)
    parser.add_argument("--raw-relocation-component-min", type=float, default=0.95)
    parser.add_argument("--raw-relocation-thorax-min-red", type=int, default=999)
    parser.add_argument("--raw-relocation-thorax-area-min", type=float, default=0.80)
    parser.add_argument("--stable-update-admission", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--admission-nonthorax-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--admission-reacquire-seed-area-min", type=float, default=1.00)
    parser.add_argument("--admission-reacquire-seed-area-max", type=float, default=1.50)
    parser.add_argument("--admission-reacquire-temporal-iou-min", type=float, default=0.65)
    parser.add_argument("--admission-component-min", type=float, default=0.95)
    parser.add_argument("--save-intermediates", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=PROJECT_ROOT / "work")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    args = parser.parse_args()

    if args.all:
        split_dir = args.dataset_root / SPLITS[args.split]
        case_dirs = sorted(path for path in split_dir.iterdir() if path.is_dir())
    else:
        case_dirs = [resolve_case(args.dataset_root, args.split, args.case)]

    results = [run_case(args, case_dir) for case_dir in case_dirs]
    if len(results) > 1:
        valid = [item["mean_dice"] for item in results if "mean_dice" in item]
        if valid:
            print("=" * 72)
            print(f"Mean Dice over {len(valid)} cases: {np.mean(valid):.4f}")


if __name__ == "__main__":
    main()
