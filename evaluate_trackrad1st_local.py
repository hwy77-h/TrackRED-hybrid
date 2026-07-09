from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from zerotune.io_utils import SPLITS, first_match, load_json, read_mha, write_prediction
from zerotune.metrics import summarize_metrics
from zerotune.sam2_branch import combine_objects, mask_to_objects


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = PROJECT_ROOT.parent / "Reproduce" / "data"
DEFAULT_SAM2_ROOT = PROJECT_ROOT.parent / "Reproduce" / "trackrad" / "TrackRAD2025-main"
DEFAULT_TRACKRAD1ST_ROOT = PROJECT_ROOT.parent / "Reproduce" / "TrackRAD1st" / "TrackRAD25_submission-main"
DEFAULT_CHECKPOINT = DEFAULT_TRACKRAD1ST_ROOT / "modelA" / "rank_weighted_average.pt"
DEFAULT_SPLITS = ["training", "pre-testing", "testing"]


def _case_dirs(dataset_root: Path, split: str) -> list[Path]:
    split_dir = dataset_root / SPLITS[split]
    if not split_dir.exists():
        raise FileNotFoundError(f"Missing split directory: {split_dir}")
    return sorted(path for path in split_dir.iterdir() if path.is_dir())


def _normalize_trackrad1st_frame(frame: np.ndarray, percentile_low: float = 0.5, percentile_high: float = 99.5) -> np.ndarray:
    foreground = frame > 0
    if not np.any(foreground):
        return np.zeros_like(frame, dtype=np.uint8)
    values = frame[foreground]
    low = np.percentile(values, percentile_low)
    high = np.percentile(values, percentile_high)
    clipped = np.clip(frame, low, high)
    if high > low:
        out = (clipped - low) / (high - low) * 255.0
    else:
        out = np.zeros_like(clipped)
    out[~foreground] = 0
    return out.astype(np.uint8)


def _write_trackrad1st_frames(frames: np.ndarray, frame_dir: Path) -> None:
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)
    for frame_idx in range(frames.shape[2]):
        frame = _normalize_trackrad1st_frame(frames[:, :, frame_idx])
        Image.fromarray(frame).save(frame_dir / f"{frame_idx:05d}.jpg", quality=95)


def _run_trackrad1st_sam2(
    frames: np.ndarray,
    first_mask: np.ndarray,
    sam2_root: Path,
    checkpoint: Path,
    config: str,
    work_dir: Path,
    device: str,
    image_size: int,
    vos_optimized: bool,
) -> np.ndarray:
    if str(sam2_root) not in sys.path:
        sys.path.insert(0, str(sam2_root))

    from sam2.build_sam import build_sam2_video_predictor

    frame_dir = work_dir / "trackrad1st_frames"
    _write_trackrad1st_frames(frames, frame_dir)

    predictor = build_sam2_video_predictor(
        config_file=config,
        ckpt_path=str(checkpoint),
        device=device,
        mode="eval",
        hydra_overrides_extra=[
            f"++model.image_size={image_size}",
            f"++model.memory_attention.layer.self_attention.feat_sizes=[{image_size // 16},{image_size // 16}]",
            f"++model.memory_attention.layer.cross_attention.feat_sizes=[{image_size // 16},{image_size // 16}]",
        ],
        apply_postprocessing=True,
        vos_optimized=vos_optimized,
    )

    state = predictor.init_state(video_path=str(frame_dir), async_loading_frames=False)
    height = state["video_height"]
    width = state["video_width"]
    output = np.zeros(frames.shape, dtype=np.uint8)
    per_obj_input = mask_to_objects(first_mask.astype(np.uint8))
    if not per_obj_input:
        raise RuntimeError("First-frame target mask is empty.")

    for obj_id, object_mask in per_obj_input.items():
        predictor.add_new_mask(
            inference_state=state,
            frame_idx=0,
            obj_id=int(obj_id),
            mask=object_mask,
        )

    for frame_idx, obj_ids, mask_logits in predictor.propagate_in_video(state):
        per_obj_output = {
            int(obj_id): (mask_logits[i] > 0.0).cpu().numpy()
            for i, obj_id in enumerate(obj_ids)
        }
        output[:, :, frame_idx] = combine_objects(per_obj_output, height, width)

    first_mask_uint8 = first_mask.astype(np.uint8)
    for frame_idx in range(output.shape[2]):
        if int(output[:, :, frame_idx].sum()) == 0:
            output[:, :, frame_idx] = first_mask_uint8

    try:
        import torch

        del predictor, state
        if device == "cuda":
            torch.cuda.empty_cache()
    except Exception:
        pass

    return output


def _load_metrics(path: Path, split: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        row = json.load(f)
    row["split"] = split
    return row


def _numeric_mean(rows: list[dict], key: str) -> float:
    values = []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return float(np.mean(values)) if values else float("nan")


def _summarize_group(rows: list[dict], group_name: str, group_value) -> dict:
    return {
        "group": group_name,
        "value": group_value,
        "cases": len(rows),
        "mean_dice": _numeric_mean(rows, "mean_dice"),
        "mean_center_distance_px": _numeric_mean(rows, "mean_center_distance_px"),
        "mean_hd95_px": _numeric_mean(rows, "mean_hd95_px"),
        "mean_masd_px": _numeric_mean(rows, "mean_masd_px"),
        "runtime_per_frame_seconds": _numeric_mean(rows, "runtime_per_frame_seconds"),
        "empty_fill_ratio": _numeric_mean(rows, "empty_fill_ratio"),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_summaries(output_dir: Path, rows: list[dict]) -> None:
    _write_csv(output_dir / "summary_by_case.csv", rows)
    grouped_rows = [_summarize_group(rows, "all", "all")]
    for key in ("split", "scanned_region", "magnetic_field_strength"):
        groups: dict[object, list[dict]] = defaultdict(list)
        for row in rows:
            groups[row.get(key, "")].append(row)
        for value, group_rows in sorted(groups.items(), key=lambda item: str(item[0])):
            grouped_rows.append(_summarize_group(group_rows, key, value))
    _write_csv(output_dir / "summary_by_group.csv", grouped_rows)
    with open(output_dir / "summary_by_case.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def run_case(args, split: str, case_dir: Path) -> dict:
    frame_path = first_match(case_dir / "images", ["*_frames.mha", "*.mha", "*.tiff"])
    first_label_path = first_match(case_dir / "targets", ["*first_label*.mha", "*first_label*.tiff"])
    frames, frame_image = read_mha(frame_path)
    target, _ = read_mha(first_label_path)
    first_mask = target[:, :, 0] if target.ndim == 3 else target
    if args.max_frames and frames.shape[2] > args.max_frames:
        frames = frames[:, :, : args.max_frames]
        print(f"Truncated to first {args.max_frames} frames for smoke run.")

    frame_rate = load_json(case_dir / "frame-rate.json")
    b_field = load_json(case_dir / "b-field-strength.json")
    scanned_region = load_json(case_dir / "scanned-region.json")

    out_dir = args.output_dir / split / case_dir.name
    work_dir = args.work_dir / split / case_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"TrackRAD1st local case: {split}/{case_dir.name}")
    print(f"Frames: {frame_path} {frames.shape} {frames.dtype}")
    print(f"First mask: {first_label_path} {first_mask.shape} {first_mask.dtype}")
    print(f"Metadata: frame_rate={frame_rate}, b_field={b_field}, region={scanned_region}")
    print(f"SAM2 root: {args.sam2_root}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Config: {args.sam2_config}")

    start = time.perf_counter()
    raw_pred = _run_trackrad1st_sam2(
        frames=frames,
        first_mask=first_mask,
        sam2_root=args.sam2_root,
        checkpoint=args.checkpoint,
        config=args.sam2_config,
        work_dir=work_dir,
        device=args.device,
        image_size=args.image_size,
        vos_optimized=args.vos_optimized,
    )
    elapsed = time.perf_counter() - start
    pred = raw_pred.astype(np.uint8)
    write_prediction(out_dir / "prediction.mha", pred, frame_image=frame_image)

    empty_fills = 0
    for frame_idx in range(pred.shape[2]):
        if np.array_equal(pred[:, :, frame_idx], first_mask.astype(np.uint8)):
            empty_fills += 1

    metrics = {
        "case": case_dir.name,
        "split": split,
        "frame_rate": frame_rate,
        "magnetic_field_strength": b_field,
        "scanned_region": scanned_region,
        "runtime_seconds": float(elapsed),
        "runtime_per_frame_seconds": float(elapsed / max(1, pred.shape[2])),
        "prediction_shape": list(pred.shape),
        "empty_fill_ratio": float(empty_fills / max(1, pred.shape[2])),
        "checkpoint": str(args.checkpoint),
        "sam2_config": args.sam2_config,
        "vos_optimized": bool(args.vos_optimized),
    }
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

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Saved prediction to: {out_dir / 'prediction.mha'}")
    print(f"Runtime: {elapsed:.2f}s")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate downloaded TrackRAD1st model on local TrackRAD labeled data.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--splits", nargs="+", choices=sorted(SPLITS), default=DEFAULT_SPLITS)
    parser.add_argument("--cases", nargs="+", default=None, help="Optional case-name filter applied within each split.")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional global case limit for smoke batches.")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--sam2-root", type=Path, default=DEFAULT_SAM2_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--sam2-config", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--vos-optimized", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs_trackrad1st_local")
    parser.add_argument("--work-dir", type=Path, default=PROJECT_ROOT / "work_trackrad1st_local")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Missing TrackRAD1st checkpoint: {args.checkpoint}")

    planned: list[tuple[str, Path]] = []
    case_filter = set(args.cases) if args.cases else None
    for split in args.splits:
        for case_dir in _case_dirs(args.dataset_root, split):
            if case_filter is not None and case_dir.name not in case_filter:
                continue
            planned.append((split, case_dir))
    if args.max_cases is not None:
        planned = planned[: args.max_cases]
    if not planned:
        raise RuntimeError("No cases selected.")

    rows = []
    for idx, (split, case_dir) in enumerate(planned, start=1):
        metrics_path = args.output_dir / split / case_dir.name / "metrics.json"
        if args.resume and metrics_path.exists():
            print(f"[{idx}/{len(planned)}] reuse {split}/{case_dir.name}")
            rows.append(_load_metrics(metrics_path, split))
            continue
        print(f"[{idx}/{len(planned)}] run {split}/{case_dir.name}")
        rows.append(run_case(args, split, case_dir))
        _write_summaries(args.output_dir, rows)

    _write_summaries(args.output_dir, rows)
    print(f"Saved per-case summary: {args.output_dir / 'summary_by_case.csv'}")
    print(f"Saved grouped summary: {args.output_dir / 'summary_by_group.csv'}")


if __name__ == "__main__":
    main()
