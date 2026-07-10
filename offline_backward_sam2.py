from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from offline_pseudo_label import _case_agreement
from zerotune.io_utils import first_match, read_mha, write_prediction
from zerotune.metrics import summarize_metrics
from zerotune.sam2_branch import run_sam2_causal


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_ROOT.parent / "Reproduce" / "data" / "trackrad2025_labeled_training_data"
DEFAULT_SAM2_ROOT = PROJECT_ROOT.parent / "Reproduce" / "trackrad" / "TrackRAD2025-main"
DEFAULT_CHECKPOINT = DEFAULT_SAM2_ROOT / "checkpoints" / "sam2.1_hiera_small.pt"
DEFAULT_CASES = ["A_001", "A_003", "A_004", "A_005", "A_006"]


def _load_case(case: str, data_root: Path):
    case_dir = data_root / case
    frames, frame_image = read_mha(first_match(case_dir / "images", ["*_frames.mha", "*.mha", "*.tiff"]))
    gt_path = first_match(case_dir / "targets", ["*labels.mha"])
    gt, _ = read_mha(gt_path)
    return frames, frame_image, gt


def _write_pseudo_outputs(output_dir: Path, pseudo: np.ndarray, rows: list[dict], frame_image, threshold: float) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_prediction(output_dir / "pseudo_label.mha", pseudo, frame_image)
    csv_path = output_dir / "pseudo_label_confidence.csv"
    fields = list(rows[0].keys()) if rows else ["frame_idx"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    fb_ious = [float(row["forward_backward_iou"]) for row in rows]
    summary = {
        "n_frames": len(rows),
        "threshold": threshold,
        "high_confidence_frames": int(sum(1 for row in rows if row["high_confidence"])),
        "high_confidence_ratio": float(sum(1 for row in rows if row["high_confidence"]) / max(1, len(rows))),
        "mean_forward_backward_iou": float(np.mean(fb_ious)) if fb_ious else float("nan"),
        "min_forward_backward_iou": float(np.min(fb_ious)) if fb_ious else float("nan"),
        "has_cotracker": False,
    }
    with open(output_dir / "pseudo_label_case_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def run_case(args, case: str) -> dict:
    frames, frame_image, gt = _load_case(case, args.data_root)
    forward_path = args.forward_dir / case / "prediction.mha"
    forward, _ = read_mha(forward_path)
    nonempty_frames = [idx for idx in range(forward.shape[2]) if int((forward[:, :, idx] > 0).sum()) > 0]
    if not nonempty_frames:
        raise RuntimeError(f"{case}: forward prediction is empty in every frame; cannot seed backward SAM2.")
    seed_frame_idx = nonempty_frames[-1]
    seed_mask = (forward[:, :, seed_frame_idx] > 0).astype(np.uint8)
    if seed_mask.sum() == 0:
        raise RuntimeError(f"{case}: selected backward seed mask is empty.")

    prefix_frames = frames[:, :, : seed_frame_idx + 1]
    reversed_frames = np.ascontiguousarray(prefix_frames[:, :, ::-1])
    work_dir = args.work_dir / case
    output_dir = args.output_dir / case
    output_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    backward_reversed = run_sam2_causal(
        frames=reversed_frames,
        first_mask=seed_mask,
        sam2_root=args.sam2_root,
        checkpoint=args.sam2_checkpoint,
        config=args.sam2_config,
        work_dir=work_dir,
        device=args.device,
        image_size=args.image_size,
        bbox_padding=args.bbox_padding,
        vos_optimized=args.vos_optimized,
    )
    backward_prefix = np.ascontiguousarray(backward_reversed[:, :, ::-1]).astype(np.uint8)
    backward = np.zeros_like(forward, dtype=np.uint8)
    backward[:, :, : seed_frame_idx + 1] = backward_prefix
    elapsed = time.perf_counter() - start
    write_prediction(output_dir / "backward_sam2.mha", backward, frame_image)
    write_prediction(output_dir / "backward_seed_last_mask.mha", seed_mask[:, :, None], frame_image)

    metrics = summarize_metrics(backward, gt)
    metrics.update(
        {
            "case": case,
            "runtime_seconds": float(elapsed),
            "runtime_per_frame_seconds": float(elapsed / max(1, backward.shape[2])),
            "seed_area": int(seed_mask.sum()),
            "seed_frame_idx": int(seed_frame_idx),
            "seed_is_last_frame": bool(seed_frame_idx == forward.shape[2] - 1),
            "backward_shape": list(backward.shape),
            "seed_source": str(forward_path),
        }
    )
    pseudo_summary = None
    if args.make_pseudo_labels:
        forward_binary = (forward > 0).astype(np.uint8)
        backward_binary = (backward > 0).astype(np.uint8)
        pseudo, rows = _case_agreement(forward_binary, backward_binary, cotracker=None, threshold=args.pseudo_threshold)
        pseudo_summary = _write_pseudo_outputs(args.pseudo_output_dir / case, pseudo, rows, frame_image, args.pseudo_threshold)
        metrics["pseudo_high_confidence_ratio"] = pseudo_summary["high_confidence_ratio"]
        metrics["pseudo_mean_forward_backward_iou"] = pseudo_summary["mean_forward_backward_iou"]

    with open(output_dir / "backward_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(
        f"{case}: backward dice={metrics['mean_dice']:.4f}, "
        f"cd={metrics['mean_center_distance_px']:.3f}, "
        f"runtime/frame={metrics['runtime_per_frame_seconds']:.3f}s"
        + (
            f", pseudo_hi={pseudo_summary['high_confidence_ratio']:.3f}"
            if pseudo_summary is not None
            else ""
        )
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline backward SAM2 branch for TrackRAD-ZeroTune research.")
    parser.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--forward-dir", type=Path, default=PROJECT_ROOT / "outputs_gate_sweep" / "best_predictions")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs_offline_backward")
    parser.add_argument("--work-dir", type=Path, default=PROJECT_ROOT / "work_offline_backward")
    parser.add_argument("--sam2-root", type=Path, default=DEFAULT_SAM2_ROOT)
    parser.add_argument("--sam2-checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--sam2-config", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--bbox-padding", type=int, default=0)
    parser.add_argument("--vos-optimized", action="store_true")
    parser.add_argument("--make-pseudo-labels", action="store_true")
    parser.add_argument("--pseudo-threshold", type=float, default=0.90)
    parser.add_argument("--pseudo-output-dir", type=Path, default=PROJECT_ROOT / "outputs_pseudo")
    args = parser.parse_args()

    results = [run_case(args, case) for case in args.cases]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in results for key in row})
    with open(args.output_dir / "backward_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    with open(args.output_dir / "backward_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Saved backward summary to: {args.output_dir / 'backward_summary.csv'}")


if __name__ == "__main__":
    main()
