from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from zerotune.external_datasets import ExternalVideoCase, read_manifest
from zerotune.metrics import binary_dice, frame_metric_record, summarize_frame_records


FIELDS = (
    "dataset",
    "patient_id",
    "video_id",
    "object_class",
    "split",
    "primary_method",
    "assistant_method",
    "n_scored_frames",
    "primary_mean_dice",
    "primary_min_dice",
    "primary_worst_10pct_dice",
    "primary_dice_below_0_8_rate",
    "primary_catastrophic_rate",
    "primary_mean_center_distance_normalized",
    "assistant_mean_dice",
    "assistant_min_dice",
    "method_agreement_mean_iou",
    "method_agreement_min_iou",
    "hardness_score",
    "hardness_reasons",
)


def _case_slug(case: ExternalVideoCase) -> Path:
    safe = lambda value: "".join(char if char.isalnum() or char in "-_." else "_" for char in value)
    return Path(safe(case.dataset)) / safe(case.patient_id) / safe(case.video_id) / f"{safe(case.object_class)}.npz"


def _load_mask(path: Path) -> np.ndarray:
    from PIL import Image

    suffix = path.suffix.lower()
    if suffix == ".npy":
        value = np.load(path)
    elif suffix == ".npz":
        archive = np.load(path)
        value = archive["mask"] if "mask" in archive else archive[archive.files[0]]
    else:
        value = np.asarray(Image.open(path))
    while value.ndim > 2:
        value = value[..., 0]
    return (value > 0).astype(np.uint8)


def _normalize_video(masks: np.ndarray, frame_count: int) -> np.ndarray:
    masks = np.asarray(masks)
    if masks.ndim != 3:
        raise ValueError(f"prediction masks must be 3D, got {masks.shape}")
    if masks.shape[0] == frame_count:
        result = masks
    elif masks.shape[2] == frame_count:
        result = np.moveaxis(masks, 2, 0)
    else:
        raise ValueError(f"prediction has no axis matching {frame_count} frames: {masks.shape}")
    return (result > 0).astype(np.uint8)


def _load_prediction(root: Path, method: str, case: ExternalVideoCase) -> np.ndarray:
    path = root / method / _case_slug(case)
    if not path.is_file():
        raise FileNotFoundError(path)
    return _normalize_video(np.load(path)["masks"], len(case.frames))


def _score_case(
    case: ExternalVideoCase,
    predictions_root: Path,
    primary_method: str,
    assistant_method: str | None,
    include_prompt_frame: bool,
) -> dict:
    primary = _load_prediction(predictions_root, primary_method, case)
    assistant = None if assistant_method is None else _load_prediction(predictions_root, assistant_method, case)
    prompt_frame_idx = min(case.annotated_frame_indices)
    primary_rows = []
    assistant_dices = []
    agreements = []
    for position, frame in enumerate(case.frames):
        if frame.label_path is None:
            continue
        if frame.frame_idx == prompt_frame_idx and not include_prompt_frame:
            continue
        gt = _load_mask(frame.label_path)
        primary_rows.append(frame_metric_record(primary[position], gt, case.pixel_spacing))
        if assistant is not None:
            assistant_dices.append(binary_dice(assistant[position], gt))
            agreements.append(binary_dice(primary[position], assistant[position]))

    summary = summarize_frame_records(primary_rows)
    primary_dices = [float(row["dice"]) for row in primary_rows]
    assistant_mean = float(np.mean(assistant_dices)) if assistant_dices else float("nan")
    assistant_min = float(np.min(assistant_dices)) if assistant_dices else float("nan")
    agreement_mean = float(np.mean(agreements)) if agreements else float("nan")
    agreement_min = float(np.min(agreements)) if agreements else float("nan")

    reasons = []
    below_08 = float(summary["dice_below_0_8_rate"])
    catastrophic = float(summary["catastrophic_rate"])
    worst_10 = float(summary["worst_10pct_dice"])
    mean_dice = float(summary["mean_dice"])
    center = float(summary.get("mean_center_distance_normalized", 0.0))
    disagreement = 0.0 if not np.isfinite(agreement_mean) else 1.0 - agreement_mean
    if below_08 > 0:
        reasons.append("dice_below_0_8")
    if catastrophic > 0:
        reasons.append("catastrophic")
    if worst_10 < 0.85:
        reasons.append("low_worst_10pct")
    if disagreement > 0.15:
        reasons.append("method_disagreement")
    if center > 0.02:
        reasons.append("center_offset")
    hardness = (
        2.0 * max(0.0, 0.95 - mean_dice)
        + 1.5 * max(0.0, 0.90 - worst_10)
        + 2.0 * below_08
        + 4.0 * catastrophic
        + 0.75 * disagreement
        + 2.0 * center
    )
    return {
        "dataset": case.dataset,
        "patient_id": case.patient_id,
        "video_id": case.video_id,
        "object_class": case.object_class,
        "split": case.split,
        "primary_method": primary_method,
        "assistant_method": "" if assistant_method is None else assistant_method,
        "n_scored_frames": int(summary["n_frames"]),
        "primary_mean_dice": mean_dice,
        "primary_min_dice": float(np.min(primary_dices)) if primary_dices else float("nan"),
        "primary_worst_10pct_dice": worst_10,
        "primary_dice_below_0_8_rate": below_08,
        "primary_catastrophic_rate": catastrophic,
        "primary_mean_center_distance_normalized": center,
        "assistant_mean_dice": assistant_mean,
        "assistant_min_dice": assistant_min,
        "method_agreement_mean_iou": agreement_mean,
        "method_agreement_min_iou": agreement_min,
        "hardness_score": float(hardness),
        "hardness_reasons": ";".join(reasons) if reasons else "stable",
    }


def mine_hard_cases(args: argparse.Namespace) -> None:
    cases = [case for case in read_manifest(args.manifest, require_files=True) if case.split == args.split]
    if args.classes:
        selected = set(args.classes)
        cases = [case for case in cases if case.object_class in selected]
    rows = []
    for case in cases:
        try:
            rows.append(
                _score_case(
                    case,
                    Path(args.predictions_root),
                    args.primary_method,
                    args.assistant_method,
                    args.include_prompt_frame,
                )
            )
        except FileNotFoundError:
            if not args.allow_missing:
                raise
    rows.sort(key=lambda row: float(row["hardness_score"]), reverse=True)
    if args.top_k:
        rows = rows[: args.top_k]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rank external-video cases by difficulty for Hybrid follow-up experiments")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--predictions-root", required=True)
    parser.add_argument("--primary-method", default="medsam2")
    parser.add_argument("--assistant-method", default="sam2")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("--include-prompt-frame", action="store_true")
    parser.add_argument("--allow-missing", action="store_true")
    return parser


def main() -> None:
    mine_hard_cases(build_parser().parse_args())


if __name__ == "__main__":
    main()
