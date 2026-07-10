from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from zerotune.io_utils import SPLITS, first_match, load_json, read_mha
from zerotune.mask_ops import iou, largest_component_ratio, mask_center
from zerotune.metrics import centroid, surface_distances


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = Path(r"G:\dataset")
DEFAULT_TRACKRAD1ST_DIR = PROJECT_ROOT.parent / "TrackRAD-ZeroTune" / "outputs_trackrad1st_full_cuda"
DEFAULT_ZEROTUNE_DIR = PROJECT_ROOT.parent / "TrackRAD-ZeroTune" / "outputs_labeled_eval_full_cuda_relocation"
DEFAULT_HYBRID_DIR = PROJECT_ROOT / "outputs_hybrid_trackrad1st_gate"
DEFAULT_FRAME_CSV = PROJECT_ROOT / "reports" / "sentry_agreement_frame_analysis.csv"
DEFAULT_CASE_CSV = PROJECT_ROOT / "reports" / "sentry_agreement_case_summary.csv"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "sentry_agreement_report.md"
DEFAULT_SPLITS = ["training", "pre-testing", "testing"]


def _case_dirs(dataset_root: Path, split: str) -> list[Path]:
    split_dir = dataset_root / SPLITS[split]
    if not split_dir.exists():
        raise FileNotFoundError(f"Missing split directory: {split_dir}")
    return sorted(path for path in split_dir.iterdir() if path.is_dir())


def _case_key(split: str, case: str) -> str:
    return f"{split}/{case}"


def _parse_case_filters(items: list[str] | None) -> set[str] | None:
    if not items:
        return None
    return {item.replace("\\", "/") for item in items}


def _selected_cases(args) -> list[tuple[str, Path]]:
    filters = _parse_case_filters(args.cases)
    selected = []
    for split in args.splits:
        for case_dir in _case_dirs(args.dataset_root, split):
            key = _case_key(split, case_dir.name)
            if filters is not None and key not in filters and case_dir.name not in filters:
                continue
            selected.append((split, case_dir))
    if args.max_cases is not None:
        selected = selected[: args.max_cases]
    if not selected:
        raise RuntimeError("No cases selected.")
    return selected


def _dice_2d(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = pred > 0
    gt = gt > 0
    denom = int(pred.sum() + gt.sum())
    if denom == 0:
        return 1.0
    return float(2 * np.logical_and(pred, gt).sum() / denom)


def _center_distance_2d(pred: np.ndarray, gt: np.ndarray) -> float:
    p_center = centroid(pred)
    g_center = centroid(gt)
    if p_center is None and g_center is None:
        return 0.0
    if p_center is None or g_center is None:
        return float(np.hypot(*pred.shape[:2]))
    return float(np.linalg.norm(p_center - g_center))


def _hd95_2d(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.percentile(surface_distances(pred, gt), 95))


def _masd_2d(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean(surface_distances(pred, gt)))


def _center_gap(a: np.ndarray, b: np.ndarray) -> float:
    a_center = mask_center(a)
    b_center = mask_center(b)
    if a_center is None and b_center is None:
        return 0.0
    if a_center is None or b_center is None:
        return float(np.hypot(*a.shape[:2]))
    return float(np.linalg.norm(a_center - b_center))


def _center_jump(mask: np.ndarray, prev_mask: np.ndarray | None) -> float:
    if prev_mask is None:
        return 0.0
    return _center_gap(mask, prev_mask)


def _safe_ratio(num: float, den: float) -> float:
    return float(num / den) if den else float("inf")


def _source_path(root: Path, split: str, case: str) -> Path:
    return root / split / case / "prediction.mha"


def _load_prediction(root: Path, split: str, case: str, required: bool = True) -> np.ndarray | None:
    path = _source_path(root, split, case)
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Missing prediction: {path}")
        return None
    array, _ = read_mha(path)
    return array


def _frame_row(
    split: str,
    case: str,
    frame_idx: int,
    region,
    b_field,
    frame_rate,
    gt: np.ndarray,
    tr1: np.ndarray,
    zt: np.ndarray,
    hybrid: np.ndarray | None,
    prev_tr1: np.ndarray | None,
    prev_zt: np.ndarray | None,
    args,
) -> dict:
    gt = (gt > 0).astype(np.uint8)
    tr1 = (tr1 > 0).astype(np.uint8)
    zt = (zt > 0).astype(np.uint8)
    hybrid = None if hybrid is None else (hybrid > 0).astype(np.uint8)

    tr1_area = int(tr1.sum())
    zt_area = int(zt.sum())
    gt_area = int(gt.sum())
    agreement_iou = iou(tr1, zt)
    center_gap = _center_gap(tr1, zt)
    area_ratio = _safe_ratio(tr1_area, zt_area)
    tr1_prev_iou = 1.0 if prev_tr1 is None else iou(tr1, prev_tr1)
    zt_prev_iou = 1.0 if prev_zt is None else iou(zt, prev_zt)
    tr1_center_jump = _center_jump(tr1, prev_tr1)
    zt_center_jump = _center_jump(zt, prev_zt)
    tr1_prev_area = tr1_area if prev_tr1 is None else int((prev_tr1 > 0).sum())
    zt_prev_area = zt_area if prev_zt is None else int((prev_zt > 0).sum())
    tr1_area_ratio_prev = _safe_ratio(tr1_area, tr1_prev_area)
    zt_area_ratio_prev = _safe_ratio(zt_area, zt_prev_area)

    tr1_dice = _dice_2d(tr1, gt)
    zt_dice = _dice_2d(zt, gt)
    tr1_cd = _center_distance_2d(tr1, gt)
    zt_cd = _center_distance_2d(zt, gt)
    tr1_bad = tr1_dice < args.bad_dice_threshold or tr1_cd > args.bad_center_distance
    zt_bad = zt_dice < args.bad_dice_threshold or zt_cd > args.bad_center_distance
    zt_better_margin = zt_dice - tr1_dice
    tr1_better_margin = tr1_dice - zt_dice
    fallback_target = bool(zt_better_margin >= args.fallback_margin and tr1_bad)
    tr1_target = bool(tr1_better_margin >= args.fallback_margin and zt_bad)

    low_agreement = agreement_iou < args.low_agreement_iou
    high_agreement = agreement_iou >= args.high_agreement_iou
    large_center_gap = center_gap > args.center_gap_threshold
    area_disagreement = area_ratio < args.area_ratio_min or area_ratio > args.area_ratio_max
    tr1_temporal_break = tr1_prev_iou < args.temporal_iou_min or tr1_center_jump > args.temporal_center_jump
    zt_temporal_break = zt_prev_iou < args.temporal_iou_min or zt_center_jump > args.temporal_center_jump
    sentry_review_rule = bool(low_agreement or large_center_gap or area_disagreement or tr1_temporal_break)

    row = {
        "split": split,
        "case": case,
        "frame_idx": frame_idx,
        "scanned_region": region,
        "magnetic_field_strength": b_field,
        "frame_rate": frame_rate,
        "gt_present": bool(gt_area > 0),
        "trackrad1st_present": bool(tr1_area > 0),
        "zerotune_present": bool(zt_area > 0),
        "gt_area": gt_area,
        "trackrad1st_area": tr1_area,
        "zerotune_area": zt_area,
        "trackrad1st_to_zerotune_area_ratio": area_ratio,
        "agreement_iou": agreement_iou,
        "center_gap_px": center_gap,
        "trackrad1st_prev_iou": tr1_prev_iou,
        "zerotune_prev_iou": zt_prev_iou,
        "trackrad1st_center_jump_px": tr1_center_jump,
        "zerotune_center_jump_px": zt_center_jump,
        "trackrad1st_area_ratio_prev": tr1_area_ratio_prev,
        "zerotune_area_ratio_prev": zt_area_ratio_prev,
        "trackrad1st_component_ratio": largest_component_ratio(tr1),
        "zerotune_component_ratio": largest_component_ratio(zt),
        "trackrad1st_dice": tr1_dice,
        "zerotune_dice": zt_dice,
        "trackrad1st_center_distance_px": tr1_cd,
        "zerotune_center_distance_px": zt_cd,
        "trackrad1st_hd95_px": _hd95_2d(tr1, gt),
        "zerotune_hd95_px": _hd95_2d(zt, gt),
        "trackrad1st_masd_px": _masd_2d(tr1, gt),
        "zerotune_masd_px": _masd_2d(zt, gt),
        "zerotune_minus_trackrad1st_dice": zt_better_margin,
        "trackrad1st_bad": tr1_bad,
        "zerotune_bad": zt_bad,
        "fallback_target": fallback_target,
        "trackrad1st_target": tr1_target,
        "low_agreement": low_agreement,
        "high_agreement": high_agreement,
        "large_center_gap": large_center_gap,
        "area_disagreement": area_disagreement,
        "trackrad1st_temporal_break": tr1_temporal_break,
        "zerotune_temporal_break": zt_temporal_break,
        "sentry_review_rule": sentry_review_rule,
    }
    if hybrid is not None:
        row.update(
            {
                "hybrid_present": bool(hybrid.sum() > 0),
                "hybrid_area": int(hybrid.sum()),
                "hybrid_dice": _dice_2d(hybrid, gt),
                "hybrid_center_distance_px": _center_distance_2d(hybrid, gt),
            }
        )
    return row


def _analyze_case(args, split: str, case_dir: Path) -> tuple[list[dict], dict]:
    case = case_dir.name
    gt_path = first_match(case_dir / "targets", ["*labels.mha", "*labels.tiff"])
    gt, _ = read_mha(gt_path)
    trackrad1st = _load_prediction(args.trackrad1st_dir, split, case)
    zerotune = _load_prediction(args.zerotune_dir, split, case)
    hybrid = _load_prediction(args.hybrid_dir, split, case, required=False) if args.hybrid_dir else None
    frame_rate = load_json(case_dir / "frame-rate.json")
    b_field = load_json(case_dir / "b-field-strength.json")
    region = load_json(case_dir / "scanned-region.json")

    n_frames = min(trackrad1st.shape[2], zerotune.shape[2], gt.shape[2])
    if hybrid is not None:
        n_frames = min(n_frames, hybrid.shape[2])
    if args.max_frames is not None:
        n_frames = min(n_frames, args.max_frames)

    rows = []
    prev_tr1 = None
    prev_zt = None
    for frame_idx in range(n_frames):
        h_frame = None if hybrid is None else hybrid[:, :, frame_idx]
        row = _frame_row(
            split=split,
            case=case,
            frame_idx=frame_idx,
            region=region,
            b_field=b_field,
            frame_rate=frame_rate,
            gt=gt[:, :, frame_idx],
            tr1=trackrad1st[:, :, frame_idx],
            zt=zerotune[:, :, frame_idx],
            hybrid=h_frame,
            prev_tr1=prev_tr1,
            prev_zt=prev_zt,
            args=args,
        )
        rows.append(row)
        prev_tr1 = (trackrad1st[:, :, frame_idx] > 0).astype(np.uint8)
        prev_zt = (zerotune[:, :, frame_idx] > 0).astype(np.uint8)

    summary = _summarize_case(rows)
    summary.update(
        {
            "split": split,
            "case": case,
            "scanned_region": region,
            "magnetic_field_strength": b_field,
            "frame_rate": frame_rate,
            "n_frames": n_frames,
        }
    )
    return rows, summary


def _mean(rows: list[dict], key: str) -> float:
    values = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, bool):
            values.append(float(value))
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return float(np.mean(values)) if values else float("nan")


def _count(rows: list[dict], key: str) -> int:
    return int(sum(bool(row.get(key)) for row in rows))


def _summarize_case(rows: list[dict]) -> dict:
    return {
        "mean_agreement_iou": _mean(rows, "agreement_iou"),
        "mean_center_gap_px": _mean(rows, "center_gap_px"),
        "mean_trackrad1st_dice": _mean(rows, "trackrad1st_dice"),
        "mean_zerotune_dice": _mean(rows, "zerotune_dice"),
        "mean_trackrad1st_center_distance_px": _mean(rows, "trackrad1st_center_distance_px"),
        "mean_zerotune_center_distance_px": _mean(rows, "zerotune_center_distance_px"),
        "low_agreement_rate": _mean(rows, "low_agreement"),
        "high_agreement_rate": _mean(rows, "high_agreement"),
        "sentry_review_rate": _mean(rows, "sentry_review_rule"),
        "fallback_target_rate": _mean(rows, "fallback_target"),
        "trackrad1st_target_rate": _mean(rows, "trackrad1st_target"),
        "trackrad1st_bad_rate": _mean(rows, "trackrad1st_bad"),
        "zerotune_bad_rate": _mean(rows, "zerotune_bad"),
        "fallback_target_frames": _count(rows, "fallback_target"),
        "sentry_review_frames": _count(rows, "sentry_review_rule"),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _rule_stats(rows: list[dict], rule_key: str = "sentry_review_rule", target_key: str = "fallback_target") -> dict:
    tp = sum(bool(row[rule_key]) and bool(row[target_key]) for row in rows)
    fp = sum(bool(row[rule_key]) and not bool(row[target_key]) for row in rows)
    fn = sum((not bool(row[rule_key])) and bool(row[target_key]) for row in rows)
    tn = sum((not bool(row[rule_key])) and (not bool(row[target_key])) for row in rows)
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": float(tp / max(1, tp + fp)),
        "recall": float(tp / max(1, tp + fn)),
        "specificity": float(tn / max(1, tn + fp)),
    }


def _subset(rows: list[dict], predicate) -> list[dict]:
    return [row for row in rows if predicate(row)]


def _fmt(value: float, digits: int = 4) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return ""
    if np.isnan(value):
        return "nan"
    return f"{value:.{digits}f}"


def _write_report(path: Path, frame_rows: list[dict], case_rows: list[dict], args) -> None:
    high = _subset(frame_rows, lambda row: bool(row["high_agreement"]))
    low = _subset(frame_rows, lambda row: bool(row["low_agreement"]))
    review = _subset(frame_rows, lambda row: bool(row["sentry_review_rule"]))
    target = _subset(frame_rows, lambda row: bool(row["fallback_target"]))
    rule = _rule_stats(frame_rows)
    top_target_cases = sorted(case_rows, key=lambda row: float(row["fallback_target_rate"]), reverse=True)[:12]
    top_review_cases = sorted(case_rows, key=lambda row: float(row["sentry_review_rate"]), reverse=True)[:12]

    lines = [
        "# SENTRY-Style Agreement Analyzer",
        "",
        "## Setup",
        "",
        f"- TrackRAD1st predictions: `{args.trackrad1st_dir}`",
        f"- ZeroTune predictions: `{args.zerotune_dir}`",
        f"- Optional Hybrid predictions: `{args.hybrid_dir}`",
        f"- Dataset root: `{args.dataset_root}`",
        f"- Frame CSV: `{args.frame_csv}`",
        f"- Case CSV: `{args.case_csv}`",
        "",
        "The analyzer is diagnostic only. It reads cached predictions and ground truth, then measures whether agreement, center gap, area mismatch, and temporal breaks can identify frames where TrackRAD1st should be reviewed or replaced by ZeroTune.",
        "",
        "## Frame-Weighted Summary",
        "",
        "| Frames | TrackRAD1st Dice | ZeroTune Dice | TrackRAD1st CD | ZeroTune CD | Agreement IoU | Center Gap |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {len(frame_rows)} | "
            f"{_fmt(_mean(frame_rows, 'trackrad1st_dice'))} | "
            f"{_fmt(_mean(frame_rows, 'zerotune_dice'))} | "
            f"{_fmt(_mean(frame_rows, 'trackrad1st_center_distance_px'))} | "
            f"{_fmt(_mean(frame_rows, 'zerotune_center_distance_px'))} | "
            f"{_fmt(_mean(frame_rows, 'agreement_iou'))} | "
            f"{_fmt(_mean(frame_rows, 'center_gap_px'))} |"
        ),
        "",
        "## Agreement Buckets",
        "",
        "| Bucket | Frames | TrackRAD1st Dice | ZeroTune Dice | Fallback Target Rate | TrackRAD1st Bad Rate |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| High agreement | {len(high)} | "
            f"{_fmt(_mean(high, 'trackrad1st_dice'))} | "
            f"{_fmt(_mean(high, 'zerotune_dice'))} | "
            f"{_fmt(_mean(high, 'fallback_target'))} | "
            f"{_fmt(_mean(high, 'trackrad1st_bad'))} |"
        ),
        (
            f"| Low agreement | {len(low)} | "
            f"{_fmt(_mean(low, 'trackrad1st_dice'))} | "
            f"{_fmt(_mean(low, 'zerotune_dice'))} | "
            f"{_fmt(_mean(low, 'fallback_target'))} | "
            f"{_fmt(_mean(low, 'trackrad1st_bad'))} |"
        ),
        (
            f"| SENTRY review rule | {len(review)} | "
            f"{_fmt(_mean(review, 'trackrad1st_dice'))} | "
            f"{_fmt(_mean(review, 'zerotune_dice'))} | "
            f"{_fmt(_mean(review, 'fallback_target'))} | "
            f"{_fmt(_mean(review, 'trackrad1st_bad'))} |"
        ),
        (
            f"| Fallback target oracle | {len(target)} | "
            f"{_fmt(_mean(target, 'trackrad1st_dice'))} | "
            f"{_fmt(_mean(target, 'zerotune_dice'))} | "
            f"{_fmt(_mean(target, 'fallback_target'))} | "
            f"{_fmt(_mean(target, 'trackrad1st_bad'))} |"
        ),
        "",
        "## Candidate Rule Quality",
        "",
        "Target definition: `ZeroTune dice - TrackRAD1st dice >= fallback_margin` and TrackRAD1st is bad by dice or center-distance threshold.",
        "",
        "| Rule | TP | FP | FN | TN | Precision | Recall | Specificity |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| SENTRY review rule | {rule['tp']} | {rule['fp']} | {rule['fn']} | {rule['tn']} | "
            f"{_fmt(rule['precision'])} | {_fmt(rule['recall'])} | {_fmt(rule['specificity'])} |"
        ),
        "",
        "## Cases With Most Fallback Targets",
        "",
        "| Case | Region | Frames | Fallback Target Rate | Review Rate | Agreement IoU | TrackRAD1st Dice | ZeroTune Dice |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in top_target_cases:
        lines.append(
            f"| {row['split']}/{row['case']} | {row['scanned_region']} | {row['n_frames']} | "
            f"{_fmt(row['fallback_target_rate'])} | {_fmt(row['sentry_review_rate'])} | "
            f"{_fmt(row['mean_agreement_iou'])} | {_fmt(row['mean_trackrad1st_dice'])} | "
            f"{_fmt(row['mean_zerotune_dice'])} |"
        )

    lines.extend(
        [
            "",
            "## Cases With Most Review Flags",
            "",
            "| Case | Region | Frames | Review Rate | Fallback Target Rate | Agreement IoU | Center Gap |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in top_review_cases:
        lines.append(
            f"| {row['split']}/{row['case']} | {row['scanned_region']} | {row['n_frames']} | "
            f"{_fmt(row['sentry_review_rate'])} | {_fmt(row['fallback_target_rate'])} | "
            f"{_fmt(row['mean_agreement_iou'])} | {_fmt(row['mean_center_gap_px'])} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- High agreement frames are usually safe to accept from TrackRAD1st.",
            "- Low agreement and temporal breaks are useful review signals, but the initial rule is intentionally broad and may over-flag.",
            "- The next hybrid-gate improvement should tune this analyzer-derived rule against the fallback target frames, especially on thorax absence and large center-drift cases.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze TrackRAD1st/ZeroTune agreement for SENTRY-style gate design.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--trackrad1st-dir", type=Path, default=DEFAULT_TRACKRAD1ST_DIR)
    parser.add_argument("--zerotune-dir", type=Path, default=DEFAULT_ZEROTUNE_DIR)
    parser.add_argument("--hybrid-dir", type=Path, default=DEFAULT_HYBRID_DIR)
    parser.add_argument("--frame-csv", type=Path, default=DEFAULT_FRAME_CSV)
    parser.add_argument("--case-csv", type=Path, default=DEFAULT_CASE_CSV)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--splits", nargs="+", choices=sorted(SPLITS), default=DEFAULT_SPLITS)
    parser.add_argument("--cases", nargs="+", default=None)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--bad-dice-threshold", type=float, default=0.80)
    parser.add_argument("--bad-center-distance", type=float, default=20.0)
    parser.add_argument("--fallback-margin", type=float, default=0.05)
    parser.add_argument("--low-agreement-iou", type=float, default=0.50)
    parser.add_argument("--high-agreement-iou", type=float, default=0.85)
    parser.add_argument("--center-gap-threshold", type=float, default=20.0)
    parser.add_argument("--area-ratio-min", type=float, default=0.50)
    parser.add_argument("--area-ratio-max", type=float, default=2.00)
    parser.add_argument("--temporal-iou-min", type=float, default=0.35)
    parser.add_argument("--temporal-center-jump", type=float, default=30.0)
    args = parser.parse_args()

    planned = _selected_cases(args)
    frame_rows = []
    case_rows = []
    for idx, (split, case_dir) in enumerate(planned, start=1):
        print(f"[{idx}/{len(planned)}] analyze {split}/{case_dir.name}")
        rows, summary = _analyze_case(args, split, case_dir)
        frame_rows.extend(rows)
        case_rows.append(summary)

    _write_csv(args.frame_csv, frame_rows)
    _write_csv(args.case_csv, case_rows)
    _write_report(args.report_path, frame_rows, case_rows, args)
    print(f"Saved frame analysis: {args.frame_csv}")
    print(f"Saved case summary: {args.case_csv}")
    print(f"Saved report: {args.report_path}")


if __name__ == "__main__":
    main()
