from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from zerotune.drift import GateConfig, TrackingState, classify_mask
from zerotune.io_utils import SPLITS, first_match, load_json, read_mha, write_prediction
from zerotune.mask_ops import clean_mask, iou, mask_center
from zerotune.metrics import summarize_metrics


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = Path(r"G:\dataset")
DEFAULT_TRACKRAD1ST_DIR = PROJECT_ROOT.parent / "TrackRAD-ZeroTune" / "outputs_trackrad1st_full_cuda"
DEFAULT_ZEROTUNE_DIR = PROJECT_ROOT.parent / "TrackRAD-ZeroTune" / "outputs_labeled_eval_full_cuda_relocation"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs_hybrid_trackrad1st_gate_v4"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "reports" / "hybrid_trackrad1st_gate_report.md"
DEFAULT_SPLITS = ["training", "pre-testing", "testing"]
SMOKE_CASES = [
    "training/A_013",
    "training/A_026",
    "training/C_016",
    "testing/A_018",
    "testing/B_018",
    "testing/C_002",
    "testing/C_017",
    "testing/X_001",
]


def _case_dirs(dataset_root: Path, split: str) -> list[Path]:
    split_dir = dataset_root / SPLITS[split]
    if not split_dir.exists():
        raise FileNotFoundError(f"Missing split directory: {split_dir}")
    return sorted(path for path in split_dir.iterdir() if path.is_dir())


def _read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _numeric_mean(rows: list[dict], key: str) -> float:
    values = []
    for row in rows:
        try:
            values.append(float(row[key]))
        except (KeyError, TypeError, ValueError):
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
        "accepted_trackrad1st_ratio": _numeric_mean(rows, "accepted_trackrad1st_ratio"),
        "fallback_zerotune_ratio": _numeric_mean(rows, "fallback_zerotune_ratio"),
        "green_ratio": _numeric_mean(rows, "green_ratio"),
        "yellow_ratio": _numeric_mean(rows, "yellow_ratio"),
        "red_ratio": _numeric_mean(rows, "red_ratio"),
    }


def _write_summaries(output_dir: Path, rows: list[dict]) -> None:
    _write_csv(output_dir / "summary_by_case.csv", rows)
    group_rows = [_summarize_group(rows, "all", "all")]
    for key in ("split", "scanned_region", "magnetic_field_strength"):
        groups: dict[object, list[dict]] = defaultdict(list)
        for row in rows:
            groups[row.get(key, "")].append(row)
        for value, group in sorted(groups.items(), key=lambda item: str(item[0])):
            group_rows.append(_summarize_group(group, key, value))
    _write_csv(output_dir / "summary_by_group.csv", group_rows)
    with open(output_dir / "summary_by_case.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def _write_debug_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "split",
        "case",
        "frame_idx",
        "decision",
        "gate_mode",
        "gate_reason",
        "accepted_source",
        "trackrad1st_area",
        "zerotune_area",
        "output_area",
        "area",
        "area_ratio",
        "prev_iou",
        "center_jump",
        "largest_component_ratio",
        "trusted_stable_override",
        "continuous_red_count",
        "stable_history_size",
        "lost_mode",
        "update_stable_stats",
        "thorax_empty_absence",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _case_key(split: str, case: str) -> str:
    return f"{split}/{case}"


def _parse_case_filters(items: list[str] | None) -> set[str] | None:
    if not items:
        return None
    parsed = set()
    for item in items:
        normalized = item.replace("\\", "/")
        if "/" in normalized:
            parsed.add(normalized)
        else:
            parsed.add(normalized)
    return parsed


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


def _load_case_metadata(case_dir: Path) -> tuple[object, object, object]:
    frame_rate = load_json(case_dir / "frame-rate.json")
    b_field = load_json(case_dir / "b-field-strength.json")
    scanned_region = load_json(case_dir / "scanned-region.json")
    return frame_rate, b_field, scanned_region



def _mask_center_gap(a: np.ndarray, b: np.ndarray) -> float:
    a_center = mask_center(a)
    b_center = mask_center(b)
    if a_center is None or b_center is None:
        return float("inf")
    return float(np.linalg.norm(a_center - b_center))


def _reject_zerotune_fallback(
    raw: np.ndarray,
    fallback: np.ndarray,
    region: str,
    continuous_red_count: int,
    args,
) -> bool:
    if int(raw.sum()) == 0 or int(fallback.sum()) == 0:
        return False
    region = str(region).lower()
    if region == "thorax":
        if not args.thorax_reject_low_agreement_zerotune_fallback:
            return False
        return (
            iou(raw, fallback) <= args.fallback_reject_agreement_iou_max
            and _mask_center_gap(raw, fallback) >= args.fallback_reject_center_gap_min
        )
    if not args.nonthorax_reject_short_red_zerotune_fallback:
        return False
    if continuous_red_count > args.nonthorax_fallback_reject_max_continuous_red:
        return False
    return (
        iou(raw, fallback) <= args.nonthorax_fallback_reject_agreement_iou_max
        and _mask_center_gap(raw, fallback) >= args.nonthorax_fallback_reject_center_gap_min
    )

def _hybrid_gate_case(
    trackrad1st: np.ndarray,
    zerotune: np.ndarray,
    first_mask: np.ndarray,
    scanned_region: str,
    args,
) -> tuple[np.ndarray, list[dict]]:
    if trackrad1st.shape != zerotune.shape:
        raise ValueError(f"Prediction shape mismatch: TrackRAD1st {trackrad1st.shape}, ZeroTune {zerotune.shape}")

    gate_config = GateConfig(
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
    first_clean = clean_mask(first_mask, min_component_area=args.min_component_area)
    if first_clean.sum() == 0:
        first_clean = (first_mask > 0).astype(np.uint8)

    output = np.zeros_like(trackrad1st, dtype=np.uint8)
    output[:, :, 0] = first_clean
    state = TrackingState.from_first_mask(first_clean)
    consecutive_zerotune_empty = 0
    rows = [
        {
            "frame_idx": 0,
            "decision": "green",
            "gate_mode": "seed",
            "gate_reason": "seed",
            "accepted_source": "first_label",
            "trackrad1st_area": int((trackrad1st[:, :, 0] > 0).sum()),
            "zerotune_area": int((zerotune[:, :, 0] > 0).sum()),
            "output_area": int(first_clean.sum()),
            "area": int(first_clean.sum()),
            "area_ratio": 1.0,
            "prev_iou": 1.0,
            "center_jump": 0.0,
            "largest_component_ratio": 1.0,
            "trusted_stable_override": False,
            "continuous_red_count": 0,
            "stable_history_size": 1,
            "lost_mode": False,
            "update_stable_stats": True,
            "thorax_empty_absence": False,
        }
    ]

    region = str(scanned_region).lower()
    total_frames = trackrad1st.shape[2]
    for frame_idx in range(1, total_frames):
        raw = clean_mask(trackrad1st[:, :, frame_idx], min_component_area=args.min_component_area)
        fallback = clean_mask(zerotune[:, :, frame_idx], min_component_area=args.min_component_area)
        if region == "thorax" and int(fallback.sum()) == 0:
            consecutive_zerotune_empty += 1
        else:
            consecutive_zerotune_empty = 0
        stats = classify_mask(raw, state, gate_config, frame_idx=frame_idx)
        decision = stats["decision"]
        update_stable = decision == "green"
        thorax_empty_absence = False

        any_gate_empty_absence = (
            args.thorax_empty_on_zerotune_empty_any_gate
            and region == "thorax"
            and int(raw.sum()) > 0
            and consecutive_zerotune_empty >= args.zerotune_empty_any_gate_consecutive_frames
        )
        yellow_empty_absence = (
            args.thorax_empty_on_zerotune_empty_yellow
            and region == "thorax"
            and decision == "yellow"
            and consecutive_zerotune_empty >= args.zerotune_empty_consecutive_frames
        )
        if any_gate_empty_absence:
            accepted = fallback
            accepted_source = "zerotune_empty_absence_any_gate"
            thorax_empty_absence = True
            update_stable = False
        elif yellow_empty_absence:
            accepted = fallback
            accepted_source = "zerotune_empty_absence_yellow"
            thorax_empty_absence = True
            update_stable = False
        elif decision in {"green", "yellow"}:
            accepted = raw
            accepted_source = "trackrad1st" if decision == "green" else "trackrad1st_yellow"
        else:
            accepted = fallback
            accepted_source = "zerotune_fallback"
            if region == "thorax" and int(raw.sum()) > 0 and int(fallback.sum()) == 0:
                accepted_source = "zerotune_empty_absence"
                thorax_empty_absence = True
            elif _reject_zerotune_fallback(raw, fallback, region, state.continuous_red_count + 1, args):
                accepted = raw
                accepted_source = "trackrad1st_red_fallback_rejected"
                update_stable = False

        output[:, :, frame_idx] = accepted.astype(np.uint8)

        final_stats = classify_mask(accepted, state, gate_config, frame_idx=frame_idx)
        if update_stable and accepted.sum() > 0 and final_stats["decision"] != "red":
            state.update_stable(accepted, final_stats["center_jump"], rolling_window=gate_config.rolling_window)
            update_stable = True
        else:
            if decision == "red":
                state.update_failure(accepted, gate_config)
            else:
                state.previous_mask = (accepted > 0).astype(np.uint8)
            update_stable = False

        row = dict(stats)
        row.update(
            {
                "frame_idx": frame_idx,
                "accepted_source": accepted_source,
                "trackrad1st_area": int(raw.sum()),
                "zerotune_area": int(fallback.sum()),
                "output_area": int(accepted.sum()),
                "continuous_red_count": state.continuous_red_count,
                "stable_history_size": state.stable_history_size(),
                "lost_mode": state.lost_mode,
                "update_stable_stats": update_stable,
                "thorax_empty_absence": thorax_empty_absence,
            }
        )
        rows.append(row)

    return output, rows


def _run_case(args, split: str, case_dir: Path) -> dict:
    case = case_dir.name
    frame_path = first_match(case_dir / "images", ["*_frames.mha", "*.mha", "*.tiff"])
    first_label_path = first_match(case_dir / "targets", ["*first_label*.mha", "*first_label*.tiff"])
    gt_path = first_match(case_dir / "targets", ["*labels.mha", "*labels.tiff"])
    _, frame_image = read_mha(frame_path)
    first_label, _ = read_mha(first_label_path)
    gt, _ = read_mha(gt_path)
    first_mask = first_label[:, :, 0] if first_label.ndim == 3 else first_label
    frame_rate, b_field, scanned_region = _load_case_metadata(case_dir)

    trackrad_path = args.trackrad1st_dir / split / case / "prediction.mha"
    zerotune_path = args.zerotune_dir / split / case / "prediction.mha"
    trackrad1st, _ = read_mha(trackrad_path)
    zerotune, _ = read_mha(zerotune_path)

    if args.max_frames is not None:
        trackrad1st = trackrad1st[:, :, : args.max_frames]
        zerotune = zerotune[:, :, : args.max_frames]
        gt = gt[:, :, : args.max_frames]

    start = time.perf_counter()
    pred, debug_rows = _hybrid_gate_case(trackrad1st, zerotune, first_mask, str(scanned_region), args)
    elapsed = time.perf_counter() - start

    out_dir = args.output_dir / split / case
    out_dir.mkdir(parents=True, exist_ok=True)
    write_prediction(out_dir / "prediction.mha", pred, frame_image)
    for row in debug_rows:
        row["split"] = split
        row["case"] = case
    _write_debug_csv(out_dir / "hybrid_debug.csv", debug_rows)

    metrics = summarize_metrics(pred, gt)
    decisions = [row["decision"] for row in debug_rows]
    source_counts = Counter(row["accepted_source"] for row in debug_rows)
    n_frames = max(1, len(debug_rows))
    metrics.update(
        {
            "split": split,
            "case": case,
            "frame_rate": frame_rate,
            "magnetic_field_strength": b_field,
            "scanned_region": scanned_region,
            "runtime_seconds": float(elapsed),
            "runtime_per_frame_seconds": float(elapsed / n_frames),
            "prediction_shape": list(pred.shape),
            "accepted_trackrad1st_ratio": float(
                (source_counts["trackrad1st"] + source_counts["trackrad1st_yellow"] + source_counts["trackrad1st_red_fallback_rejected"]) / n_frames
            ),
            "fallback_zerotune_ratio": float(
                (source_counts["zerotune_fallback"] + source_counts["zerotune_empty_absence"] + source_counts["zerotune_empty_absence_yellow"] + source_counts["zerotune_empty_absence_any_gate"]) / n_frames
            ),
            "green_ratio": float(decisions.count("green") / n_frames),
            "yellow_ratio": float(decisions.count("yellow") / n_frames),
            "red_ratio": float(decisions.count("red") / n_frames),
            "trackrad1st_green_ratio": float(source_counts["trackrad1st"] / n_frames),
            "trackrad1st_yellow_ratio": float(source_counts["trackrad1st_yellow"] / n_frames),
            "trackrad1st_red_fallback_rejected_ratio": float(source_counts["trackrad1st_red_fallback_rejected"] / n_frames),
            "zerotune_empty_absence_ratio": float(source_counts["zerotune_empty_absence"] / n_frames),
            "zerotune_empty_absence_yellow_ratio": float(source_counts["zerotune_empty_absence_yellow"] / n_frames),
            "zerotune_empty_absence_any_gate_ratio": float(source_counts["zerotune_empty_absence_any_gate"] / n_frames),
        }
    )
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics


def _mean_from_summary(rows: list[dict], key: str) -> float:
    return _numeric_mean(rows, key)


def _low_dice_count(rows: list[dict], key: str = "mean_dice", threshold: float = 0.80) -> int:
    count = 0
    for row in rows:
        try:
            count += float(row[key]) < threshold
        except (KeyError, TypeError, ValueError):
            continue
    return int(count)


def _index_rows(rows: list[dict], metric_suffix: str = "") -> dict[str, dict]:
    indexed = {}
    for row in rows:
        split = row.get("split", "")
        case = row.get("case", "")
        if metric_suffix:
            split = row.get(f"split{metric_suffix}", split)
        if split and case:
            indexed[_case_key(split, case)] = row
    return indexed


def _format_float(value, digits: int = 4) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return ""
    if np.isnan(value):
        return "nan"
    return f"{value:.{digits}f}"


def _write_report(args, rows: list[dict], planned: list[tuple[str, Path]]) -> None:
    trackrad_rows = _read_csv_rows(args.trackrad1st_dir / "summary_by_case.csv")
    zerotune_rows = _read_csv_rows(args.zerotune_dir / "summary_by_case.csv")
    hybrid_index = _index_rows(rows)
    trackrad_index = _index_rows(trackrad_rows)
    zerotune_index = _index_rows(zerotune_rows)
    selected_keys = [_case_key(split, case_dir.name) for split, case_dir in planned]

    def selected(index: dict[str, dict]) -> list[dict]:
        return [index[key] for key in selected_keys if key in index]

    trackrad_selected = selected(trackrad_index)
    zerotune_selected = selected(zerotune_index)
    hybrid_selected = selected(hybrid_index)

    smoke_keys = [key for key in SMOKE_CASES if key in hybrid_index]
    lines = [
        "# Hybrid TrackRAD1st + ZeroTune Gate Report",
        "",
        "## Setup",
        "",
        f"- TrackRAD1st raw prediction dir: `{args.trackrad1st_dir}`",
        f"- ZeroTune fallback prediction dir: `{args.zerotune_dir}`",
        f"- Hybrid output dir: `{args.output_dir}`",
        f"- Dataset root: `{args.dataset_root}`",
        "- Online constraint: per-frame gate uses first label, current TrackRAD1st mask, ZeroTune fallback for the same frame, and prior state only.",
        "",
        "## Aggregate Results",
        "",
        "| Method | Cases | Mean Dice | Mean Center Distance | Mean HD95 | Mean MASD | Runtime/frame | Dice < 0.80 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| TrackRAD1st raw | {len(trackrad_selected)} | "
            f"{_format_float(_mean_from_summary(trackrad_selected, 'mean_dice'))} | "
            f"{_format_float(_mean_from_summary(trackrad_selected, 'mean_center_distance_px'))} | "
            f"{_format_float(_mean_from_summary(trackrad_selected, 'mean_hd95_px'))} | "
            f"{_format_float(_mean_from_summary(trackrad_selected, 'mean_masd_px'))} | "
            f"{_format_float(_mean_from_summary(trackrad_selected, 'runtime_per_frame_seconds'), 6)} | "
            f"{_low_dice_count(trackrad_selected)} |"
        ),
        (
            f"| ZeroTune current | {len(zerotune_selected)} | "
            f"{_format_float(_mean_from_summary(zerotune_selected, 'mean_dice'))} | "
            f"{_format_float(_mean_from_summary(zerotune_selected, 'mean_center_distance_px'))} | "
            f"{_format_float(_mean_from_summary(zerotune_selected, 'mean_hd95_px'))} | "
            f"{_format_float(_mean_from_summary(zerotune_selected, 'mean_masd_px'))} | "
            f"{_format_float(_mean_from_summary(zerotune_selected, 'runtime_per_frame_seconds'), 6)} | "
            f"{_low_dice_count(zerotune_selected)} |"
        ),
        (
            f"| Hybrid TrackRAD1st + gate | {len(hybrid_selected)} | "
            f"{_format_float(_mean_from_summary(hybrid_selected, 'mean_dice'))} | "
            f"{_format_float(_mean_from_summary(hybrid_selected, 'mean_center_distance_px'))} | "
            f"{_format_float(_mean_from_summary(hybrid_selected, 'mean_hd95_px'))} | "
            f"{_format_float(_mean_from_summary(hybrid_selected, 'mean_masd_px'))} | "
            f"{_format_float(_mean_from_summary(hybrid_selected, 'runtime_per_frame_seconds'), 6)} | "
            f"{_low_dice_count(hybrid_selected)} |"
        ),
        "",
        "## Hybrid Gate Ratios",
        "",
        "| Cases | Accepted TrackRAD1st | Fallback ZeroTune | Green | Yellow | Red |",
        "|---:|---:|---:|---:|---:|---:|",
        (
            f"| {len(hybrid_selected)} | "
            f"{_format_float(_mean_from_summary(hybrid_selected, 'accepted_trackrad1st_ratio'))} | "
            f"{_format_float(_mean_from_summary(hybrid_selected, 'fallback_zerotune_ratio'))} | "
            f"{_format_float(_mean_from_summary(hybrid_selected, 'green_ratio'))} | "
            f"{_format_float(_mean_from_summary(hybrid_selected, 'yellow_ratio'))} | "
            f"{_format_float(_mean_from_summary(hybrid_selected, 'red_ratio'))} |"
        ),
        "",
        "## Smoke Failure Cases",
        "",
        "| Case | Region | TrackRAD1st Dice | ZeroTune Dice | Hybrid Dice | Hybrid CD | Fallback | Red | Yellow |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in smoke_keys:
        hybrid = hybrid_index[key]
        trackrad = trackrad_index.get(key, {})
        zerotune = zerotune_index.get(key, {})
        lines.append(
            f"| {key} | {hybrid.get('scanned_region', '')} | "
            f"{_format_float(trackrad.get('mean_dice'))} | "
            f"{_format_float(zerotune.get('mean_dice'))} | "
            f"{_format_float(hybrid.get('mean_dice'))} | "
            f"{_format_float(hybrid.get('mean_center_distance_px'))} | "
            f"{_format_float(hybrid.get('fallback_zerotune_ratio'))} | "
            f"{_format_float(hybrid.get('red_ratio'))} | "
            f"{_format_float(hybrid.get('yellow_ratio'))} |"
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Green TrackRAD1st frames update stable history.",
            "- Yellow TrackRAD1st frames are emitted but do not update stable history, unless thorax ZeroTune empty evidence triggers absence.",
            "- Red TrackRAD1st frames fall back to ZeroTune prediction for the same frame.",
            "- Thorax Red frames keep ZeroTune empty output when TrackRAD1st is non-empty and ZeroTune is empty, treating it as target absence.",
            "- Thorax Yellow frames can also accept ZeroTune empty output after the configured consecutive empty evidence.",
            "- Thorax Green/Yellow/Red frames can accept ZeroTune empty output after a longer consecutive empty run.",
            "- Thorax Red fallback can be rejected when ZeroTune strongly disagrees with the TrackRAD1st mask.",
        ]
    )
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply ZeroTune safety gate to cached TrackRAD1st predictions.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--trackrad1st-dir", type=Path, default=DEFAULT_TRACKRAD1ST_DIR)
    parser.add_argument("--zerotune-dir", type=Path, default=DEFAULT_ZEROTUNE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--splits", nargs="+", choices=sorted(SPLITS), default=DEFAULT_SPLITS)
    parser.add_argument("--cases", nargs="+", default=None, help="Case names or split/case keys.")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--min-component-area", type=int, default=25)
    parser.add_argument("--coldstart-frames", type=int, default=5)
    parser.add_argument("--hybrid-frames", type=int, default=10)
    parser.add_argument("--rolling-window", type=int, default=8)
    parser.add_argument("--max-continuous-red", type=int, default=5)
    parser.add_argument("--trusted-iou-min", type=float, default=0.90)
    parser.add_argument("--trusted-area-min", type=float, default=0.85)
    parser.add_argument("--trusted-area-max", type=float, default=1.15)
    parser.add_argument("--trusted-component-ratio-min", type=float, default=0.95)
    parser.add_argument("--collapse-area-min", type=float, default=0.80)
    parser.add_argument("--collapse-iou-max", type=float, default=0.94)
    parser.add_argument("--thorax-empty-on-zerotune-empty-yellow", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--zerotune-empty-consecutive-frames", type=int, default=1)
    parser.add_argument("--thorax-empty-on-zerotune-empty-any-gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--zerotune-empty-any-gate-consecutive-frames", type=int, default=3)
    parser.add_argument("--thorax-reject-low-agreement-zerotune-fallback", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fallback-reject-agreement-iou-max", type=float, default=0.25)
    parser.add_argument("--fallback-reject-center-gap-min", type=float, default=8.0)
    parser.add_argument("--nonthorax-reject-short-red-zerotune-fallback", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--nonthorax-fallback-reject-max-continuous-red", type=int, default=3)
    parser.add_argument("--nonthorax-fallback-reject-agreement-iou-max", type=float, default=0.10)
    parser.add_argument("--nonthorax-fallback-reject-center-gap-min", type=float, default=16.0)
    args = parser.parse_args()

    planned = _selected_cases(args)
    rows = []
    for idx, (split, case_dir) in enumerate(planned, start=1):
        metrics_path = args.output_dir / split / case_dir.name / "metrics.json"
        if args.resume and metrics_path.exists():
            print(f"[{idx}/{len(planned)}] reuse {split}/{case_dir.name}")
            with open(metrics_path, "r", encoding="utf-8") as f:
                rows.append(json.load(f))
            continue
        print(f"[{idx}/{len(planned)}] hybrid gate {split}/{case_dir.name}")
        rows.append(_run_case(args, split, case_dir))
        _write_summaries(args.output_dir, rows)

    _write_summaries(args.output_dir, rows)
    all_debug = []
    for split, case_dir in planned:
        debug_path = args.output_dir / split / case_dir.name / "hybrid_debug.csv"
        all_debug.extend(_read_csv_rows(debug_path))
    _write_debug_csv(args.output_dir / "hybrid_debug.csv", all_debug)
    _write_report(args, rows, planned)
    print(f"Saved hybrid outputs to: {args.output_dir}")
    print(f"Saved report to: {args.report_path}")


if __name__ == "__main__":
    main()


