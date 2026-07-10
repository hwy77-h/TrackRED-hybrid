from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from zerotune.io_utils import SPLITS


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = Path(r"G:\dataset")
DEFAULT_SPLITS = ["training", "pre-testing", "testing"]


def _case_dirs(dataset_root: Path, split: str) -> list[Path]:
    split_dir = dataset_root / SPLITS[split]
    if not split_dir.exists():
        raise FileNotFoundError(f"Missing split directory: {split_dir}")
    return sorted(path for path in split_dir.iterdir() if path.is_dir())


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
        "green_ratio": _numeric_mean(rows, "green_ratio"),
        "yellow_ratio": _numeric_mean(rows, "yellow_ratio"),
        "red_ratio": _numeric_mean(rows, "red_ratio"),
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Run resumable evaluation over labeled TrackRAD splits.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--splits", nargs="+", choices=sorted(SPLITS), default=DEFAULT_SPLITS)
    parser.add_argument("--cases", nargs="+", default=None, help="Optional case-name filter applied within each split.")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional global case limit for smoke batches.")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs_labeled_eval")
    parser.add_argument("--work-dir", type=Path, default=PROJECT_ROOT / "work_labeled_eval")
    parser.add_argument("--resume", action="store_true", help="Reuse existing per-case metrics when present.")
    parser.add_argument("--save-intermediates", action="store_true")
    args = parser.parse_args()

    planned: list[tuple[str, Path]] = []
    case_filter = set(args.cases) if args.cases else None
    for split in args.splits:
        for case_dir in _case_dirs(args.dataset_root, split):
            if case_filter is not None and case_dir.name not in case_filter:
                continue
            planned.append((split, case_dir))
    if args.max_cases is not None:
        planned = planned[: args.max_cases]

    rows = []
    for idx, (split, case_dir) in enumerate(planned, start=1):
        case_output_dir = args.output_dir / split / case_dir.name
        metrics_path = case_output_dir / "metrics.json"
        if args.resume and metrics_path.exists():
            print(f"[{idx}/{len(planned)}] reuse {split}/{case_dir.name}")
            rows.append(_load_metrics(metrics_path, split))
            continue

        print(f"[{idx}/{len(planned)}] run {split}/{case_dir.name}")
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "local_run.py"),
            "--dataset-root",
            str(args.dataset_root),
            "--split",
            split,
            "--case",
            case_dir.name,
            "--device",
            args.device,
            "--output-dir",
            str(args.output_dir / split),
            "--work-dir",
            str(args.work_dir / split),
        ]
        if args.max_frames:
            cmd.extend(["--max-frames", str(args.max_frames)])
        if args.save_intermediates:
            cmd.append("--save-intermediates")
        subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
        rows.append(_load_metrics(metrics_path, split))
        _write_summaries(args.output_dir, rows)

    _write_summaries(args.output_dir, rows)
    print(f"Saved per-case summary: {args.output_dir / 'summary_by_case.csv'}")
    print(f"Saved grouped summary: {args.output_dir / 'summary_by_group.csv'}")


if __name__ == "__main__":
    main()
