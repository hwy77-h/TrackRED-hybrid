from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from zerotune.io_utils import first_match, read_mha
from zerotune.metrics import dice_per_frame


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_ROOT.parent / "Reproduce" / "data" / "trackrad2025_labeled_training_data"


def summarize_case(case_dir: Path, data_root: Path) -> dict:
    case = case_dir.name
    pseudo, _ = read_mha(case_dir / "pseudo_label.mha")
    gt, _ = read_mha(first_match(data_root / case / "targets", ["*labels.mha"]))
    per_frame_dice = dice_per_frame(pseudo, gt)
    with open(case_dir / "pseudo_label_confidence.csv", "r", encoding="utf-8") as f:
        confidence_rows = list(csv.DictReader(f))
    high_confidence_idx = [int(row["frame_idx"]) for row in confidence_rows if row["high_confidence"] == "True"]
    high_confidence_dice = [per_frame_dice[idx] for idx in high_confidence_idx]
    with open(case_dir / "pseudo_label_case_summary.json", "r", encoding="utf-8") as f:
        agreement = json.load(f)
    return {
        "case": case,
        "n_frames": agreement["n_frames"],
        "threshold": agreement["threshold"],
        "high_confidence_frames": agreement["high_confidence_frames"],
        "high_confidence_ratio": agreement["high_confidence_ratio"],
        "mean_forward_backward_iou": agreement.get("mean_forward_backward_iou", ""),
        "min_forward_backward_iou": agreement.get("min_forward_backward_iou", ""),
        "high_confidence_dice": float(np.mean(high_confidence_dice)) if high_confidence_dice else float("nan"),
        "all_pseudo_dice": float(np.mean(per_frame_dice)) if per_frame_dice else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize pseudo-label agreement and quality on labeled cases.")
    parser.add_argument("--pseudo-dir", type=Path, default=PROJECT_ROOT / "outputs_pseudo")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args()

    rows = [summarize_case(path, args.data_root) for path in sorted(args.pseudo_dir.glob("A_*")) if path.is_dir()]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with open(args.output_dir / "pseudo_label_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    aggregate = {
        "cases": len(rows),
        "mean_high_confidence_ratio": float(np.mean([row["high_confidence_ratio"] for row in rows])),
        "mean_forward_backward_iou": float(np.mean([row["mean_forward_backward_iou"] for row in rows])),
        "mean_high_confidence_dice": float(np.mean([row["high_confidence_dice"] for row in rows])),
        "total_high_confidence_frames": int(sum(row["high_confidence_frames"] for row in rows)),
        "total_frames": int(sum(row["n_frames"] for row in rows)),
    }
    with open(args.output_dir / "pseudo_label_summary.json", "w", encoding="utf-8") as f:
        json.dump({"aggregate": aggregate, "by_case": rows}, f, ensure_ascii=False, indent=2)
    print(f"Saved pseudo summary to: {args.output_dir / 'pseudo_label_summary.csv'}")
    print(aggregate)


if __name__ == "__main__":
    main()
