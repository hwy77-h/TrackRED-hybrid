from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


SPLIT_DIRS = {
    "labeled_training": "trackrad2025_labeled_training_data",
    "labeled_pre_testing": "trackrad2025_labeled_pre-testing_data",
    "labeled_testing": "trackrad2025_labeled_testing_data",
    "unlabeled_training": "trackrad2025_unlabeled_training_data",
}


def _case_rows(split_name: str, split_dir: Path) -> list[dict]:
    rows = []
    if not split_dir.exists():
        return rows
    for case_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
        images_dir = case_dir / "images"
        targets_dir = case_dir / "targets"
        image_files = sorted(images_dir.glob("*.mha")) if images_dir.exists() else []
        first_labels = sorted(targets_dir.glob("*first_label*.mha")) if targets_dir.exists() else []
        labels = sorted(targets_dir.glob("*labels.mha")) if targets_dir.exists() else []
        frame_rate_files = sorted(case_dir.glob("frame-rate*.json"))
        region_files = sorted(case_dir.glob("scanned-region*.json"))
        rows.append(
            {
                "split": split_name,
                "case": case_dir.name,
                "image_mha_count": len(image_files),
                "has_first_label": bool(first_labels),
                "has_full_labels": bool(labels),
                "frame_rate_json_count": len(frame_rate_files),
                "scanned_region_json_count": len(region_files),
                "case_dir": str(case_dir),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit TrackRAD dataset availability and label coverage.")
    parser.add_argument("--dataset-root", type=Path, default=Path(r"G:\dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "reports")
    args = parser.parse_args()

    rows = []
    for split_name, dirname in SPLIT_DIRS.items():
        rows.extend(_case_rows(split_name, args.dataset_root / dirname))

    summary = {}
    for split_name in SPLIT_DIRS:
        split_rows = [row for row in rows if row["split"] == split_name]
        summary[split_name] = {
            "cases": len(split_rows),
            "cases_with_first_label": sum(bool(row["has_first_label"]) for row in split_rows),
            "cases_with_full_labels": sum(bool(row["has_full_labels"]) for row in split_rows),
            "cases_with_multiple_image_mha": sum(row["image_mha_count"] > 1 for row in split_rows),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "dataset_audit.csv"
    json_path = args.output_dir / "dataset_audit_summary.json"
    fields = [
        "split",
        "case",
        "image_mha_count",
        "has_first_label",
        "has_full_labels",
        "frame_rate_json_count",
        "scanned_region_json_count",
        "case_dir",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Saved audit CSV: {csv_path}")
    print(f"Saved audit summary: {json_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
