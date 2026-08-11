from __future__ import annotations

import argparse
import csv
from pathlib import Path

from zerotune.external_datasets import ExternalVideoCase, read_manifest, write_manifest


def _read_hard_rows(path: Path, top_k: int | None) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: float(row.get("hardness_score", 0.0)), reverse=True)
    return rows if top_k is None else rows[:top_k]


def _case_key(case: ExternalVideoCase) -> tuple[str, str, str, str]:
    return case.dataset, case.patient_id, case.video_id, case.object_class


def _row_key(row: dict) -> tuple[str, str, str, str]:
    return row["dataset"], row["patient_id"], row["video_id"], row["object_class"]


def subset_manifest(args: argparse.Namespace) -> None:
    cases = read_manifest(args.source_manifest, require_files=args.check_files)
    hard_rows = _read_hard_rows(Path(args.hard_cases), args.top_k)
    classes = None if args.classes is None else set(args.classes)
    if args.patient_scope:
        selected_patients = {(row["dataset"], row["patient_id"]) for row in hard_rows}
        selected = [
            case for case in cases
            if (case.dataset, case.patient_id) in selected_patients
            and (classes is None or case.object_class in classes)
        ]
    else:
        selected_keys = {_row_key(row) for row in hard_rows}
        selected = [
            case for case in cases
            if _case_key(case) in selected_keys
            and (classes is None or case.object_class in classes)
        ]
    if not selected:
        raise ValueError("hard-case selection produced an empty manifest")
    write_manifest(selected, args.output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a manifest subset from a hard-case ranking CSV")
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--hard-cases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--patient-scope", action="store_true", help="include all cases for selected patients")
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--check-files", action="store_true")
    return parser


def main() -> None:
    subset_manifest(build_parser().parse_args())


if __name__ == "__main__":
    main()
