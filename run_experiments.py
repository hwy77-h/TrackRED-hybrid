from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from zerotune.io_utils import SPLITS


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = PROJECT_ROOT.parent / "Reproduce" / "data"
DEFAULT_CASES = ["A_001", "A_003", "A_004", "A_005", "A_006"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the fixed TrackRAD-ZeroTune local experiment set.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--split", choices=sorted(SPLITS), default="training")
    parser.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs_experiments")
    parser.add_argument("--work-dir", type=Path, default=PROJECT_ROOT / "work_experiments")
    parser.add_argument("--save-intermediates", action="store_true")
    args = parser.parse_args()

    rows = []
    for case in args.cases:
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "local_run.py"),
            "--dataset-root",
            str(args.dataset_root),
            "--split",
            args.split,
            "--case",
            case,
            "--device",
            args.device,
            "--output-dir",
            str(args.output_dir),
            "--work-dir",
            str(args.work_dir),
        ]
        if args.max_frames:
            cmd.extend(["--max-frames", str(args.max_frames)])
        if args.save_intermediates:
            cmd.append("--save-intermediates")
        subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
        metrics_path = args.output_dir / case / "metrics.json"
        with open(metrics_path, "r", encoding="utf-8") as f:
            rows.append(json.load(f))

    summary_path = args.output_dir / "summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved experiment summary to: {summary_path}")


if __name__ == "__main__":
    main()
