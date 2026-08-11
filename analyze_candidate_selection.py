from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from zerotune.external_datasets import ExternalVideoCase, read_manifest
from zerotune.metrics import binary_dice


FRAME_FIELDS = (
    "dataset",
    "patient_id",
    "video_id",
    "object_class",
    "split",
    "frame_idx",
    "gate_state",
    "reason_codes",
    "primary_dice",
    "assistant_dice",
    "assistant_minus_primary",
    "primary_assistant_iou",
    "oracle_source",
    "oracle_dice",
)

SUMMARY_FIELDS = (
    "subset",
    "n_frames",
    "primary_mean_dice",
    "assistant_mean_dice",
    "oracle_mean_dice",
    "assistant_better_rate",
    "assistant_worse_rate",
    "mean_assistant_minus_primary",
)


def _case_slug(case: ExternalVideoCase) -> Path:
    safe = lambda value: "".join(char if char.isalnum() or char in "-_." else "_" for char in value)
    return Path(safe(case.dataset)) / safe(case.patient_id) / safe(case.video_id) / f"{safe(case.object_class)}.npz"


def _load_mask(path: Path) -> np.ndarray:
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


def _read_gate_events(path: Path) -> dict[tuple[str, str, str, str, int], dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result = {}
    for row in rows:
        key = (
            row["dataset"],
            row["patient_id"],
            row["video_id"],
            row["object_class"],
            int(row["frame_idx"]),
        )
        result[key] = row
    return result


def _summarize(name: str, rows: list[dict]) -> dict:
    if not rows:
        return {
            "subset": name,
            "n_frames": 0,
            "primary_mean_dice": float("nan"),
            "assistant_mean_dice": float("nan"),
            "oracle_mean_dice": float("nan"),
            "assistant_better_rate": float("nan"),
            "assistant_worse_rate": float("nan"),
            "mean_assistant_minus_primary": float("nan"),
        }
    primary = np.asarray([float(row["primary_dice"]) for row in rows], dtype=np.float64)
    assistant = np.asarray([float(row["assistant_dice"]) for row in rows], dtype=np.float64)
    oracle = np.asarray([float(row["oracle_dice"]) for row in rows], dtype=np.float64)
    delta = assistant - primary
    return {
        "subset": name,
        "n_frames": len(rows),
        "primary_mean_dice": float(np.mean(primary)),
        "assistant_mean_dice": float(np.mean(assistant)),
        "oracle_mean_dice": float(np.mean(oracle)),
        "assistant_better_rate": float(np.mean(delta > 1e-6)),
        "assistant_worse_rate": float(np.mean(delta < -1e-6)),
        "mean_assistant_minus_primary": float(np.mean(delta)),
    }


def analyze(args: argparse.Namespace) -> None:
    cases = [case for case in read_manifest(args.manifest, require_files=True) if case.split == args.split]
    if args.classes:
        wanted = set(args.classes)
        cases = [case for case in cases if case.object_class in wanted]
    gate_events = _read_gate_events(Path(args.gate_events))
    rows = []
    for case in cases:
        primary = _load_prediction(Path(args.predictions_root), args.primary_method, case)
        assistant = _load_prediction(Path(args.predictions_root), args.assistant_method, case)
        prompt_frame_idx = min(case.annotated_frame_indices)
        for position, frame in enumerate(case.frames):
            if frame.label_path is None:
                continue
            if frame.frame_idx == prompt_frame_idx and not args.include_prompt_frame:
                continue
            event = gate_events.get((case.dataset, case.patient_id, case.video_id, case.object_class, frame.frame_idx))
            if args.gated_only and (event is None or event.get("gate_state") == "green"):
                continue
            gt = _load_mask(frame.label_path)
            primary_dice = binary_dice(primary[position], gt)
            assistant_dice = binary_dice(assistant[position], gt)
            if assistant_dice > primary_dice:
                oracle_source = args.assistant_method
                oracle_dice = assistant_dice
            else:
                oracle_source = args.primary_method
                oracle_dice = primary_dice
            rows.append({
                "dataset": case.dataset,
                "patient_id": case.patient_id,
                "video_id": case.video_id,
                "object_class": case.object_class,
                "split": case.split,
                "frame_idx": frame.frame_idx,
                "gate_state": "" if event is None else event.get("gate_state", ""),
                "reason_codes": "" if event is None else event.get("reason_codes", ""),
                "primary_dice": primary_dice,
                "assistant_dice": assistant_dice,
                "assistant_minus_primary": assistant_dice - primary_dice,
                "primary_assistant_iou": binary_dice(primary[position], assistant[position]),
                "oracle_source": oracle_source,
                "oracle_dice": oracle_dice,
            })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FRAME_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summaries = [_summarize("all_selected", rows)]
    yellow_rows = [row for row in rows if row["gate_state"] == "yellow"]
    if yellow_rows:
        summaries.append(_summarize("yellow", yellow_rows))
    red_rows = [row for row in rows if row["gate_state"] == "red"]
    if red_rows:
        summaries.append(_summarize("red", red_rows))
    with output.with_suffix(".summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summaries)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze whether assistant candidates can improve gated frames")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--predictions-root", required=True)
    parser.add_argument("--primary-method", default="medsam2")
    parser.add_argument("--assistant-method", default="sam2")
    parser.add_argument("--gate-events", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--gated-only", action="store_true")
    parser.add_argument("--include-prompt-frame", action="store_true")
    parser.add_argument("--output", required=True)
    return parser


def main() -> None:
    analyze(build_parser().parse_args())


if __name__ == "__main__":
    main()
