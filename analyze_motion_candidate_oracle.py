from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from analyze_candidate_selection import _case_slug, _load_mask, _load_prediction, _read_gate_events
from zerotune.external_datasets import read_manifest
from zerotune.medsam2_runner import _load_image
from zerotune.metrics import binary_dice
from zerotune.motion_relocation import relocate_mask_by_phase, to_grayscale_array


FIELDS = (
    "dataset", "patient_id", "video_id", "object_class", "frame_idx", "gate_state",
    "primary_dice", "assistant_dice", "relocated_dice", "oracle_source", "oracle_dice",
    "relocated_minus_primary", "relocated_shift_dy", "relocated_shift_dx", "relocated_confidence",
)


SUMMARY_FIELDS = (
    "subset", "n_frames", "primary_mean_dice", "assistant_mean_dice", "relocated_mean_dice",
    "oracle_mean_dice", "relocated_better_rate", "assistant_better_rate",
    "mean_relocated_minus_primary",
)


def _summarize(subset: str, rows: list[dict]) -> dict:
    if not rows:
        return {field: (subset if field == "subset" else float("nan")) for field in SUMMARY_FIELDS}
    primary = np.asarray([float(row["primary_dice"]) for row in rows], dtype=np.float64)
    assistant = np.asarray([float(row["assistant_dice"]) for row in rows], dtype=np.float64)
    relocated = np.asarray([float(row["relocated_dice"]) for row in rows], dtype=np.float64)
    oracle = np.asarray([float(row["oracle_dice"]) for row in rows], dtype=np.float64)
    return {
        "subset": subset,
        "n_frames": len(rows),
        "primary_mean_dice": float(primary.mean()),
        "assistant_mean_dice": float(assistant.mean()),
        "relocated_mean_dice": float(relocated.mean()),
        "oracle_mean_dice": float(oracle.mean()),
        "relocated_better_rate": float(np.mean(relocated > primary + 1e-6)),
        "assistant_better_rate": float(np.mean(assistant > primary + 1e-6)),
        "mean_relocated_minus_primary": float(np.mean(relocated - primary)),
    }


def analyze(args: argparse.Namespace) -> None:
    root = Path(args.predictions_root)
    gate_events = _read_gate_events(Path(args.gate_events))
    rows: list[dict] = []
    cases = [case for case in read_manifest(args.manifest, require_files=True) if case.split == args.split]
    if args.classes:
        wanted = set(args.classes)
        cases = [case for case in cases if case.object_class in wanted]

    for case in cases:
        primary = _load_prediction(root, args.primary_method, case)
        assistant = _load_prediction(root, args.assistant_method, case)
        frame_cache: dict[int, np.ndarray] = {}

        def frame_image(position: int) -> np.ndarray:
            if position not in frame_cache:
                frame_cache[position] = to_grayscale_array(_load_image(case.frames[position].frame_path))
            return frame_cache[position]

        prompt_frame_idx = min(case.annotated_frame_indices)
        prompt_position = next(i for i, frame in enumerate(case.frames) if frame.frame_idx == prompt_frame_idx)
        last_admitted_position = prompt_position
        last_admitted_mask = primary[prompt_position].copy()
        for position, frame in enumerate(case.frames):
            event = gate_events.get((case.dataset, case.patient_id, case.video_id, case.object_class, frame.frame_idx))
            if frame.label_path is not None and frame.frame_idx != prompt_frame_idx:
                if event is not None and (not args.gated_only or event.get("gate_state") != "green"):
                    relocated, estimate = relocate_mask_by_phase(
                        frame_image(last_admitted_position),
                        frame_image(position),
                        last_admitted_mask,
                    )
                    gt = _load_mask(frame.label_path)
                    values = {
                        args.primary_method: binary_dice(primary[position], gt),
                        args.assistant_method: binary_dice(assistant[position], gt),
                        "relocated_stable": binary_dice(relocated, gt),
                    }
                    oracle_source, oracle_dice = max(values.items(), key=lambda item: item[1])
                    rows.append({
                        "dataset": case.dataset,
                        "patient_id": case.patient_id,
                        "video_id": case.video_id,
                        "object_class": case.object_class,
                        "frame_idx": frame.frame_idx,
                        "gate_state": event.get("gate_state", ""),
                        "primary_dice": values[args.primary_method],
                        "assistant_dice": values[args.assistant_method],
                        "relocated_dice": values["relocated_stable"],
                        "oracle_source": oracle_source,
                        "oracle_dice": oracle_dice,
                        "relocated_minus_primary": values["relocated_stable"] - values[args.primary_method],
                        "relocated_shift_dy": estimate.dy,
                        "relocated_shift_dx": estimate.dx,
                        "relocated_confidence": estimate.confidence,
                    })
            if event is not None and str(event.get("memory_written", "")).lower() == "true":
                last_admitted_position = position
                last_admitted_mask = primary[position].copy()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summaries = [_summarize("all_selected", rows)]
    yellow_rows = [row for row in rows if row["gate_state"] == "yellow"]
    if yellow_rows:
        summaries.append(_summarize("yellow", yellow_rows))
    with output.with_suffix(".summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summaries)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Oracle analysis for internally relocated stable-mask candidates")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--predictions-root", required=True)
    parser.add_argument("--primary-method", default="medsam2")
    parser.add_argument("--assistant-method", default="sam2")
    parser.add_argument("--gate-events", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--gated-only", action="store_true")
    parser.add_argument("--output", required=True)
    return parser


def main() -> None:
    analyze(build_parser().parse_args())


if __name__ == "__main__":
    main()
