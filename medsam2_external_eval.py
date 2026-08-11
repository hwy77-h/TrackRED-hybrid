from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import platform
from dataclasses import asdict, dataclass
from itertools import combinations, product
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from scipy.stats import wilcoxon

from zerotune.external_datasets import (
    ExternalVideoCase,
    assign_patient_splits,
    read_manifest,
    validate_causal_prompt,
    write_manifest,
)
from zerotune.drift import GenericGateConfig
from zerotune.medsam2_safety import HybridSafetyLayer, SafetyConfig
from zerotune.metrics import binary_dice, frame_metric_record, holm_adjust, patient_bootstrap_ci, summarize_frame_records


FRAME_FIELDS = (
    "dataset", "patient_id", "video_id", "object_class", "split", "method",
    "frame_idx", "dice", "center_distance_px", "center_distance_normalized",
    "hd95_px", "masd_px", "hd95_mm", "masd_mm",
)
GATE_FIELDS = (
    "dataset", "patient_id", "video_id", "frame_idx", "object_class",
    "gate_state", "reason_codes", "selected_source", "fallback_used",
    "memory_written", "memory_policy", "unresolved_red", "runtime_ms",
    "area", "area_ratio", "seed_area_ratio", "prev_iou", "center_jump_normalized",
    "anchor_iou", "anchor_center_jump_normalized", "largest_component_ratio",
    "assistant_iou", "relocated_vs_medsam2_iou", "relocated_vs_last_admitted_iou", "relocated_area_ratio", "recovery_score", "yellow_recovery",
    "relocated_selector_used", "candidate_score_medsam2", "candidate_score_sam2", "candidate_score_relocated_stable", "candidate_score_last_stable",
    "selected_candidate_score", "selected_candidate_continuity_score", "selected_candidate_area_score",
    "selected_candidate_component_score", "selected_candidate_motion_score", "selected_candidate_boundary_score",
    "selected_candidate_hole_score", "selected_candidate_source_penalty",
)


@dataclass
class RunnerResult:
    masks: np.ndarray
    gate_events: list[dict]
    metadata: dict


def _case_slug(case: ExternalVideoCase) -> Path:
    safe = lambda value: "".join(char if char.isalnum() or char in "-_." else "_" for char in value)
    return Path(safe(case.dataset)) / safe(case.patient_id) / safe(case.video_id) / f"{safe(case.object_class)}.npz"


def _load_mask(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        value = np.load(path)
    elif suffix == ".npz":
        archive = np.load(path)
        key = "mask" if "mask" in archive else archive.files[0]
        value = archive[key]
    else:
        value = np.asarray(Image.open(path))
    while value.ndim > 2:
        value = value[..., 0]
    return (value > 0).astype(np.uint8)


def _normalize_video(masks: np.ndarray, frame_count: int) -> np.ndarray:
    masks = np.asarray(masks)
    if masks.ndim != 3:
        raise ValueError(f"runner masks must be 3D, got {masks.shape}")
    if masks.shape[0] == frame_count:
        result = masks
    elif masks.shape[2] == frame_count:
        result = np.moveaxis(masks, 2, 0)
    else:
        raise ValueError(f"prediction has no axis matching {frame_count} frames: {masks.shape}")
    return (result > 0).astype(np.uint8)


def _load_runner(spec: str) -> Callable:
    if ":" not in spec:
        raise ValueError("runner must use module:function syntax")
    module_name, function_name = spec.split(":", 1)
    function = getattr(importlib.import_module(module_name), function_name, None)
    if not callable(function):
        raise ValueError(f"runner {spec!r} is not callable")
    return function


def _coerce_runner_result(value: object, frame_count: int) -> RunnerResult:
    if isinstance(value, RunnerResult):
        result = value
    elif isinstance(value, dict):
        result = RunnerResult(
            masks=np.asarray(value["masks"]),
            gate_events=list(value.get("gate_events", [])),
            metadata=dict(value.get("metadata", {})),
        )
    else:
        result = RunnerResult(np.asarray(value), [], {})
    result.masks = _normalize_video(result.masks, frame_count)
    return result


def _write_csv(path: Path, rows: list[dict], fieldnames: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command_prepare(args: argparse.Namespace) -> None:
    cases = read_manifest(args.input_manifest, require_files=args.check_files)
    cases = assign_patient_splits(cases, seed=args.seed, preserve_existing=not args.replace_splits)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "split_manifest.csv"
    write_manifest(cases, manifest_path)
    counts: dict[str, int] = {}
    patients: dict[str, set[str]] = {}
    for case in cases:
        counts[case.split] = counts.get(case.split, 0) + 1
        patients.setdefault(case.split, set()).add(case.patient_id)
    summary = {
        "seed": args.seed,
        "cases_by_split": counts,
        "patients_by_split": {key: len(value) for key, value in patients.items()},
        "manifest_sha256": _file_sha256(manifest_path),
    }
    (output_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def command_infer(args: argparse.Namespace) -> None:
    cases = [case for case in read_manifest(args.manifest, require_files=True) if case.split == args.split]
    runner = _load_runner(args.runner)
    output_root = Path(args.output_dir)
    all_events: list[dict] = []
    runner_metadata: list[dict] = []
    for case in cases:
        annotated = case.annotated_frame_indices
        if not annotated:
            raise ValueError(f"{case.video_id} has no annotated prompt frame")
        prompt_idx = min(annotated)
        if args.require_future_label:
            validate_causal_prompt(case, prompt_idx)
        result = _coerce_runner_result(runner(case, prompt_idx, args), len(case.frames))
        destination = output_root / args.method / _case_slug(case)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination, masks=result.masks, prompt_frame_idx=prompt_idx)
        for event in result.gate_events:
            event = dict(event)
            event.update({
                "dataset": case.dataset, "patient_id": case.patient_id,
                "video_id": case.video_id, "object_class": case.object_class,
            })
            all_events.append(event)
        runner_metadata.append({"case": str(_case_slug(case)), **result.metadata})
    method_dir = output_root / args.method
    _write_csv(method_dir / "gate_events.csv", all_events, GATE_FIELDS)
    _write_csv(method_dir / f"gate_events.{args.split}.csv", all_events, GATE_FIELDS)
    manifest = {
        "method": args.method,
        "runner": args.runner,
        "split": args.split,
        "args": vars(args),
        "manifest_sha256": _file_sha256(Path(args.manifest)),
        "python": platform.python_version(),
        "seed": args.seed,
        "runner_metadata": runner_metadata,
    }
    manifest_text = json.dumps(manifest, indent=2, default=str)
    (method_dir / "run_manifest.json").write_text(manifest_text, encoding="utf-8")
    (method_dir / f"run_manifest.{args.split}.json").write_text(
        manifest_text, encoding="utf-8"
    )


def command_evaluate(args: argparse.Namespace) -> None:
    cases = [case for case in read_manifest(args.manifest) if case.split == args.split]
    frame_rows: list[dict] = []
    case_rows: list[dict] = []
    root = Path(args.predictions_root)
    for case in cases:
        prompt_frame_idx = min(case.annotated_frame_indices)
        path = root / args.method / _case_slug(case)
        if not path.is_file():
            if args.allow_missing:
                continue
            raise FileNotFoundError(path)
        archive = np.load(path)
        masks = _normalize_video(archive["masks"], len(case.frames))
        rows = []
        for position, frame in enumerate(case.frames):
            if frame.label_path is None:
                continue
            if frame.frame_idx == prompt_frame_idx and not getattr(args, "include_prompt_frame", False):
                continue
            gt = _load_mask(frame.label_path)
            metric = frame_metric_record(masks[position], gt, case.pixel_spacing)
            row = {
                "dataset": case.dataset, "patient_id": case.patient_id,
                "video_id": case.video_id, "object_class": case.object_class,
                "split": case.split, "method": args.method, "frame_idx": frame.frame_idx,
                **metric,
            }
            rows.append(row)
            frame_rows.append(row)
        case_rows.append({
            "dataset": case.dataset, "patient_id": case.patient_id,
            "video_id": case.video_id, "object_class": case.object_class,
            "split": case.split, "method": args.method, **summarize_frame_records(rows),
        })
    output = Path(args.output_dir)
    _write_csv(output / "frame_metrics.csv", frame_rows, FRAME_FIELDS)
    case_fields = tuple(dict.fromkeys(key for row in case_rows for key in row))
    _write_csv(output / "case_metrics.csv", case_rows, case_fields)
    _write_summaries(frame_rows, case_rows, output)


    failure_rows = [row for row in frame_rows if float(row["dice"]) < 0.5]
    _write_csv(output / "failure_cases.csv", failure_rows, FRAME_FIELDS)
def _write_summaries(frame_rows: list[dict], case_rows: list[dict], output: Path) -> None:
    dataset_rows = []
    for dataset in sorted({row["dataset"] for row in frame_rows}):
        subset = [row for row in frame_rows if row["dataset"] == dataset]
        patient_values = {}
        for patient in {row["patient_id"] for row in subset}:
            values = [float(row["dice"]) for row in subset if row["patient_id"] == patient]
            patient_values[patient] = float(np.mean(values))
        mean, low, high = patient_bootstrap_ci(patient_values)
        dataset_rows.append({
            "dataset": dataset, **summarize_frame_records(subset),
            "patient_macro_dice": mean, "dice_ci95_low": low, "dice_ci95_high": high,
        })
    fields = tuple(dict.fromkeys(key for row in dataset_rows for key in row))
    _write_csv(output / "summary_by_dataset.csv", dataset_rows, fields)
    if frame_rows:
        method = frame_rows[0]["method"]
        summary = {"method": method, **summarize_frame_records(frame_rows), "n_cases": len(case_rows)}
        _write_csv(output / "summary_by_method.csv", [summary], tuple(summary))


def command_report(args: argparse.Namespace) -> None:
    rows = []
    sources = [args.frame_metrics] if isinstance(args.frame_metrics, str) else args.frame_metrics
    for source_value in sources:
        source = Path(source_value)
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        row["dice"] = float(row["dice"])
        grouped.setdefault((row["dataset"], row["method"]), []).append(row)
    lines = ["# MedSAM2 x Hybrid external evaluation", "", "| Dataset | Method | Frames | Mean Dice | Dice<0.8 | Dice<0.5 |", "|---|---:|---:|---:|---:|---:|"]
    for (dataset, method), subset in sorted(grouped.items()):
        summary = summarize_frame_records(subset)
        lines.append(
            f"| {dataset} | {method} | {summary['n_frames']} | {summary['mean_dice']:.4f} | "
            f"{summary['dice_below_0_8_rate']:.4f} | {summary['catastrophic_rate']:.4f} |"
        )

    statistic_rows = []
    raw_p_values = []
    for dataset in sorted({key[0] for key in grouped}):
        methods = sorted(key[1] for key in grouped if key[0] == dataset)
        patient_means = {}
        for method in methods:
            subset = grouped[(dataset, method)]
            values = {}
            for patient in {row["patient_id"] for row in subset}:
                values[patient] = float(np.mean([
                    float(row["dice"]) for row in subset if row["patient_id"] == patient
                ]))
            patient_means[method] = values
        for first, second in combinations(methods, 2):
            common = sorted(set(patient_means[first]) & set(patient_means[second]))
            if len(common) < 2:
                continue
            left = np.asarray([patient_means[first][patient] for patient in common])
            right = np.asarray([patient_means[second][patient] for patient in common])
            if np.allclose(left, right):
                p_value = 1.0
            else:
                p_value = float(wilcoxon(left, right, zero_method="zsplit").pvalue)
            statistic_rows.append({
                "dataset": dataset, "method_a": first, "method_b": second,
                "n_patients": len(common), "mean_delta_b_minus_a": float(np.mean(right - left)),
                "p_value": p_value,
            })
            raw_p_values.append(p_value)
    adjusted = holm_adjust(raw_p_values)
    for row, value in zip(statistic_rows, adjusted):
        row["holm_adjusted_p"] = value
    if statistic_rows:
        _write_csv(output.with_suffix(".statistics.csv"), statistic_rows, tuple(statistic_rows[0]))
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")



def _load_prediction(root: Path, method: str, case: ExternalVideoCase) -> np.ndarray:
    path = root / method / _case_slug(case)
    if not path.is_file():
        raise FileNotFoundError(path)
    return _normalize_video(np.load(path)["masks"], len(case.frames))


def _score_gate_config(
    cases: list[ExternalVideoCase],
    predictions_root: Path,
    primary_method: str,
    assistant_method: str | None,
    gate_config: GenericGateConfig,
) -> tuple[float, float, int]:
    dices: list[float] = []
    baseline: list[float] = []
    for case in cases:
        primary = _load_prediction(predictions_root, primary_method, case)
        assistant = None if assistant_method is None else _load_prediction(predictions_root, assistant_method, case)
        annotated = case.annotated_frame_indices
        if not annotated:
            continue
        prompt_idx = min(annotated)
        seed_position = next(index for index, frame in enumerate(case.frames) if frame.frame_idx == prompt_idx)
        seed = _load_mask(case.frames[seed_position].label_path)
        layer = HybridSafetyLayer(SafetyConfig(gate=gate_config))
        layer.reset(seed)
        for position in range(seed_position + 1, len(case.frames)):
            frame = case.frames[position]
            decision = layer.process(
                frame.frame_idx,
                primary[position],
                None if assistant is None else assistant[position],
            )
            if frame.label_path is not None:
                gt = _load_mask(frame.label_path)
                dices.append(binary_dice(decision.output_mask, gt))
                baseline.append(binary_dice(primary[position], gt))
    if not dices:
        raise ValueError("calibration found no annotated frames after the prompt")
    return float(np.mean(dices)), float(np.mean(np.asarray(dices) < 0.5)), len(dices)


def command_calibrate(args: argparse.Namespace) -> None:
    if args.split == "test":
        raise ValueError("calibration is forbidden on the test split")
    cases = [case for case in read_manifest(args.manifest, require_files=True) if case.split == args.split]
    if not cases:
        raise ValueError(f"manifest has no {args.split} cases")
    root = Path(args.predictions_root)
    configs: list[GenericGateConfig] = []
    for yellow_iou, red_iou, yellow_jump, red_jump in product(
        (0.40, 0.50, 0.60), (0.10, 0.20, 0.30), (0.03, 0.04, 0.05), (0.08, 0.10, 0.12)
    ):
        if red_iou >= yellow_iou or red_jump <= yellow_jump:
            continue
        configs.append(GenericGateConfig(
            yellow_iou_min=yellow_iou,
            red_iou_max=red_iou,
            yellow_center_jump_max=yellow_jump,
            red_center_jump_max=red_jump,
        ))
    if not configs:
        raise RuntimeError("no valid gate configuration was generated")

    # Read each case once, then score every candidate in memory. The previous
    # config-first loop repeatedly loaded every NPZ and label for every grid
    # point, which made calibration dominated by disk I/O.
    score_lists: list[list[float]] = [[] for _ in configs]
    baseline_scores: list[float] = []
    for case in cases:
        primary = _load_prediction(root, args.primary_method, case)
        assistant = (
            None
            if args.assistant_method is None
            else _load_prediction(root, args.assistant_method, case)
        )
        prompt_idx = min(case.annotated_frame_indices)
        seed_position = next(
            index for index, frame in enumerate(case.frames) if frame.frame_idx == prompt_idx
        )
        seed = _load_mask(case.frames[seed_position].label_path)
        layers = [HybridSafetyLayer(SafetyConfig(gate=config)) for config in configs]
        for layer in layers:
            layer.reset(seed)

        for position in range(seed_position + 1, len(case.frames)):
            frame = case.frames[position]
            ground_truth = None if frame.label_path is None else _load_mask(frame.label_path)
            if ground_truth is not None:
                baseline_scores.append(binary_dice(primary[position], ground_truth))
            assistant_mask = None if assistant is None else assistant[position]
            for index, layer in enumerate(layers):
                decision = layer.process(frame.frame_idx, primary[position], assistant_mask)
                if ground_truth is not None:
                    score_lists[index].append(binary_dice(decision.output_mask, ground_truth))

    if not baseline_scores:
        raise ValueError("calibration found no annotated frames after the prompt")
    baseline_mean = float(np.mean(baseline_scores))
    rows = []
    best: tuple[tuple[float, float], GenericGateConfig] | None = None
    for config, dices in zip(configs, score_lists):
        if not dices:
            continue
        values = np.asarray(dices)
        mean_dice = float(np.mean(values))
        catastrophic_rate = float(np.mean(values < 0.5))
        n_frames = len(dices)
        allowed = mean_dice >= baseline_mean - 0.002
        rows.append({
            **asdict(config), "mean_dice": mean_dice, "catastrophic_rate": catastrophic_rate,
            "n_frames": n_frames, "within_regression_limit": allowed,
        })
        objective = (-catastrophic_rate, mean_dice) if allowed else (-1.0 - catastrophic_rate, mean_dice)
        if best is None or objective > best[0]:
            best = (objective, config)
    if best is None:
        raise RuntimeError("no valid gate configuration was evaluated")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    fields = tuple(dict.fromkeys(key for row in rows for key in row))
    _write_csv(output / "calibration_results.csv", rows, fields)
    frozen = {
        "split": args.split,
        "args": vars(args),
        "primary_method": args.primary_method,
        "assistant_method": args.assistant_method,
        "baseline_mean_dice": baseline_mean,
        "max_allowed_regression": 0.002,
        "gate": asdict(best[1]),
    }
    (output / "frozen_gate_config.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MedSAM2 x Hybrid external-data pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--input-manifest", required=True)
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument("--seed", type=int, default=20260721)
    prepare.add_argument("--check-files", action="store_true")
    prepare.add_argument("--replace-splits", action="store_true")
    prepare.set_defaults(func=command_prepare)

    infer = sub.add_parser("infer")
    infer.add_argument("--manifest", required=True)
    infer.add_argument("--output-dir", required=True)
    infer.add_argument("--method", required=True)
    infer.add_argument("--runner", required=True, help="module:function")
    infer.add_argument("--split", choices=("train", "val", "test"), default="test")
    infer.add_argument("--seed", type=int, default=20260721)
    infer.add_argument("--require-future-label", action="store_true")
    infer.add_argument("--model-repo")
    infer.add_argument("--model-commit")
    infer.add_argument("--model-config")
    infer.add_argument("--checkpoint")
    infer.add_argument("--device", default="cuda")
    infer.add_argument("--offload-state", action="store_true")
    infer.add_argument("--assistant-predictions-root")
    infer.add_argument("--assistant-method", default="sam2")
    infer.add_argument("--relocated-predictions-root")
    infer.add_argument("--relocated-method", default="relocated")
    infer.add_argument("--enable-internal-relocation", action="store_true")
    infer.add_argument("--prefer-relocated-on-disagreement", action="store_true")
    infer.add_argument("--enable-relocated-selector", action="store_true")
    infer.add_argument("--relocated-selector-min-score-delta", type=float, default=-0.1043)
    infer.add_argument("--relocated-selector-max-primary-iou", type=float, default=0.7993)
    infer.add_argument("--relocated-selector-min-primary-iou", type=float, default=0.0)
    infer.add_argument("--relocated-selector-min-stable-iou", type=float, default=1.0)
    infer.add_argument("--relocated-selector-min-frame-gap", type=int, default=3)
    infer.add_argument("--disable-recovery", action="store_true")
    infer.add_argument("--recover-yellow", action="store_true")
    infer.add_argument("--disable-memory-admission", action="store_true")
    infer.add_argument("--memory-policy", choices=("block_non_green", "selective_yellow"), default="block_non_green")
    infer.add_argument("--gate-config")

    infer.set_defaults(func=command_infer)

    calibrate = sub.add_parser("calibrate")
    calibrate.add_argument("--manifest", required=True)
    calibrate.add_argument("--predictions-root", required=True)
    calibrate.add_argument("--primary-method", default="medsam2")
    calibrate.add_argument("--assistant-method", default="sam2")
    calibrate.add_argument("--output-dir", required=True)
    calibrate.add_argument("--split", choices=("train", "val"), default="val")
    calibrate.set_defaults(func=command_calibrate)


    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--manifest", required=True)
    evaluate.add_argument("--predictions-root", required=True)
    evaluate.add_argument("--method", required=True)
    evaluate.add_argument("--output-dir", required=True)
    evaluate.add_argument("--split", choices=("train", "val", "test"), default="test")
    evaluate.add_argument("--include-prompt-frame", action="store_true")
    evaluate.add_argument("--allow-missing", action="store_true")
    evaluate.set_defaults(func=command_evaluate)

    report = sub.add_parser("report")
    report.add_argument("--frame-metrics", required=True, nargs="+")
    report.add_argument("--output", required=True)
    report.set_defaults(func=command_report)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()








