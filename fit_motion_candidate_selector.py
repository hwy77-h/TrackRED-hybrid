from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


KEY_FIELDS = ("dataset", "patient_id", "video_id", "object_class", "frame_idx")


def _key(row: dict) -> tuple[str, str, str, str, str]:
    return tuple(str(row[field]) for field in KEY_FIELDS)


def _to_float(value: str | None, default: float = float("nan")) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _make_rows(oracle_path: Path, gate_events_path: Path) -> list[dict]:
    gate_by_key = {_key(row): row for row in _read_csv(gate_events_path)}
    rows: list[dict] = []
    for oracle in _read_csv(oracle_path):
        gate = gate_by_key.get(_key(oracle))
        if gate is None:
            continue
        primary_dice = _to_float(oracle.get("primary_dice"))
        relocated_dice = _to_float(oracle.get("relocated_dice"))
        rows.append(
            {
                **{field: oracle.get(field, "") for field in KEY_FIELDS},
                "gate_state": oracle.get("gate_state", ""),
                "primary_dice": primary_dice,
                "relocated_dice": relocated_dice,
                "oracle_source": oracle.get("oracle_source", ""),
                "relocated_better": relocated_dice > primary_dice + 1e-6,
                "score_delta": _to_float(gate.get("candidate_score_relocated_stable"))
                - _to_float(gate.get("candidate_score_medsam2")),
                "assistant_iou": _to_float(gate.get("assistant_iou")),
                "prev_iou": _to_float(gate.get("prev_iou")),
                "area_ratio": _to_float(gate.get("area_ratio")),
                "center_jump_normalized": _to_float(gate.get("center_jump_normalized")),
                "relocated_confidence": _to_float(oracle.get("relocated_confidence")),
                "relocated_vs_medsam2_iou": _to_float(gate.get("relocated_vs_medsam2_iou")),
                "relocated_vs_last_admitted_iou": _to_float(gate.get("relocated_vs_last_admitted_iou")),
                "relocated_area_ratio": _to_float(gate.get("relocated_area_ratio")),
                "relocated_shift_abs": abs(_to_float(oracle.get("relocated_shift_dy"), 0.0))
                + abs(_to_float(oracle.get("relocated_shift_dx"), 0.0)),
            }
        )
    return rows


def _safe_mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def _scan(rows: list[dict]) -> list[dict]:
    def thresholds(name: str) -> list[float]:
        values = np.asarray([row[name] for row in rows if np.isfinite(row[name])], dtype=np.float64)
        if values.size == 0:
            return [float("inf")]
        return sorted({round(float(np.quantile(values, q)), 4) for q in np.linspace(0.0, 1.0, 11)})

    score_deltas = thresholds("score_delta")
    max_primary_ious = thresholds("relocated_vs_medsam2_iou")
    min_stable_ious = thresholds("relocated_vs_last_admitted_iou")
    candidates: list[dict] = []
    baseline = _safe_mean([row["primary_dice"] for row in rows])
    for min_score_delta in score_deltas:
        for max_relocated_vs_medsam2_iou in max_primary_ious:
            for min_relocated_vs_last_admitted_iou in min_stable_ious:
                selected = [
                    row
                    for row in rows
                    if row["score_delta"] >= min_score_delta
                    and row["relocated_vs_medsam2_iou"] <= max_relocated_vs_medsam2_iou
                    and row["relocated_vs_last_admitted_iou"] >= min_relocated_vs_last_admitted_iou
                ]
                if not selected:
                    continue
                selected_ids = {id(row) for row in selected}
                chosen_dice = [
                    row["relocated_dice"] if id(row) in selected_ids else row["primary_dice"]
                    for row in rows
                ]
                selected_gain = [row["relocated_dice"] - row["primary_dice"] for row in selected]
                candidates.append(
                    {
                        "min_score_delta": min_score_delta,
                        "max_relocated_vs_medsam2_iou": max_relocated_vs_medsam2_iou,
                        "min_relocated_vs_last_admitted_iou": min_relocated_vs_last_admitted_iou,
                        "selected_frames": len(selected),
                        "precision": float(np.mean([row["relocated_better"] for row in selected])),
                        "mean_selected_gain": _safe_mean(selected_gain),
                        "mean_dice": _safe_mean(chosen_dice),
                        "mean_gain": _safe_mean(chosen_dice) - baseline,
                    }
                )
    return sorted(
        candidates,
        key=lambda row: (row["mean_gain"], row["precision"], row["selected_frames"]),
        reverse=True,
    )


def fit(args: argparse.Namespace) -> None:
    rows = _make_rows(Path(args.oracle), Path(args.gate_events))
    if args.gated_only:
        rows = [row for row in rows if row["gate_state"] != "green"]
    ranked = _scan(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "min_score_delta",
        "max_relocated_vs_medsam2_iou",
        "min_relocated_vs_last_admitted_iou",
        "selected_frames",
        "precision",
        "mean_selected_gain",
        "mean_dice",
        "mean_gain",
    )
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(ranked[: args.top_k])
    if ranked:
        best = ranked[0]
        print(
            "SUMMARY best "
            f"gain={best['mean_gain']:.6f} selected={best['selected_frames']} "
            f"precision={best['precision']:.3f} "
            f"score_delta>={best['min_score_delta']} "
            f"relocated_vs_medsam2_iou<={best['max_relocated_vs_medsam2_iou']} "
            f"relocated_vs_last_admitted_iou>={best['min_relocated_vs_last_admitted_iou']}"
        )
    else:
        print("SUMMARY no viable selector found")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", required=True)
    parser.add_argument("--gate-events", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gated-only", action="store_true")
    parser.add_argument("--top-k", type=int, default=50)
    fit(parser.parse_args())


if __name__ == "__main__":
    main()






