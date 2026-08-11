from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


KEY = ("dataset", "patient_id", "video_id", "object_class", "frame_idx")


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def key(row: dict) -> tuple[str, ...]:
    return tuple(str(row[field]) for field in KEY)


def to_float(value: str | None, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def view_from_video(video_id: str) -> str:
    if "2CH" in video_id:
        return "2CH"
    if "4CH" in video_id:
        return "4CH"
    return ""


def classify_failure(event: dict, delta: float) -> str:
    selected = event.get("selected_source", "")
    obj = event.get("object_class", "")
    reasons = event.get("reason_codes", "")
    relocated_iou = to_float(event.get("relocated_vs_medsam2_iou"), -1.0)
    selector_used = event.get("relocated_selector_used", "")
    prev_iou = to_float(event.get("prev_iou"), 1.0)
    assistant_iou = to_float(event.get("assistant_iou"), 1.0)

    labels: list[str] = []
    if selected == "relocated_stable":
        labels.append("relocation_false_positive")
        if relocated_iou >= 0 and relocated_iou < 0.72:
            labels.append("over_relocation_low_primary_iou")
        if selector_used == "True":
            labels.append("selector_false_positive")
    elif selected == "sam2":
        labels.append("sam2_fallback_false_positive")
    elif selected == "last_stable":
        labels.append("stale_mask_false_positive")
    else:
        labels.append("medsam2_degraded_by_gate_or_memory")

    if obj == "myocardium":
        labels.append("myocardium_topology_sensitive")
    if "assistant_disagreement" in reasons or assistant_iou < 0.75:
        labels.append("assistant_disagreement_case")
    if prev_iou < 0.5:
        labels.append("temporal_instability")
    if delta <= -0.2:
        labels.append("severe_harm")
    return ";".join(labels)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def summarize(rows: list[dict], group_fields: tuple[str, ...]) -> list[dict]:
    groups: dict[tuple[str, ...], list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(str(row[field]) for field in group_fields)].append(row)
    out = []
    for group_key, items in sorted(groups.items()):
        deltas = [float(row["dice_delta"]) for row in items]
        record = {field: value for field, value in zip(group_fields, group_key)}
        record.update({
            "n_failures": len(items),
            "mean_delta": mean(deltas),
            "worst_delta": min(deltas),
            "mean_baseline_dice": mean([float(row["baseline_dice"]) for row in items]),
            "mean_method_dice": mean([float(row["method_dice"]) for row in items]),
            "severe_harm": sum(float(row["dice_delta"]) <= -0.2 for row in items),
        })
        out.append(record)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else ["empty"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-frame-metrics", required=True)
    parser.add_argument("--method-frame-metrics", required=True)
    parser.add_argument("--gate-events", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--min-harm", type=float, default=1e-6)
    args = parser.parse_args()

    baseline = {key(row): row for row in read_csv(Path(args.baseline_frame_metrics))}
    method = {key(row): row for row in read_csv(Path(args.method_frame_metrics))}
    events = {key(row): row for row in read_csv(Path(args.gate_events))}

    rows: list[dict] = []
    for k, method_row in method.items():
        if k not in baseline:
            continue
        b = to_float(baseline[k].get("dice"))
        m = to_float(method_row.get("dice"))
        delta = m - b
        if delta >= -args.min_harm:
            continue
        event = events.get(k, {})
        dataset, patient_id, video_id, object_class, frame_idx = k
        record = {
            "dataset": dataset,
            "patient_id": patient_id,
            "video_id": video_id,
            "view": view_from_video(video_id),
            "object_class": object_class,
            "frame_idx": frame_idx,
            "baseline_dice": b,
            "method_dice": m,
            "dice_delta": delta,
            "failure_type": classify_failure({**event, "object_class": object_class}, delta),
            "gate_state": event.get("gate_state", ""),
            "reason_codes": event.get("reason_codes", ""),
            "selected_source": event.get("selected_source", ""),
            "relocated_selector_used": event.get("relocated_selector_used", ""),
            "memory_written": event.get("memory_written", ""),
            "assistant_iou": event.get("assistant_iou", ""),
            "prev_iou": event.get("prev_iou", ""),
            "area_ratio": event.get("area_ratio", ""),
            "center_jump_normalized": event.get("center_jump_normalized", ""),
            "relocated_vs_medsam2_iou": event.get("relocated_vs_medsam2_iou", ""),
            "relocated_vs_last_admitted_iou": event.get("relocated_vs_last_admitted_iou", ""),
            "candidate_score_medsam2": event.get("candidate_score_medsam2", ""),
            "candidate_score_sam2": event.get("candidate_score_sam2", ""),
            "candidate_score_relocated_stable": event.get("candidate_score_relocated_stable", ""),
        }
        rows.append(record)

    rows.sort(key=lambda row: float(row["dice_delta"]))
    prefix = Path(args.output_prefix)
    write_csv(prefix.with_suffix(".frames.csv"), rows)
    write_csv(prefix.with_suffix(".by_object.csv"), summarize(rows, ("object_class",)))
    write_csv(prefix.with_suffix(".by_patient.csv"), summarize(rows, ("patient_id",)))
    write_csv(prefix.with_suffix(".by_view_object.csv"), summarize(rows, ("view", "object_class")))

    type_counts = Counter()
    for row in rows:
        for label in str(row["failure_type"]).split(";"):
            type_counts[label] += 1
    write_csv(prefix.with_suffix(".failure_types.csv"), [
        {"failure_type": name, "count": count} for name, count in sorted(type_counts.items(), key=lambda x: (-x[1], x[0]))
    ])

    print(
        "SUMMARY "
        f"failures={len(rows)} mean_delta={mean([float(r['dice_delta']) for r in rows]):.6f} "
        f"worst={min([float(r['dice_delta']) for r in rows], default=float('nan')):.6f} "
        f"severe={sum(float(r['dice_delta']) <= -0.2 for r in rows)}"
    )


if __name__ == "__main__":
    main()
