from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


KEY = ("dataset", "patient_id", "video_id", "object_class", "frame_idx")


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def key(row: dict) -> tuple[str, ...]:
    return tuple(str(row[k]) for k in KEY)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def summarize(rows: list[dict], group_field: str) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row[group_field])].append(row)
    out = []
    for name, items in sorted(groups.items()):
        deltas = [float(r["dice_delta"]) for r in items]
        out.append({
            group_field: name,
            "n": len(items),
            "mean_delta": mean(deltas),
            "positive": sum(d > 0 for d in deltas),
            "negative": sum(d < 0 for d in deltas),
            "worst_delta": min(deltas),
            "best_delta": max(deltas),
        })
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
    args = parser.parse_args()

    baseline = {key(row): row for row in read_csv(Path(args.baseline_frame_metrics))}
    method = {key(row): row for row in read_csv(Path(args.method_frame_metrics))}
    events = read_csv(Path(args.gate_events))

    rows = []
    for event in events:
        if event.get("selected_source") != "relocated_stable":
            continue
        k = key(event)
        if k not in baseline or k not in method:
            continue
        b = float(baseline[k]["dice"])
        m = float(method[k]["dice"])
        rows.append({
            **{field: event.get(field, "") for field in KEY},
            "gate_state": event.get("gate_state", ""),
            "reason_codes": event.get("reason_codes", ""),
            "relocated_selector_used": event.get("relocated_selector_used", ""),
            "baseline_dice": b,
            "method_dice": m,
            "dice_delta": m - b,
            "candidate_score_delta": float(event.get("candidate_score_relocated_stable") or 0)
            - float(event.get("candidate_score_medsam2") or 0),
            "relocated_vs_medsam2_iou": event.get("relocated_vs_medsam2_iou", ""),
            "relocated_vs_last_admitted_iou": event.get("relocated_vs_last_admitted_iou", ""),
        })

    prefix = Path(args.output_prefix)
    write_csv(prefix.with_suffix(".frames.csv"), rows)
    summary = [{
        "n_replaced": len(rows),
        "mean_delta": mean([float(r["dice_delta"]) for r in rows]),
        "positive": sum(float(r["dice_delta"]) > 0 for r in rows),
        "negative": sum(float(r["dice_delta"]) < 0 for r in rows),
        "worst_delta": min([float(r["dice_delta"]) for r in rows], default=float("nan")),
        "best_delta": max([float(r["dice_delta"]) for r in rows], default=float("nan")),
    }]
    write_csv(prefix.with_suffix(".summary.csv"), summary)
    write_csv(prefix.with_suffix(".by_object.csv"), summarize(rows, "object_class"))
    write_csv(prefix.with_suffix(".by_patient.csv"), summarize(rows, "patient_id"))
    print(
        "SUMMARY "
        f"n={summary[0]['n_replaced']} mean_delta={summary[0]['mean_delta']:.6f} "
        f"positive={summary[0]['positive']} negative={summary[0]['negative']} "
        f"worst={summary[0]['worst_delta']:.6f} best={summary[0]['best_delta']:.6f}"
    )


if __name__ == "__main__":
    main()
