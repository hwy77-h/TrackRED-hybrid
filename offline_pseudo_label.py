from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from zerotune.io_utils import read_mha, write_prediction
from zerotune.mask_ops import iou


def _load_mask(path: Path) -> tuple[np.ndarray, object]:
    arr, image = read_mha(path)
    return (arr > 0).astype(np.uint8), image


def _case_agreement(forward: np.ndarray, backward: np.ndarray, cotracker: np.ndarray | None, threshold: float):
    n_frames = min(forward.shape[2], backward.shape[2], cotracker.shape[2] if cotracker is not None else forward.shape[2])
    pseudo = np.zeros(forward[:, :, :n_frames].shape, dtype=np.uint8)
    rows = []
    for frame_idx in range(n_frames):
        f = forward[:, :, frame_idx]
        b = backward[:, :, frame_idx]
        fb_iou = iou(f, b)
        fc_iou = ""
        bc_iou = ""
        high_confidence = fb_iou >= threshold
        if cotracker is not None:
            c = cotracker[:, :, frame_idx]
            fc_iou = iou(f, c)
            bc_iou = iou(b, c)
            high_confidence = high_confidence and fc_iou >= threshold and bc_iou >= threshold
        if high_confidence:
            pseudo[:, :, frame_idx] = np.logical_and(f > 0, b > 0).astype(np.uint8)
            if cotracker is not None:
                pseudo[:, :, frame_idx] = np.logical_and(pseudo[:, :, frame_idx] > 0, cotracker[:, :, frame_idx] > 0)
        rows.append(
            {
                "frame_idx": frame_idx,
                "forward_backward_iou": float(fb_iou),
                "forward_cotracker_iou": "" if fc_iou == "" else float(fc_iou),
                "backward_cotracker_iou": "" if bc_iou == "" else float(bc_iou),
                "high_confidence": bool(high_confidence),
                "pseudo_area": int(pseudo[:, :, frame_idx].sum()),
            }
        )
    return pseudo.astype(np.uint8), rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build offline high-confidence pseudo labels from branch agreement.")
    parser.add_argument("--forward", type=Path, required=True, help="Forward causal SAM2 mask series.")
    parser.add_argument("--backward", type=Path, required=True, help="Offline backward/bidirectional mask series.")
    parser.add_argument("--cotracker", type=Path, default=None, help="Optional offline CoTracker mask series.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.90)
    args = parser.parse_args()

    forward, image = _load_mask(args.forward)
    backward, _ = _load_mask(args.backward)
    cotracker = None
    if args.cotracker is not None:
        cotracker, _ = _load_mask(args.cotracker)

    pseudo, rows = _case_agreement(forward, backward, cotracker, threshold=args.threshold)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_prediction(args.output_dir / "pseudo_label.mha", pseudo, image)

    csv_path = args.output_dir / "pseudo_label_confidence.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["frame_idx"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "n_frames": len(rows),
        "threshold": args.threshold,
        "high_confidence_frames": int(sum(1 for row in rows if row["high_confidence"])),
        "high_confidence_ratio": float(sum(1 for row in rows if row["high_confidence"]) / max(1, len(rows))),
        "has_cotracker": cotracker is not None,
    }
    with open(args.output_dir / "pseudo_label_case_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved pseudo labels to: {args.output_dir}")


if __name__ == "__main__":
    main()
