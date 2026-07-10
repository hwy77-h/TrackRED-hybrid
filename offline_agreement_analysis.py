from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from zerotune.io_utils import SPLITS, first_match, read_mha
from zerotune.mask_ops import iou
from zerotune.metrics import centroid_distances, dice_per_frame


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = Path(r"G:\dataset")


def _load_gt(dataset_root: Path, split: str, case: str) -> np.ndarray:
    case_dir = dataset_root / SPLITS[split] / case
    gt, _ = read_mha(first_match(case_dir / "targets", ["*labels.mha"]))
    return (gt > 0).astype(np.uint8)


def _safe_read_mask(path: Path) -> np.ndarray:
    arr, _ = read_mha(path)
    return (arr > 0).astype(np.uint8)


def _load_debug(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return {int(row["frame_idx"]): row for row in csv.DictReader(f)}


def _case_rows(args, split: str, case: str) -> tuple[list[dict], dict]:
    gt = _load_gt(args.dataset_root, split, case)
    zt = _safe_read_mask(args.eval_dir / split / case / "prediction.mha")
    forward = _safe_read_mask(args.eval_dir / split / case / "sam2_branch.mha")
    backward = _safe_read_mask(args.backward_dir / split / case / "backward_sam2.mha")
    debug = _load_debug(args.eval_dir / split / case / "fusion_debug.csv")

    n_frames = min(gt.shape[2], zt.shape[2], forward.shape[2], backward.shape[2])
    zt_dice = dice_per_frame(zt[:, :, :n_frames], gt[:, :, :n_frames])
    forward_dice = dice_per_frame(forward[:, :, :n_frames], gt[:, :, :n_frames])
    backward_dice = dice_per_frame(backward[:, :, :n_frames], gt[:, :, :n_frames])
    zt_cd = centroid_distances(zt[:, :, :n_frames], gt[:, :, :n_frames])
    forward_cd = centroid_distances(forward[:, :, :n_frames], gt[:, :, :n_frames])
    backward_cd = centroid_distances(backward[:, :, :n_frames], gt[:, :, :n_frames])

    rows: list[dict] = []
    for frame_idx in range(n_frames):
        z = zt[:, :, frame_idx]
        f = forward[:, :, frame_idx]
        b = backward[:, :, frame_idx]
        g = gt[:, :, frame_idx]
        fb_iou = iou(f, b)
        zf_iou = iou(z, f)
        zb_iou = iou(z, b)
        branch_scores = {
            "zerotune": zt_dice[frame_idx],
            "forward_sam2": forward_dice[frame_idx],
            "backward_sam2": backward_dice[frame_idx],
        }
        best_source = max(branch_scores, key=branch_scores.get)
        best_dice = branch_scores[best_source]
        row = debug.get(frame_idx, {})
        rows.append(
            {
                "split": split,
                "case": case,
                "frame_idx": frame_idx,
                "gt_area": int(g.sum()),
                "zerotune_area": int(z.sum()),
                "forward_area": int(f.sum()),
                "backward_area": int(b.sum()),
                "zerotune_dice": float(zt_dice[frame_idx]),
                "forward_dice": float(forward_dice[frame_idx]),
                "backward_dice": float(backward_dice[frame_idx]),
                "best_source": best_source,
                "best_dice": float(best_dice),
                "oracle_gain_over_zerotune": float(best_dice - zt_dice[frame_idx]),
                "zerotune_center_distance_px": float(zt_cd[frame_idx]),
                "forward_center_distance_px": float(forward_cd[frame_idx]),
                "backward_center_distance_px": float(backward_cd[frame_idx]),
                "forward_backward_iou": float(fb_iou),
                "zerotune_forward_iou": float(zf_iou),
                "zerotune_backward_iou": float(zb_iou),
                "fb_high_agreement": bool(fb_iou >= args.agreement_threshold),
                "gate_decision": row.get("decision", ""),
                "accepted_source": row.get("accepted_source", ""),
                "gate_reason": row.get("gate_reason", ""),
                "continuous_red_count": row.get("continuous_red_count", ""),
                "lost_mode": row.get("lost_mode", ""),
            }
        )

    df = pd.DataFrame(rows)
    summary = {
        "split": split,
        "case": case,
        "n_frames": int(n_frames),
        "mean_zerotune_dice": float(df["zerotune_dice"].mean()),
        "mean_forward_dice": float(df["forward_dice"].mean()),
        "mean_backward_dice": float(df["backward_dice"].mean()),
        "mean_oracle_best_dice": float(df["best_dice"].mean()),
        "oracle_gain_over_zerotune": float((df["best_dice"] - df["zerotune_dice"]).mean()),
        "mean_forward_backward_iou": float(df["forward_backward_iou"].mean()),
        "high_agreement_ratio": float(df["fb_high_agreement"].mean()),
        "frames_forward_better_by_0_2": int((df["forward_dice"] > df["zerotune_dice"] + 0.2).sum()),
        "frames_backward_better_by_0_2": int((df["backward_dice"] > df["zerotune_dice"] + 0.2).sum()),
        "frames_fb_agree_and_zt_bad": int(
            ((df["forward_backward_iou"] >= args.agreement_threshold) & (df["zerotune_dice"] < 0.5)).sum()
        ),
        "frames_all_branches_bad": int(
            ((df["zerotune_dice"] < 0.5) & (df["forward_dice"] < 0.5) & (df["backward_dice"] < 0.5)).sum()
        ),
    }
    for source, count in df["best_source"].value_counts().items():
        summary[f"best_source_{source}_frames"] = int(count)
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline forward/backward SAM2 agreement audit.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--eval-dir", type=Path, default=PROJECT_ROOT / "outputs_labeled_eval_full_cuda_reentry")
    parser.add_argument("--backward-dir", type=Path, default=PROJECT_ROOT / "outputs_offline_backward_reentry")
    parser.add_argument("--summary-csv", type=Path, default=PROJECT_ROOT / "outputs_labeled_eval_full_cuda_reentry" / "summary_by_case.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs_offline_agreement_reentry")
    parser.add_argument("--cases", nargs="+", default=None)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--agreement-threshold", type=float, default=0.90)
    args = parser.parse_args()

    summary = pd.read_csv(args.summary_csv)
    if args.cases:
        selected = summary[summary["case"].isin(set(args.cases))].copy()
    else:
        selected = summary.sort_values(["mean_dice", "mean_center_distance_px"], ascending=[True, False]).head(args.top_k)

    all_rows: list[dict] = []
    summary_rows: list[dict] = []
    for _, item in selected.iterrows():
        split = str(item["split"])
        case = str(item["case"])
        print(f"Agreement {split}/{case}")
        rows, case_summary = _case_rows(args, split, case)
        case_dir = args.output_dir / split / case
        case_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(case_dir / "agreement_per_frame.csv", index=False)
        with open(case_dir / "agreement_summary.json", "w", encoding="utf-8") as f:
            json.dump(case_summary, f, ensure_ascii=False, indent=2)
        all_rows.extend(rows)
        summary_rows.append(case_summary)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(args.output_dir / "agreement_summary_by_case.csv", index=False)
    pd.DataFrame(all_rows).to_csv(args.output_dir / "agreement_per_frame_all.csv", index=False)
    print(f"Saved agreement audit to: {args.output_dir}")


if __name__ == "__main__":
    main()
