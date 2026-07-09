from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage import measure

from zerotune.io_utils import SPLITS, first_match, normalize_frame, read_mha
from zerotune.metrics import centroid_distances, dice_per_frame


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = Path(r"G:\dataset")
DEFAULT_EVAL_DIR = PROJECT_ROOT / "outputs_labeled_eval_full_cuda"


def _draw_contours(ax, mask: np.ndarray, color: str, linewidth: float, label: str | None = None) -> None:
    for idx, contour in enumerate(measure.find_contours(mask > 0, level=0.5)):
        ax.plot(contour[:, 1], contour[:, 0], color=color, linewidth=linewidth, label=label if idx == 0 else None)


def _load_case(dataset_root: Path, split: str, case: str):
    case_dir = dataset_root / SPLITS[split] / case
    frames, _ = read_mha(first_match(case_dir / "images", ["*_frames.mha", "*.mha"]))
    gt, _ = read_mha(first_match(case_dir / "targets", ["*labels.mha"]))
    return frames, gt


def _load_debug(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return {int(row["frame_idx"]): row for row in csv.DictReader(f)}


def _safe_float(value, default=np.nan) -> float:
    try:
        if value == "":
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _per_frame_rows(split: str, case: str, gt: np.ndarray, pred: np.ndarray, sam2: np.ndarray, debug: dict[int, dict]):
    zt_dice = dice_per_frame(pred, gt)
    sam2_dice = dice_per_frame(sam2, gt)
    zt_cd = centroid_distances(pred, gt)
    sam2_cd = centroid_distances(sam2, gt)
    n_frames = min(len(zt_dice), len(sam2_dice))
    rows = []
    for frame_idx in range(n_frames):
        row = debug.get(frame_idx, {})
        rows.append(
            {
                "split": split,
                "case": case,
                "frame_idx": frame_idx,
                "zerotune_dice": zt_dice[frame_idx],
                "sam2_dice": sam2_dice[frame_idx],
                "zerotune_center_distance_px": zt_cd[frame_idx],
                "sam2_center_distance_px": sam2_cd[frame_idx],
                "decision": row.get("decision", ""),
                "accepted_source": row.get("accepted_source", ""),
                "gate_reason": row.get("gate_reason", ""),
                "area_ratio": _safe_float(row.get("area_ratio", "")),
                "prev_iou": _safe_float(row.get("prev_iou", "")),
                "center_jump": _safe_float(row.get("center_jump", "")),
                "continuous_red_count": int(_safe_float(row.get("continuous_red_count", 0), default=0)),
                "lost_mode": row.get("lost_mode", ""),
            }
        )
    return rows


def _select_frames(rows: list[dict], n_frames: int) -> list[int]:
    df = pd.DataFrame(rows)
    candidates = set()
    for idx in df.nsmallest(4, "zerotune_dice")["frame_idx"].tolist():
        candidates.add(int(idx))
    for idx in df.nlargest(4, "zerotune_center_distance_px")["frame_idx"].tolist():
        candidates.add(int(idx))
    red_frames = df[df["decision"].astype(str).str.lower() == "red"]["frame_idx"].tolist()
    for idx in red_frames[:3]:
        candidates.add(int(idx))
    for idx in [0, max(0, n_frames // 4), max(0, n_frames // 2), max(0, n_frames - 1)]:
        candidates.add(int(idx))
    return sorted(idx for idx in candidates if 0 <= idx < n_frames)[:12]


def _plot_curves(rows: list[dict], output: Path) -> None:
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    axes[0].plot(df["frame_idx"], df["zerotune_dice"], label="ZeroTune", color="#ffd60a")
    axes[0].plot(df["frame_idx"], df["sam2_dice"], label="SAM2", color="#00c7ff", alpha=0.85)
    axes[0].set_ylabel("Dice")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(loc="lower left")

    axes[1].plot(df["frame_idx"], df["zerotune_center_distance_px"], label="ZeroTune", color="#ffd60a")
    axes[1].plot(df["frame_idx"], df["sam2_center_distance_px"], label="SAM2", color="#00c7ff", alpha=0.85)
    axes[1].set_ylabel("Center distance px")
    axes[1].legend(loc="upper left")

    red = df["decision"].astype(str).str.lower() == "red"
    yellow = df["decision"].astype(str).str.lower() == "yellow"
    green = df["decision"].astype(str).str.lower() == "green"
    axes[2].scatter(df.loc[green, "frame_idx"], np.ones(green.sum()), color="#2ecc71", label="green", s=14)
    axes[2].scatter(df.loc[yellow, "frame_idx"], np.ones(yellow.sum()) * 0.5, color="#f1c40f", label="yellow", s=14)
    axes[2].scatter(df.loc[red, "frame_idx"], np.zeros(red.sum()), color="#ff3b30", label="red", s=18)
    axes[2].set_yticks([0, 0.5, 1.0], ["red", "yellow", "green"])
    axes[2].set_xlabel("Frame")
    axes[2].set_ylabel("Gate")
    axes[2].legend(loc="upper right", ncol=3)

    fig.suptitle(f"{df.iloc[0]['split']}/{df.iloc[0]['case']} failure timeline")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def _plot_contours(frames, gt, pred, sam2, rows: list[dict], selected: list[int], output: Path) -> None:
    n_cols = 4
    n_rows = int(np.ceil(len(selected) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.1 * n_cols, 4.35 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    row_by_frame = {int(row["frame_idx"]): row for row in rows}
    for ax, frame_idx in zip(axes.ravel(), selected):
        ax.imshow(normalize_frame(frames[:, :, frame_idx]), cmap="gray")
        _draw_contours(ax, gt[:, :, frame_idx], "#ff3b30", 1.8, "GT")
        _draw_contours(ax, sam2[:, :, frame_idx], "#00c7ff", 1.3, "SAM2")
        _draw_contours(ax, pred[:, :, frame_idx], "#ffd60a", 1.3, "ZeroTune")
        row = row_by_frame[frame_idx]
        ax.set_title(
            f"F{frame_idx} {row['decision']}/{row['accepted_source']}\n"
            f"ZT D {row['zerotune_dice']:.3f} CD {row['zerotune_center_distance_px']:.1f} | "
            f"SAM2 D {row['sam2_dice']:.3f} CD {row['sam2_center_distance_px']:.1f}",
            fontsize=8,
        )
        ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"{rows[0]['split']}/{rows[0]['case']} selected frames", fontsize=13)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.90, bottom=0.07, wspace=0.10, hspace=0.30)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def _write_case_analysis(args, split: str, case: str) -> dict:
    frames, gt = _load_case(args.dataset_root, split, case)
    case_out_dir = args.eval_dir / split / case
    pred, _ = read_mha(case_out_dir / "prediction.mha")
    sam2, _ = read_mha(case_out_dir / "sam2_branch.mha")
    debug = _load_debug(case_out_dir / "fusion_debug.csv")
    rows = _per_frame_rows(split, case, gt, pred, sam2, debug)
    out_dir = args.output_dir / split / case
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "per_frame_metrics.csv", index=False)
    _plot_curves(rows, out_dir / "timeline.png")
    selected = _select_frames(rows, min(pred.shape[2], gt.shape[2]))
    _plot_contours(frames, gt, pred, sam2, rows, selected, out_dir / "selected_frames.png")

    df = pd.DataFrame(rows)
    return {
        "split": split,
        "case": case,
        "n_frames": len(rows),
        "mean_zerotune_dice": float(df["zerotune_dice"].mean()),
        "mean_sam2_dice": float(df["sam2_dice"].mean()),
        "min_zerotune_dice": float(df["zerotune_dice"].min()),
        "max_zerotune_center_distance_px": float(df["zerotune_center_distance_px"].max()),
        "red_frames": int((df["decision"].astype(str).str.lower() == "red").sum()),
        "first_red_frame": int(df.loc[df["decision"].astype(str).str.lower() == "red", "frame_idx"].min())
        if (df["decision"].astype(str).str.lower() == "red").any()
        else "",
        "timeline": str(out_dir / "timeline.png"),
        "selected_frames": str(out_dir / "selected_frames.png"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze TrackRAD-ZeroTune failure cases.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs_failure_analysis")
    parser.add_argument("--summary-csv", type=Path, default=DEFAULT_EVAL_DIR / "summary_by_case.csv")
    parser.add_argument("--cases", nargs="+", default=None, help="Case names. If omitted, selects worst cases.")
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    summary = pd.read_csv(args.summary_csv)
    if args.cases:
        case_filter = set(args.cases)
        selected = summary[summary["case"].isin(case_filter)].copy()
    else:
        selected = summary.sort_values(["mean_dice", "mean_center_distance_px"], ascending=[True, False]).head(
            args.top_k
        )

    rows = []
    for _, item in selected.iterrows():
        print(f"Analyze {item['split']}/{item['case']}")
        rows.append(_write_case_analysis(args, str(item["split"]), str(item["case"])))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_dir / "failure_case_summary.csv", index=False)
    print(f"Saved failure analysis to: {args.output_dir}")


if __name__ == "__main__":
    main()
