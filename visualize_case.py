from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage import measure

from zerotune.io_utils import first_match, normalize_frame, read_mha
from zerotune.metrics import centroid_distances, dice_per_frame


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_ROOT.parent / "Reproduce" / "data" / "trackrad2025_labeled_training_data"


def _parse_frames(value: str) -> list[int]:
    if "-" in value:
        start, end = value.split("-", 1)
        return list(range(int(start), int(end) + 1))
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _draw_contours(ax, mask: np.ndarray, color: str, linewidth: float, label: str | None = None) -> None:
    contours = measure.find_contours(mask > 0, level=0.5)
    for idx, contour in enumerate(contours):
        ax.plot(contour[:, 1], contour[:, 0], color=color, linewidth=linewidth, label=label if idx == 0 else None)


def _load_case(case: str, data_root: Path):
    case_dir = data_root / case
    frames, _ = read_mha(first_match(case_dir / "images", ["*_frames.mha", "*.mha"]))
    gt, _ = read_mha(first_match(case_dir / "targets", ["*labels.mha"]))
    return frames, gt


def _short_source(source: str) -> str:
    return {
        "sam2_cotracker_prompt_pending": "sam2_hold",
        "motion_fallback": "fallback",
        "lost_mode_last_stable": "lost_hold",
    }.get(source, source)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize TrackRAD mask contours for selected frames.")
    parser.add_argument("--case", default="A_001")
    parser.add_argument("--frames", default="90-99")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--sam2-mask", type=Path, default=PROJECT_ROOT / "outputs_experiments" / "A_001" / "sam2_branch.mha")
    parser.add_argument("--zerotune-mask", type=Path, default=PROJECT_ROOT / "outputs_gate_collapse" / "A_001" / "prediction.mha")
    parser.add_argument("--debug-csv", type=Path, default=PROJECT_ROOT / "outputs_gate_collapse" / "A_001" / "fusion_debug.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs_visualizations" / "A_001_tail_90_99.png")
    args = parser.parse_args()

    frames, gt = _load_case(args.case, args.data_root)
    sam2, _ = read_mha(args.sam2_mask)
    zerotune, _ = read_mha(args.zerotune_mask)
    selected = _parse_frames(args.frames)
    debug = {}
    if args.debug_csv.exists():
        with open(args.debug_csv, "r", encoding="utf-8") as f:
            debug = {int(row["frame_idx"]): row for row in csv.DictReader(f)}

    sam2_dice = dice_per_frame(sam2, gt)
    zerotune_dice = dice_per_frame(zerotune, gt)
    sam2_cd = centroid_distances(sam2, gt)
    zerotune_cd = centroid_distances(zerotune, gt)

    n_cols = 5
    n_rows = int(np.ceil(len(selected) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.35 * n_cols, 3.75 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")

    for ax, frame_idx in zip(axes.ravel(), selected):
        ax.imshow(normalize_frame(frames[:, :, frame_idx]), cmap="gray")
        _draw_contours(ax, gt[:, :, frame_idx], color="#ff3b30", linewidth=1.8, label="GT")
        _draw_contours(ax, sam2[:, :, frame_idx], color="#00c7ff", linewidth=1.4, label="SAM2")
        _draw_contours(ax, zerotune[:, :, frame_idx], color="#ffd60a", linewidth=1.4, label="ZeroTune")
        row = debug.get(frame_idx, {})
        decision = row.get("decision", "")
        source = _short_source(row.get("accepted_source", ""))
        title = (
            f"F{frame_idx} {decision}/{source}\n"
            f"SAM2 D {sam2_dice[frame_idx]:.3f} CD {sam2_cd[frame_idx]:.1f} | "
            f"ZT D {zerotune_dice[frame_idx]:.3f} CD {zerotune_cd[frame_idx]:.1f}"
        )
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"{args.case} frames {args.frames}: GT vs SAM2 vs ZeroTune", fontsize=13)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.88, bottom=0.10, wspace=0.12, hspace=0.28)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220)
    plt.close(fig)
    print(f"Saved visualization to: {args.output}")


if __name__ == "__main__":
    main()
