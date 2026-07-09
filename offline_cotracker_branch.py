from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import splprep, splev
from skimage import measure

from zerotune.io_utils import read_mha, write_prediction
from zerotune.mask_ops import clean_mask


def sample_boundary_points(mask: np.ndarray, n_points: int) -> np.ndarray:
    contours = measure.find_contours(mask > 0, level=0.5)
    if not contours:
        raise ValueError("Cannot sample CoTracker points from an empty first-frame mask.")
    contour = max(contours, key=len)
    if len(contour) < 4:
        raise ValueError("First-frame mask boundary is too small for spline sampling.")
    y = contour[:, 0]
    x = contour[:, 1]
    tck, _ = splprep([x, y], s=0.0, per=True)
    u = np.linspace(0.0, 1.0, n_points, endpoint=False)
    xs, ys = splev(u, tck)
    return np.stack([xs, ys], axis=1).astype(np.float32)


def rasterize_points(points_xy: np.ndarray, shape: tuple[int, int], min_component_area: int) -> np.ndarray:
    if len(points_xy) < 3:
        return np.zeros(shape, dtype=np.uint8)
    mask = measure.grid_points_in_poly(shape, np.fliplr(points_xy)).astype(np.uint8)
    mask = ndi.binary_fill_holes(mask > 0).astype(np.uint8)
    return clean_mask(mask, min_component_area=min_component_area)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Offline CoTracker research branch scaffold. This entrypoint prepares "
            "first-frame boundary prompts and can rasterize tracked points saved "
            "as an .npy array of shape (T, N, 2). It is intentionally offline-only."
        )
    )
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--first-mask", type=Path, required=True)
    parser.add_argument("--tracked-points", type=Path, default=None, help="Optional .npy file with shape (T, N, 2).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--min-component-area", type=int, default=25)
    args = parser.parse_args()

    frames, image = read_mha(args.frames)
    first_mask, _ = read_mha(args.first_mask)
    seed_points = sample_boundary_points(first_mask[:, :, 0], args.n_points)

    if args.tracked_points is None:
        point_path = args.output.with_suffix(".seed_points.npy")
        point_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(point_path, seed_points)
        raise RuntimeError(
            "CoTracker weights/runtime are not bundled with ZeroTune. Saved seed "
            f"points to {point_path}; run CoTracker offline and pass --tracked-points."
        )

    tracks = np.load(args.tracked_points)
    if tracks.ndim != 3 or tracks.shape[2] != 2:
        raise ValueError("--tracked-points must have shape (T, N, 2).")
    n_frames = min(frames.shape[2], tracks.shape[0])
    output = np.zeros(frames[:, :, :n_frames].shape, dtype=np.uint8)
    for frame_idx in range(n_frames):
        output[:, :, frame_idx] = rasterize_points(
            tracks[frame_idx],
            shape=output.shape[:2],
            min_component_area=args.min_component_area,
        )
    write_prediction(args.output, output, image)
    print(f"Saved offline CoTracker mask branch to: {args.output}")


if __name__ == "__main__":
    main()
