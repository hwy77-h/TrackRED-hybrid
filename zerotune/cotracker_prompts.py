from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class CoTrackerPrompt:
    frame_idx: int
    box_xyxy: tuple[float, float, float, float]
    points_xy: np.ndarray
    labels: np.ndarray
    n_visible: int
    visibility_ratio: float
    source: str = "cotracker"

    def to_jsonable(self) -> dict:
        return {
            "frame_idx": int(self.frame_idx),
            "box_xyxy": [float(v) for v in self.box_xyxy],
            "points_xy": [[float(x), float(y)] for x, y in self.points_xy],
            "labels": [int(v) for v in self.labels],
            "n_visible": int(self.n_visible),
            "visibility_ratio": float(self.visibility_ratio),
            "source": self.source,
        }


def load_debug_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select_long_yellow_frames(
    debug_rows: Iterable[dict],
    min_run: int = 5,
    quality_max: float = 0.85,
) -> set[int]:
    selected: set[int] = set()
    run: list[int] = []
    for row in debug_rows:
        frame_idx = int(row.get("frame_idx", -1))
        decision = str(row.get("decision", "")).lower()
        try:
            quality = float(row.get("mask_quality_score", "nan"))
        except ValueError:
            quality = float("nan")
        is_candidate = decision == "yellow" and (not np.isfinite(quality) or quality <= quality_max)
        if is_candidate:
            run.append(frame_idx)
            continue
        if len(run) >= min_run:
            selected.update(run)
        run = []
    if len(run) >= min_run:
        selected.update(run)
    return selected


def visible_points_for_frame(
    tracks_xy: np.ndarray,
    frame_idx: int,
    shape: tuple[int, int],
    visibility: np.ndarray | None = None,
    visibility_threshold: float = 0.5,
) -> tuple[np.ndarray, float]:
    if tracks_xy.ndim != 3 or tracks_xy.shape[2] != 2:
        raise ValueError("tracks_xy must have shape (T, N, 2).")
    if frame_idx < 0 or frame_idx >= tracks_xy.shape[0]:
        raise IndexError("frame_idx is outside tracks_xy.")

    h, w = shape
    points = tracks_xy[frame_idx].astype(np.float32, copy=False)
    finite = np.isfinite(points).all(axis=1)
    in_bounds = (
        (points[:, 0] >= 0)
        & (points[:, 0] <= w - 1)
        & (points[:, 1] >= 0)
        & (points[:, 1] <= h - 1)
    )
    valid = finite & in_bounds
    if visibility is not None:
        if visibility.shape[:2] != tracks_xy.shape[:2]:
            raise ValueError("visibility must have shape (T, N).")
        valid &= visibility[frame_idx] >= visibility_threshold
    ratio = float(valid.sum() / max(1, len(valid)))
    return points[valid].copy(), ratio


def robust_box_from_points(
    points_xy: np.ndarray,
    shape: tuple[int, int],
    padding: float = 6.0,
    quantile_low: float = 0.05,
    quantile_high: float = 0.95,
) -> tuple[float, float, float, float]:
    if len(points_xy) < 3:
        raise ValueError("At least 3 visible points are required for a box prompt.")
    h, w = shape
    xs = points_xy[:, 0]
    ys = points_xy[:, 1]
    x0 = float(np.quantile(xs, quantile_low) - padding)
    y0 = float(np.quantile(ys, quantile_low) - padding)
    x1 = float(np.quantile(xs, quantile_high) + padding)
    y1 = float(np.quantile(ys, quantile_high) + padding)
    return (
        max(0.0, min(float(w - 1), x0)),
        max(0.0, min(float(h - 1), y0)),
        max(0.0, min(float(w - 1), x1)),
        max(0.0, min(float(h - 1), y1)),
    )


def prompt_points_from_tracks(points_xy: np.ndarray, max_points: int = 8) -> tuple[np.ndarray, np.ndarray]:
    if len(points_xy) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.int32)

    center = np.median(points_xy, axis=0, keepdims=True).astype(np.float32)
    if max_points <= 1 or len(points_xy) == 1:
        return center, np.ones((1,), dtype=np.int32)

    centroid = center[0]
    distances = np.linalg.norm(points_xy - centroid[None, :], axis=1)
    order = np.argsort(distances)
    take = max(0, min(max_points - 1, len(points_xy)))
    boundary = points_xy[order[np.linspace(0, len(order) - 1, take, dtype=int)]]
    prompt_points = np.vstack([center, boundary]).astype(np.float32)
    labels = np.ones((len(prompt_points),), dtype=np.int32)
    return prompt_points, labels


def build_prompt_plan(
    tracks_xy: np.ndarray,
    shape: tuple[int, int],
    frame_indices: Iterable[int] | None = None,
    visibility: np.ndarray | None = None,
    visibility_threshold: float = 0.5,
    min_visible_points: int = 8,
    min_visibility_ratio: float = 0.25,
    max_prompt_points: int = 8,
    box_padding: float = 6.0,
) -> list[CoTrackerPrompt]:
    if frame_indices is None:
        frame_indices = range(tracks_xy.shape[0])

    prompts: list[CoTrackerPrompt] = []
    for frame_idx in frame_indices:
        points, visibility_ratio = visible_points_for_frame(
            tracks_xy,
            int(frame_idx),
            shape=shape,
            visibility=visibility,
            visibility_threshold=visibility_threshold,
        )
        if len(points) < min_visible_points or visibility_ratio < min_visibility_ratio:
            continue
        box = robust_box_from_points(points, shape=shape, padding=box_padding)
        prompt_points, labels = prompt_points_from_tracks(points, max_points=max_prompt_points)
        prompts.append(
            CoTrackerPrompt(
                frame_idx=int(frame_idx),
                box_xyxy=box,
                points_xy=prompt_points,
                labels=labels,
                n_visible=int(len(points)),
                visibility_ratio=visibility_ratio,
            )
        )
    return prompts


def write_prompt_plan(path: Path, prompts: list[CoTrackerPrompt]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [prompt.to_jsonable() for prompt in prompts]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def read_prompt_plan(path: Path) -> list[CoTrackerPrompt]:
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    prompts: list[CoTrackerPrompt] = []
    for item in payload:
        prompts.append(
            CoTrackerPrompt(
                frame_idx=int(item["frame_idx"]),
                box_xyxy=tuple(float(v) for v in item["box_xyxy"]),
                points_xy=np.asarray(item["points_xy"], dtype=np.float32),
                labels=np.asarray(item["labels"], dtype=np.int32),
                n_visible=int(item.get("n_visible", len(item["points_xy"]))),
                visibility_ratio=float(item.get("visibility_ratio", 1.0)),
                source=str(item.get("source", "cotracker")),
            )
        )
    return prompts


def write_prompt_plan_csv(path: Path, prompts: list[CoTrackerPrompt]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "frame_idx",
        "x0",
        "y0",
        "x1",
        "y1",
        "n_points",
        "n_visible",
        "visibility_ratio",
        "source",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for prompt in prompts:
            x0, y0, x1, y1 = prompt.box_xyxy
            writer.writerow(
                {
                    "frame_idx": prompt.frame_idx,
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "n_points": len(prompt.points_xy),
                    "n_visible": prompt.n_visible,
                    "visibility_ratio": prompt.visibility_ratio,
                    "source": prompt.source,
                }
            )
