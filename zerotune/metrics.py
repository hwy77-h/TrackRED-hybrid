from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def dice_per_frame(pred: np.ndarray, gt: np.ndarray) -> list[float]:
    pred = pred > 0
    gt = gt > 0
    n_frames = min(pred.shape[2], gt.shape[2])
    scores = []
    for i in range(n_frames):
        p = pred[:, :, i]
        g = gt[:, :, i]
        denom = p.sum() + g.sum()
        scores.append(1.0 if denom == 0 else float(2 * np.logical_and(p, g).sum() / denom))
    return scores


def centroid(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return None
    return np.array([float(xs.mean()), float(ys.mean())], dtype=np.float32)


def centroid_distances(pred: np.ndarray, gt: np.ndarray) -> list[float]:
    pred = pred > 0
    gt = gt > 0
    n_frames = min(pred.shape[2], gt.shape[2])
    height, width = pred.shape[:2]
    empty_penalty = float(np.hypot(height, width))
    distances = []
    for i in range(n_frames):
        p_center = centroid(pred[:, :, i])
        g_center = centroid(gt[:, :, i])
        if p_center is None and g_center is None:
            distances.append(0.0)
        elif p_center is None or g_center is None:
            distances.append(empty_penalty)
        else:
            distances.append(float(np.linalg.norm(p_center - g_center)))
    return distances


def _surface(mask: np.ndarray) -> np.ndarray:
    mask = mask > 0
    if not np.any(mask):
        return mask
    eroded = ndi.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return np.logical_and(mask, ~eroded)


def surface_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_surface = _surface(a)
    b_surface = _surface(b)
    if not np.any(a_surface) and not np.any(b_surface):
        return np.asarray([0.0], dtype=np.float32)
    height, width = a.shape[:2]
    empty_penalty = float(np.hypot(height, width))
    if not np.any(a_surface) or not np.any(b_surface):
        return np.asarray([empty_penalty], dtype=np.float32)
    b_distance = ndi.distance_transform_edt(~b_surface)
    a_distance = ndi.distance_transform_edt(~a_surface)
    return np.concatenate([b_distance[a_surface], a_distance[b_surface]]).astype(np.float32)


def hd95_per_frame(pred: np.ndarray, gt: np.ndarray) -> list[float]:
    n_frames = min(pred.shape[2], gt.shape[2])
    return [float(np.percentile(surface_distances(pred[:, :, i], gt[:, :, i]), 95)) for i in range(n_frames)]


def masd_per_frame(pred: np.ndarray, gt: np.ndarray) -> list[float]:
    n_frames = min(pred.shape[2], gt.shape[2])
    return [float(np.mean(surface_distances(pred[:, :, i], gt[:, :, i]))) for i in range(n_frames)]


def summarize_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    dices = dice_per_frame(pred, gt)
    centers = centroid_distances(pred, gt)
    hd95 = hd95_per_frame(pred, gt)
    masd = masd_per_frame(pred, gt)
    return {
        "mean_dice": float(np.mean(dices)) if dices else float("nan"),
        "std_dice": float(np.std(dices)) if dices else float("nan"),
        "mean_center_distance_px": float(np.mean(centers)) if centers else float("nan"),
        "max_center_distance_px": float(np.max(centers)) if centers else float("nan"),
        "mean_hd95_px": float(np.mean(hd95)) if hd95 else float("nan"),
        "mean_masd_px": float(np.mean(masd)) if masd else float("nan"),
        "n_frames": int(min(pred.shape[2], gt.shape[2])),
    }

def binary_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    pred = np.asarray(pred) > 0
    gt = np.asarray(gt) > 0
    if pred.shape != gt.shape:
        raise ValueError("pred and gt must have the same shape")
    denominator = int(pred.sum() + gt.sum())
    return 1.0 if denominator == 0 else float(2 * np.logical_and(pred, gt).sum() / denominator)


def frame_metric_record(
    pred: np.ndarray,
    gt: np.ndarray,
    pixel_spacing: tuple[float, float] | None = None,
) -> dict[str, float]:
    pred = np.asarray(pred) > 0
    gt = np.asarray(gt) > 0
    if pred.ndim != 2 or pred.shape != gt.shape:
        raise ValueError("pred and gt must be same-shaped 2D arrays")
    diagonal = float(np.hypot(*pred.shape))
    p_center, g_center = centroid(pred), centroid(gt)
    if p_center is None and g_center is None:
        center_px = 0.0
    elif p_center is None or g_center is None:
        center_px = diagonal
    else:
        center_px = float(np.linalg.norm(p_center - g_center))
    distances_px = surface_distances(pred, gt)
    result = {
        "dice": binary_dice(pred, gt),
        "center_distance_px": center_px,
        "center_distance_normalized": center_px / max(diagonal, 1.0),
        "hd95_px": float(np.percentile(distances_px, 95)),
        "masd_px": float(np.mean(distances_px)),
    }
    if pixel_spacing is not None:
        sx, sy = pixel_spacing
        if sx <= 0 or sy <= 0:
            raise ValueError("pixel spacing values must be positive")
        pred_surface, gt_surface = _surface(pred), _surface(gt)
        if np.any(pred_surface) and np.any(gt_surface):
            gt_dt = ndi.distance_transform_edt(~gt_surface, sampling=(sy, sx))
            pred_dt = ndi.distance_transform_edt(~pred_surface, sampling=(sy, sx))
            distances_mm = np.concatenate([gt_dt[pred_surface], pred_dt[gt_surface]])
        elif not np.any(pred_surface) and not np.any(gt_surface):
            distances_mm = np.asarray([0.0])
        else:
            distances_mm = np.asarray([float(np.hypot(pred.shape[0] * sy, pred.shape[1] * sx))])
        result["hd95_mm"] = float(np.percentile(distances_mm, 95))
        result["masd_mm"] = float(np.mean(distances_mm))
    return result


def summarize_frame_records(records: list[dict]) -> dict[str, float | int]:
    if not records:
        return {
            "n_frames": 0,
            "mean_dice": float("nan"),
            "worst_10pct_dice": float("nan"),
            "dice_below_0_8_rate": float("nan"),
            "catastrophic_rate": float("nan"),
            "max_catastrophic_run": 0,
        }
    dices = np.asarray([float(row["dice"]) for row in records], dtype=np.float64)
    worst_count = max(1, int(np.ceil(0.10 * len(dices))))
    max_run = run = 0
    for value in dices:
        run = run + 1 if value < 0.5 else 0
        max_run = max(max_run, run)
    result: dict[str, float | int] = {
        "n_frames": len(records),
        "mean_dice": float(np.mean(dices)),
        "worst_10pct_dice": float(np.mean(np.sort(dices)[:worst_count])),
        "dice_below_0_8_rate": float(np.mean(dices < 0.8)),
        "catastrophic_rate": float(np.mean(dices < 0.5)),
        "max_catastrophic_run": int(max_run),
    }
    for key in ("center_distance_px", "center_distance_normalized", "hd95_px", "masd_px", "hd95_mm", "masd_mm"):
        values = []
        for row in records:
            raw = row.get(key)
            if raw in (None, ""):
                continue
            value = float(raw)
            if np.isfinite(value):
                values.append(value)
        if values:
            result[f"mean_{key}"] = float(np.mean(values))
    return result


def patient_bootstrap_ci(
    patient_values: dict[str, float],
    iterations: int = 10_000,
    seed: int = 20260721,
) -> tuple[float, float, float]:
    if not patient_values:
        return float("nan"), float("nan"), float("nan")
    values = np.asarray(list(patient_values.values()), dtype=np.float64)
    rng = np.random.default_rng(seed)
    sampled = rng.choice(values, size=(iterations, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.percentile(sampled, 2.5)), float(np.percentile(sampled, 97.5))


def holm_adjust(p_values: list[float]) -> list[float]:
    if not p_values:
        return []
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (len(p_values) - rank) * float(p_values[index]))
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()
