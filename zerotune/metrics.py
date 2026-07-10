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
