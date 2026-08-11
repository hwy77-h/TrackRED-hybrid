from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from .drift import normalized_center_jump
from .mask_ops import iou, largest_component_ratio


@dataclass(frozen=True)
class CandidateQualityConfig:
    continuity_weight: float = 0.30
    area_weight: float = 0.25
    component_weight: float = 0.15
    motion_weight: float = 0.15
    boundary_weight: float = 0.10
    hole_weight: float = 0.05
    motion_reference: float = 0.15
    source_penalties: tuple[tuple[str, float], ...] = (
        ("medsam2", 0.00),
        ("sam2", 0.04),
        ("relocated_stable", 0.05),
        ("last_stable", 0.12),
    )

    def penalty_for(self, source: str) -> float:
        penalties = dict(self.source_penalties)
        return float(penalties.get(source, 0.08))


@dataclass(frozen=True)
class CandidateContext:
    last_output_mask: np.ndarray
    last_admitted_mask: np.ndarray
    seed_area: int


@dataclass(frozen=True)
class CandidateQuality:
    score: float
    continuity_score: float
    area_score: float
    component_score: float
    motion_score: float
    boundary_score: float
    hole_score: float
    source_penalty: float

    def as_dict(self, prefix: str = "candidate") -> dict[str, float]:
        return {
            f"{prefix}_score": self.score,
            f"{prefix}_continuity_score": self.continuity_score,
            f"{prefix}_area_score": self.area_score,
            f"{prefix}_component_score": self.component_score,
            f"{prefix}_motion_score": self.motion_score,
            f"{prefix}_boundary_score": self.boundary_score,
            f"{prefix}_hole_score": self.hole_score,
            f"{prefix}_source_penalty": self.source_penalty,
        }


def _binary(mask: np.ndarray) -> np.ndarray:
    return (np.asarray(mask) > 0).astype(np.uint8)


def _area_score(area: int, reference_area: int) -> float:
    if area <= 0:
        return 0.0
    ratio = area / max(1, reference_area)
    return float(np.exp(-abs(np.log(max(ratio, 1e-6)))))


def _boundary_score(mask: np.ndarray) -> float:
    mask = mask > 0
    area = int(mask.sum())
    if area == 0:
        return 0.0
    eroded = ndi.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    boundary = np.logical_and(mask, ~eroded)
    perimeter = int(boundary.sum())
    if perimeter == 0:
        return 0.0
    compactness = float(4.0 * np.pi * area / max(perimeter * perimeter, 1))
    return float(np.clip(compactness, 0.0, 1.0))


def _hole_score(mask: np.ndarray) -> float:
    mask = mask > 0
    area = int(mask.sum())
    if area == 0:
        return 0.0
    filled = ndi.binary_fill_holes(mask)
    hole_area = int(filled.sum()) - area
    return float(np.clip(1.0 - hole_area / max(1, int(filled.sum())), 0.0, 1.0))


def score_candidate(
    mask: np.ndarray,
    source: str,
    context: CandidateContext,
    config: CandidateQualityConfig | None = None,
) -> CandidateQuality:
    config = config or CandidateQualityConfig()
    mask = _binary(mask)
    last_output = _binary(context.last_output_mask)
    last_admitted = _binary(context.last_admitted_mask)
    if mask.shape != last_output.shape or mask.shape != last_admitted.shape:
        raise ValueError("candidate and context masks must have the same shape")
    area = int(mask.sum())
    if area == 0:
        penalty = config.penalty_for(source)
        return CandidateQuality(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, penalty)

    continuity = iou(mask, last_output)
    area_quality = _area_score(area, int(last_admitted.sum()) or context.seed_area)
    component = largest_component_ratio(mask)
    jump = normalized_center_jump(mask, last_admitted)
    motion = max(0.0, 1.0 - jump / max(config.motion_reference, 1e-6))
    boundary = _boundary_score(mask)
    hole = _hole_score(mask)
    penalty = config.penalty_for(source)
    raw_score = (
        config.continuity_weight * continuity
        + config.area_weight * area_quality
        + config.component_weight * component
        + config.motion_weight * motion
        + config.boundary_weight * boundary
        + config.hole_weight * hole
    )
    score = float(np.clip(raw_score - penalty, 0.0, 1.0))
    return CandidateQuality(
        score=score,
        continuity_score=float(continuity),
        area_score=float(area_quality),
        component_score=float(component),
        motion_score=float(motion),
        boundary_score=float(boundary),
        hole_score=float(hole),
        source_penalty=penalty,
    )
