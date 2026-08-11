from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TranslationEstimate:
    dy: int
    dx: int
    confidence: float


def to_grayscale_array(image: object) -> np.ndarray:
    """Convert a PIL image or array-like frame to normalized grayscale float32."""

    array = np.asarray(image)
    if array.ndim == 3:
        array = array[..., :3].mean(axis=2)
    while array.ndim > 2:
        array = array[..., 0]
    array = array.astype(np.float32, copy=False)
    low, high = np.percentile(array, (1.0, 99.0))
    if high <= low:
        return np.zeros(array.shape, dtype=np.float32)
    array = np.clip(array, low, high)
    return ((array - low) / (high - low)).astype(np.float32)


def estimate_translation_phase(
    previous_frame: np.ndarray,
    current_frame: np.ndarray,
    *,
    max_shift_fraction: float = 0.12,
) -> TranslationEstimate:
    """Estimate integer translation from previous_frame to current_frame.

    The implementation is deliberately small and dependency-free. It uses phase
    correlation on full frames, then rejects implausibly large shifts. This is a
    weak motion model, but it is causal and good enough as a first-pass recovery
    candidate for ablation.
    """

    prev = np.asarray(previous_frame, dtype=np.float32)
    curr = np.asarray(current_frame, dtype=np.float32)
    if prev.shape != curr.shape or prev.ndim != 2:
        raise ValueError("previous_frame and current_frame must be same-shape 2D arrays")
    if prev.size == 0:
        return TranslationEstimate(0, 0, 0.0)

    prev = prev - float(prev.mean())
    curr = curr - float(curr.mean())
    if float(np.std(prev)) < 1e-6 or float(np.std(curr)) < 1e-6:
        return TranslationEstimate(0, 0, 0.0)

    cross_power = np.fft.fft2(curr) * np.conj(np.fft.fft2(prev))
    cross_power /= np.maximum(np.abs(cross_power), 1e-8)
    response = np.fft.ifft2(cross_power)
    magnitude = np.abs(response)
    peak_y, peak_x = np.unravel_index(int(np.argmax(magnitude)), magnitude.shape)
    height, width = prev.shape
    dy = int(peak_y if peak_y <= height // 2 else peak_y - height)
    dx = int(peak_x if peak_x <= width // 2 else peak_x - width)
    max_shift = max(1, int(round(max(height, width) * max_shift_fraction)))
    if abs(dy) > max_shift or abs(dx) > max_shift:
        return TranslationEstimate(0, 0, 0.0)
    confidence = float(magnitude[peak_y, peak_x] / max(float(magnitude.sum()), 1e-8))
    return TranslationEstimate(dy, dx, confidence)


def shift_mask(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Translate a binary mask with zero fill instead of wraparound."""

    source = (np.asarray(mask) > 0).astype(np.uint8)
    if source.ndim != 2:
        raise ValueError("mask must be 2D")
    output = np.zeros_like(source)
    height, width = source.shape
    src_y0 = max(0, -dy)
    src_y1 = min(height, height - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(height, height + dy)
    src_x0 = max(0, -dx)
    src_x1 = min(width, width - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(width, width + dx)
    if src_y0 < src_y1 and src_x0 < src_x1:
        output[dst_y0:dst_y1, dst_x0:dst_x1] = source[src_y0:src_y1, src_x0:src_x1]
    return output


def relocate_mask_by_phase(
    previous_frame: np.ndarray,
    current_frame: np.ndarray,
    stable_mask: np.ndarray,
) -> tuple[np.ndarray, TranslationEstimate]:
    estimate = estimate_translation_phase(previous_frame, current_frame)
    return shift_mask(stable_mask, estimate.dy, estimate.dx), estimate
